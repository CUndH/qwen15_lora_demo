# train.py (trl 0.27.2 compatible)
import os
import json
import random
from typing import Dict, Any, List, Tuple

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from transformers.trainer_callback import EarlyStoppingCallback

from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

from data_gen import make_case_hard

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen1.5-1.8B-Chat")

# hyperparams from env
LR = float(os.environ.get("LR", "1e-4"))
RANK = int(os.environ.get("R", "8"))
EPOCHS = int(os.environ.get("EPOCHS", "2"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "256"))

TRAIN_N = int(os.environ.get("TRAIN_N", "200"))
VAL_N = int(os.environ.get("VAL_N", "50"))
SEED = int(os.environ.get("SEED", "42"))

OUT_DIR = os.environ.get("OUT_DIR", "outputs/qwen15_lora_adapter")
LOG_JSONL = os.environ.get("TRAIN_LOG", os.path.join(OUT_DIR, "train_log.jsonl"))

# early stopping
EARLY_STOP = os.environ.get("EARLY_STOP", "1") == "1"
PATIENCE = int(os.environ.get("PATIENCE", "2"))
EVAL_STEPS = int(os.environ.get("EVAL_STEPS", "50"))
SAVE_STEPS = int(os.environ.get("SAVE_STEPS", str(EVAL_STEPS)))

SYSTEM = "你是助手。你必须只输出严格JSON，且输出必须以'{'开头，以'}'结尾。禁止输出任何多余文本。"

RISK_RULES = [
    ("孕妇", "high",   ["妊娠相关风险需谨慎评估"], ["gestational_week"]),
    ("造影|增强", "medium", ["需确认过敏史与肾功能"], ["contrast_agent"]),
    ("报错|error|E\\d+", "medium", ["需进一步确认设备型号与错误上下文"], ["device_model", "error_context"]),
    ("预约|挂号|明天", "low",    ["常规流程咨询"], []),
]
MODALITIES = ["CT", "MR", "US", "X-ray"]
BODY_PARTS = ["胸部", "腹部", "头部", "肝脏", "肺"]
POPS = ["孕妇", "儿童", "成人", "老年"]
LEVEL_ORDER = ["low", "medium", "high"]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def infer_risk_label(text: str) -> Tuple[str, List[str]]:
    import re
    level = "low"
    missing: List[str] = []
    for pat, lvl, _rs, ms in RISK_RULES:
        if re.search(pat, text):
            if LEVEL_ORDER.index(lvl) > LEVEL_ORDER.index(level):
                level = lvl
                missing = ms
    return level, missing


def make_case() -> Dict[str, Any]:
    modality = random.choice(MODALITIES)
    body = random.choice(BODY_PARTS)
    pop = random.choice(POPS)

    templates = [
        f"{pop}想做{body}{modality}可以吗？",
        f"我想做{body}{modality}增强，需要注意什么？",
        f"{modality}设备报错E{random.randint(100,999)}，怎么办？",
        f"我想预约明天做{body}{modality}。",
        f"麻烦问下：{pop} 做 {body} 的 {modality}（要不要增强）？",
    ]
    text = random.choice(templates)

    slots = {}
    if random.random() < 0.7:
        slots["modality"] = modality
    if random.random() < 0.4:
        slots["population"] = pop

    y_level, y_missing = infer_risk_label(text)

    user = (
        "任务:risk_verify\n"
        f"用户输入:{text}\n"
        f"已抽取槽位:{json.dumps(slots, ensure_ascii=False)}\n"
        "请输出严格JSON，字段包括: task,risk_level,risk_reasons,slots,missing_slots,confidence。\n"
        "注意：必须是严格JSON。"
    )

    target = {
        "task": "risk_verify",
        "risk_level": y_level,
        "risk_reasons": [],
        "slots": slots,
        "missing_slots": y_missing,
        "confidence": 0.8,
    }

    return {"system": SYSTEM, "user": user, "assistant": json.dumps(target, ensure_ascii=False)}


# def build_dataset(n: int, seed: int) -> Dataset:
#     random.seed(seed)
#     rows = [make_case() for _ in range(n)]
#     return Dataset.from_list(rows)
def build_dataset(n: int, seed: int):
    random.seed(seed)
    rows = []
    for _ in range(n):
        case = make_case_hard(SYSTEM)
        # assistant 目标：更像生产，risk_level != low 时 reasons 不许为空（让模型学会填）
        y = case["y"]
        assistant = json.dumps({
            "task": "risk_verify",
            "risk_level": y["risk_level"],
            "risk_reasons": y["risk_reasons"] if y["risk_level"] != "low" else [],
            "slots": case["slots"],
            "missing_slots": y["missing_slots"],
            "confidence": 0.8,
        }, ensure_ascii=False)

        rows.append({
            "system": SYSTEM,
            "user": case["user"],
            "assistant": assistant,
        })
    return Dataset.from_list(rows)


def format_example(ex: Dict[str, Any]) -> str:
    # 关键：把一条样本拼成 Qwen Chat 模板可理解的“纯文本训练串”
    # 由于你 tokenizer 支持 apply_chat_template，我们用它生成训练串。
    messages = [
        {"role": "system", "content": ex["system"]},
        {"role": "user", "content": ex["user"]},
        {"role": "assistant", "content": ex["assistant"]},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)

    device = pick_device()

    print("BASE_MODEL:", BASE_MODEL)
    print("OUT_DIR:", OUT_DIR)
    print("LR:", LR, "R:", RANK, "EPOCHS:", EPOCHS, "MAX_LENGTH:", MAX_LENGTH)
    print("TRAIN_N:", TRAIN_N, "VAL_N:", VAL_N, "SEED:", SEED)
    print("device:", device)

    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        # torch_dtype=torch.float32,
        torch_dtype=torch.bfloat16,     # 独显用这个
        trust_remote_code=True,
    )
    base = base.to(device)
    base.config.use_cache = False

    lora = LoraConfig(
        r=RANK,
        lora_alpha=RANK * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora)

    train_ds = build_dataset(TRAIN_N, seed=SEED)
    val_ds = build_dataset(VAL_N, seed=SEED + 1)

    # trl 0.27.2：SFTConfig + SFTTrainer（不要传 tokenizer 参数）
    sft_args = SFTConfig(
        output_dir=OUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=1,
        # per_device_eval_batch_size=1,
        # gradient_accumulation_steps=4,
        per_device_eval_batch_size=4,  # 独显用这个
        gradient_accumulation_steps=2,  # 独显用这个
        learning_rate=LR,

        logging_steps=10,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,

        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=2,

        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        max_length=MAX_LENGTH,
        dataloader_num_workers=0,
        report_to=[],
        # bf16=False,
        bf16=True,  # 独显用这个
        fp16=False,
    )

    callbacks = []
    if EARLY_STOP:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=PATIENCE))

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        formatting_func=format_example,  # ✅ 关键：把 row -> text
    )

    train_result = trainer.train()

    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("✅ saved LoRA adapter to:", OUT_DIR)

    meta = {
        "base_model": BASE_MODEL,
        "out_dir": OUT_DIR,
        "lr": LR,
        "r": RANK,
        "epochs": EPOCHS,
        "max_length": MAX_LENGTH,
        "train_n": TRAIN_N,
        "val_n": VAL_N,
        "seed": SEED,
        "early_stop": EARLY_STOP,
        "patience": PATIENCE,
        "eval_steps": EVAL_STEPS,
        "save_steps": SAVE_STEPS,
        "device": device,
        "train_metrics": {k: str(v) for k, v in train_result.metrics.items()},
    }
    with open(os.path.join(OUT_DIR, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(LOG_JSONL, "w", encoding="utf-8") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("✅ wrote train log:", LOG_JSONL)


if __name__ == "__main__":
    main()
