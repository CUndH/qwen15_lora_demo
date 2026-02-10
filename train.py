# train.py
import os
import re
import json
import random

import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "Qwen/Qwen1.5-1.8B-Chat"
OUT_DIR = os.environ.get("OUT_DIR", "outputs/qwen15_lora_adapter_cpu")

SYSTEM = "你是助手。你必须只输出严格JSON，禁止输出任何多余文本。"

# ===== 合成规则：仅用于练流程/调参，不追求医学正确性 =====
RISK_RULES = [
    ("孕妇", "high",   ["妊娠相关风险需谨慎评估"], ["gestational_week"]),
    ("造影|增强", "medium", ["需确认过敏史与肾功能"], ["contrast_agent"]),
    ("报错|error|E\\d+", "medium", ["需进一步确认设备型号与错误上下文"], ["device_model", "error_context"]),
    ("预约|挂号|明天", "low",    ["常规流程咨询"], []),
]

MODALITIES = ["CT", "MR", "US", "X-ray"]
BODY_PARTS = ["胸部", "腹部", "头部", "肝脏", "肺"]
POPS = ["孕妇", "儿童", "成人", "老年"]


def infer_risk(text: str):
    level = "low"
    reasons, missing = [], []
    for pat, lvl, rs, ms in RISK_RULES:
        if re.search(pat, text):
            if ["low", "medium", "high"].index(lvl) > ["low", "medium", "high"].index(level):
                level, reasons, missing = lvl, rs, ms
    return level, reasons, missing


def make_example():
    modality = random.choice(MODALITIES)
    body = random.choice(BODY_PARTS)
    pop = random.choice(POPS)

    templates = [
        f"{pop}想做{body}{modality}可以吗？",
        f"我想做{body}{modality}增强，需要注意什么？",
        f"{modality}设备报错E{random.randint(100,999)}，怎么办？",
        f"我想预约明天做{body}{modality}。",
    ]
    text = random.choice(templates)

    # 模拟你 pipeline 抽取槽位：故意漏一些
    slots = {}
    if random.random() < 0.7:
        slots["modality"] = modality
    if random.random() < 0.4:
        slots["population"] = pop

    level, reasons, missing = infer_risk(text)

    user = (
        "任务:risk_verify\n"
        f"用户输入:{text}\n"
        f"已抽取槽位:{json.dumps(slots, ensure_ascii=False)}\n"
        "请输出严格JSON，字段包括: task,risk_level,risk_reasons,slots,missing_slots,confidence。\n"
        "注意：必须是严格JSON。"
    )

    assistant = {
        "task": "risk_verify",
        "risk_level": level,
        "risk_reasons": reasons,
        "slots": slots,
        "missing_slots": missing,
        "confidence": round(random.uniform(0.6, 0.95), 2),
    }

    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
        ]
    }


def build_dataset(n: int, seed: int):
    random.seed(seed)
    return Dataset.from_list([make_example() for _ in range(n)])


def main():
    print("torch:", torch.__version__)
    # 你当前环境：trl 0.27.2, transformers 5.1.0
    import trl, transformers
    print("trl:", trl.__version__, "transformers:", transformers.__version__)

    # ===== 1) 数据：CPU 先小规模跑通 =====
    train_ds = build_dataset(200, seed=42)  # 想更明显看到效果可改到 1000
    val_ds = build_dataset(50, seed=43)

    # ===== 2) tokenizer =====
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ===== 3) base model（CPU / 核显：不要 4bit，不要 device_map=auto）=====
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map=None,            # 明确走 CPU
        torch_dtype=torch.float32,  # CPU 友好
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # ===== 4) LoRA 配置（CPU 建议小一点）=====
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # ===== 5) SFTConfig（trl 0.27+ 的正确用法）=====
    sft_args = SFTConfig(
        output_dir=OUT_DIR,

        # ✅ 强制 CPU 训练（你是核显）
        use_cpu=True,
        bf16=False,
        fp16=False,

        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,

        logging_steps=10,
        save_steps=50,
        save_total_limit=1,

        eval_strategy="steps",
        eval_steps=50,

        max_length=256,
        report_to=[],
    )

    # ===== 6) Trainer：直接用 messages 格式数据集，不要 dataset_text_field =====
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora,
        processing_class=tokenizer,  # trl 新版用这个（代替 tokenizer=...）
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    print("✅ saved LoRA adapter to:", OUT_DIR)


if __name__ == "__main__":
    main()
