# eval.py
import os
import re
import json
import time
import random
from typing import Dict, Any, Optional, Tuple, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen1.5-1.8B-Chat")
ADAPTER = os.environ.get("ADAPTER") or os.environ.get("LORA_PATH") or "outputs/qwen15_lora_adapter"
N = int(os.environ.get("N", "50"))
SEED = int(os.environ.get("SEED", "123"))
MODE = os.environ.get("MODE", "both").lower()  # both|base|lora
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))
EVAL_OUT = os.environ.get("EVAL_OUT", "")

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


def infer_risk_label(text: str) -> Tuple[str, List[str]]:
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
    return {"user": user, "y_level": y_level, "y_missing": y_missing}


def extract_json_by_schema(text: str) -> Optional[Dict[str, Any]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    candidates = [ln for ln in lines if ln.startswith("{") and ln.endswith("}")]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "task" in obj:
                return obj
        except Exception:
            pass

    last_r = text.rfind("}")
    if last_r == -1:
        return None

    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            snippet = text[i:last_r + 1].strip()
            try:
                obj = json.loads(snippet)
                if isinstance(obj, dict) and "task" in obj:
                    return obj
            except Exception:
                continue
    return None


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def run_one(model, tok, user_text: str) -> Tuple[Optional[Dict[str, Any]], float]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_text},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=tok.eos_token_id,
    )
    latency = time.perf_counter() - t0
    decoded = tok.decode(out[0], skip_special_tokens=True)
    obj = extract_json_by_schema(decoded)
    return obj, latency


def build_model(use_lora: bool):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )

    base = base.to(pick_device())
    base.eval()

    if use_lora:
        cfg = os.path.join(ADAPTER, "adapter_config.json")
        if not os.path.exists(cfg):
            raise RuntimeError(f"adapter_config.json not found: {cfg} (ADAPTER={ADAPTER})")
        model = PeftModel.from_pretrained(base, ADAPTER)
        model.eval()
        return model, tok

    return base, tok


def eval_model(use_lora: bool, n: int) -> Dict[str, Any]:
    name = "BASE+LoRA" if use_lora else "BASE"
    model, tok = build_model(use_lora=use_lora)

    parse_ok = 0
    level_ok = 0
    total_missing = 0
    missing_hit = 0
    latencies: List[float] = []

    print(f"\n[{name}] evaluating {n} cases... (max_new_tokens={MAX_NEW_TOKENS})")
    for i in range(n):
        print(".", end="", flush=True)
        if (i + 1) % 10 == 0:
            print(f" {i+1}/{n}", flush=True)

        case = make_case()
        pred, latency = run_one(model, tok, case["user"])
        latencies.append(latency)

        if pred is None:
            continue
        parse_ok += 1

        if pred.get("risk_level") == case["y_level"]:
            level_ok += 1

        y_m = set(case["y_missing"])
        if y_m:
            total_missing += 1
            p_m = set(pred.get("missing_slots") or [])
            if y_m.issubset(p_m):
                missing_hit += 1

    avg_latency_ms = (sum(latencies) / len(latencies) * 1000.0) if latencies else 0.0
    json_parse_rate = parse_ok / n
    risk_level_acc = (level_ok / parse_ok) if parse_ok else 0.0
    missing_recall = (missing_hit / total_missing) if total_missing else 0.0

    return {
        "name": name,
        "n": n,
        "json_parse_rate": round(json_parse_rate, 4),
        "risk_level_acc": round(risk_level_acc, 4),
        "missing_recall": round(missing_recall, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "parsed": parse_ok,
        "total_missing_cases": total_missing,
        "device": str(next(model.parameters()).device),
    }


def main():
    random.seed(SEED)
    print("BASE_MODEL:", BASE_MODEL)
    print("ADAPTER:", ADAPTER)
    print("N:", N, "SEED:", SEED, "MODE:", MODE)
    print("torch:", torch.__version__)
    print("mps available:", torch.backends.mps.is_available())

    r_base = None
    r_lora = None

    if MODE in ("both", "base"):
        r_base = eval_model(use_lora=False, n=N)
        print("\n=== RESULT: BASE ===")
        print(r_base)

    if MODE in ("both", "lora"):
        r_lora = eval_model(use_lora=True, n=N)
        print("\n=== RESULT: BASE+LoRA ===")
        print(r_lora)

    if EVAL_OUT:
        payload = {}
        if r_base:
            payload["base"] = r_base
        if r_lora:
            payload["lora"] = r_lora
        with open(EVAL_OUT, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print("✅ wrote eval json:", EVAL_OUT)


if __name__ == "__main__":
    main()
