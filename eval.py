# eval.py (hard eval)
import os
import json
import time
import random
from typing import Dict, Any, Optional, Tuple, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from data_gen import make_case_hard, MISSING_WHITELIST, SLOT_WHITELIST, LEVEL_ORDER

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen1.5-1.8B-Chat")
ADAPTER = os.environ.get("ADAPTER", "outputs/qwen15_lora_adapter")
N = int(os.environ.get("N", "50"))
SEED = int(os.environ.get("SEED", "123"))

MODE = os.environ.get("MODE", "both")  # both | base | lora
EVAL_OUT = os.environ.get("EVAL_OUT", "")  # path to eval_result.json
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "128"))

SYSTEM = "你是助手。你必须只输出严格JSON，且输出必须以'{'开头，以'}'结尾。禁止输出任何多余文本。"

LEVEL_TO_ID = {k: i for i, k in enumerate(LEVEL_ORDER)}

def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def extract_json(text: str) -> Optional[Dict[str, Any]]:
    # 简单而粗暴：找最后一个 { ... } 尝试 loads
    last_r = text.rfind("}")
    if last_r == -1:
        return None
    for i in range(last_r, -1, -1):
        if text[i] == "{":
            snippet = text[i:last_r + 1].strip()
            try:
                obj = json.loads(snippet)
                if isinstance(obj, dict) and "task" in obj:
                    return obj
            except Exception:
                continue
    return None

def schema_validate(obj: Dict[str, Any]) -> bool:
    """
    schema_valid：不仅能 parse，还得字段齐全、类型正确、值在范围内
    这里必须防御：模型可能把字段输出成 dict/list/None 等乱七八糟的类型
    """
    required = ["task", "risk_level", "risk_reasons", "slots", "missing_slots", "confidence"]
    for k in required:
        if k not in obj:
            return False

    # task
    if not isinstance(obj.get("task"), str) or obj["task"] != "risk_verify":
        return False

    # risk_level: 必须是 str 且在枚举内
    rl = obj.get("risk_level")
    if not isinstance(rl, str):
        return False
    if rl not in LEVEL_TO_ID:
        return False

    # risk_reasons: list[str]
    rr = obj.get("risk_reasons")
    if not isinstance(rr, list):
        return False
    if any(not isinstance(x, str) for x in rr):
        return False

    # slots: dict 且 key 白名单
    slots = obj.get("slots")
    if not isinstance(slots, dict):
        return False
    for k in slots.keys():
        if not isinstance(k, str) or k not in SLOT_WHITELIST:
            return False

    # missing_slots: list[str] 且白名单
    ms = obj.get("missing_slots")
    if not isinstance(ms, list):
        return False
    for m in ms:
        if not isinstance(m, str) or m not in MISSING_WHITELIST:
            return False

    # confidence: 0..1 的 float/int
    conf = obj.get("confidence")
    if not isinstance(conf, (int, float)) or conf < 0 or conf > 1:
        return False

    # 约束：risk_level != low 时 reasons 不应为空
    if rl != "low" and len(rr) == 0:
        return False

    return True


def macro_f1(y_true: List[str], y_pred: List[str]) -> float:
    labels = list(LEVEL_TO_ID.keys())
    f1s = []
    for lab in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lab and yp == lab)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lab and yp == lab)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lab and yp != lab)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0

def slot_f1(y_slots: List[Dict[str, Any]], p_slots: List[Dict[str, Any]]) -> float:
    f1s = []
    for ys, ps in zip(y_slots, p_slots):
        yk = set(ys.keys())
        pk = set(ps.keys())
        tp = len(yk & pk)
        fp = len(pk - yk)
        fn = len(yk - pk)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0

@torch.no_grad()
def run_one(model, tok, user_text: str, device: str) -> Tuple[Optional[Dict[str, Any]], float, str]:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_text},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )
    latency = time.perf_counter() - t0
    decoded = tok.decode(out[0], skip_special_tokens=True)
    obj = extract_json(decoded)
    return obj, latency, decoded

def build_model(use_lora: bool, device: str):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    ).to(device)
    base.eval()

    if use_lora:
        model = PeftModel.from_pretrained(base, ADAPTER).to(device)
        model.eval()
        return model, tok
    return base, tok

def eval_model(use_lora: bool, n: int) -> Dict[str, Any]:
    device = pick_device()
    name = "BASE+LoRA" if use_lora else "BASE"
    model, tok = build_model(use_lora=use_lora, device=device)

    parse_ok = 0
    schema_ok = 0

    y_levels: List[str] = []
    p_levels: List[str] = []
    y_slots: List[Dict[str, Any]] = []
    p_slots: List[Dict[str, Any]] = []

    total_missing = 0
    missing_hit = 0

    latencies: List[float] = []

    for i in range(n):
        if i % 10 == 0:
            print(f"[{name}] {i}/{n} ...")

        case = make_case_hard(SYSTEM)
        y = case["y"]

        pred, latency, _raw = run_one(model, tok, case["user"], device=device)
        latencies.append(latency)

        if pred is None:
            continue
        parse_ok += 1

        if schema_validate(pred):
            schema_ok += 1
            y_levels.append(y["risk_level"])
            p_levels.append(pred.get("risk_level", "low"))
            y_slots.append(y.get("slots", {}))
            p_slots.append(pred.get("slots", {}) if isinstance(pred.get("slots"), dict) else {})

            # missing recall（subset）
            y_m = set(y["missing_slots"])
            if y_m:
                total_missing += 1
                p_m = set(pred.get("missing_slots") or [])
                if y_m.issubset(p_m):
                    missing_hit += 1

    avg_latency_ms = (sum(latencies) / len(latencies) * 1000.0) if latencies else 0.0
    json_parse_rate = parse_ok / n
    schema_valid_rate = (schema_ok / n)
    risk_level_acc = (sum(1 for yt, yp in zip(y_levels, p_levels) if yt == yp) / len(y_levels)) if y_levels else 0.0
    missing_recall = (missing_hit / total_missing) if total_missing else 0.0
    macro = macro_f1(y_levels, p_levels) if y_levels else 0.0
    slots = slot_f1(y_slots, p_slots) if y_slots else 0.0

    return {
        "name": name,
        "n": n,
        "json_parse_rate": round(json_parse_rate, 4),
        "schema_valid_rate": round(schema_valid_rate, 4),
        "risk_level_acc": round(risk_level_acc, 4),
        "macro_f1": round(macro, 4),
        "slot_f1": round(slots, 4),
        "missing_recall": round(missing_recall, 4),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "parsed": parse_ok,
        "schema_ok": schema_ok,
        "total_missing_cases": total_missing,
        "device": pick_device(),
    }

def main():
    random.seed(SEED)
    print("BASE_MODEL:", BASE_MODEL)
    print("ADAPTER:", ADAPTER)
    print("N:", N, "SEED:", SEED)
    print("torch:", torch.__version__)
    print("device:", pick_device())

    result = {}

    if MODE in ("both", "base"):
        r_base = eval_model(use_lora=False, n=N)
        print("\n=== RESULT: BASE ===")
        print(r_base)
        result["base"] = r_base

    if MODE in ("both", "lora"):
        r_lora = eval_model(use_lora=True, n=N)
        print("\n=== RESULT: LoRA ===")
        print(r_lora)
        result["lora"] = r_lora

    if EVAL_OUT:
        os.makedirs(os.path.dirname(EVAL_OUT) or ".", exist_ok=True)
        with open(EVAL_OUT, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("✅ wrote:", EVAL_OUT)

if __name__ == "__main__":
    main()
