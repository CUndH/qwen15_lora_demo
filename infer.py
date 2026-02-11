# infer.py (clean)
import os
import re
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen1.5-1.8B-Chat"
ADAPTER = os.environ.get("ADAPTER", "outputs/qwen15_lora_adapter_cpu")

SYSTEM = "你是助手。你必须只输出严格JSON，且输出必须以'{'开头，以'}'结尾。禁止输出任何多余文本。"

def extract_json_by_schema(text: str) -> str:
    """
    从模型输出中提取最可能的 JSON：
    - 逐行扫描，优先找以 { 开头的行
    - 若存在多行 JSON（pretty print），则从最后一个 '{' 开始尝试解析到最后一个 '}'（回退策略）
    - 通过关键字段判定（"task" / "risk_level" 等）
    """
    # 1) 逐行：优先找“看起来像 JSON 的行”
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    candidates = [ln for ln in lines if ln.startswith("{") and ln.endswith("}")]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and ("task" in obj) and ("risk_level" in obj or "slots" in obj):
                return cand
        except Exception:
            pass

    # 2) 回退：从后往前找 '{'，尝试截取到最后一个 '}'
    last_rbrace = text.rfind("}")
    if last_rbrace == -1:
        raise ValueError("No '}' found in output")
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            snippet = text[i:last_rbrace + 1].strip()
            try:
                obj = json.loads(snippet)
                if isinstance(obj, dict) and ("task" in obj):
                    return snippet
            except Exception:
                continue

    raise ValueError("No valid JSON found in output")

def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,   # 先不管 warning，能跑就行
        trust_remote_code=True,
    )

    model = PeftModel.from_pretrained(base, ADAPTER)
    model.eval()

    user = (
        "任务:risk_verify\n"
        "用户输入: 孕妇想做腹部CT增强，可以吗？\n"
        "已抽取槽位:{\"modality\":\"CT\",\"population\":\"孕妇\"}\n"
        "请输出严格JSON，字段包括: task,risk_level,risk_reasons,slots,missing_slots,confidence。\n"
        "注意：必须是严格JSON。"
    )

    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,  # 关闭采样时，不要再传 temperature/top_p
        )

    decoded = tok.decode(out[0], skip_special_tokens=True)

    json_str = extract_json_by_schema(decoded)
    print("=== RAW JSON ===")
    print(json_str)

    obj = json.loads(json_str)
    print("\n=== JSON OK ===")
    print(obj)

if __name__ == "__main__":
    main()
