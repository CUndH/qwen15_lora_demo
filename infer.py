import os, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen1.5-1.8B-Chat"
ADAPTER = os.environ.get("ADAPTER", "outputs/qwen15_lora_adapter")

SYSTEM = "你是助手。你必须只输出严格JSON，禁止输出任何多余文本。"

def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True, trust_remote_code=True)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        load_in_4bit=True,
        device_map="auto",
        torch_dtype=torch.float16,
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
        {"role":"system","content":SYSTEM},
        {"role":"user","content":user},
    ]

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=0.0,
        )

    text = tok.decode(out[0], skip_special_tokens=True)

    # 简单取最后一段（demo用）
    ans = text.split(user)[-1].strip()
    print("=== RAW ===")
    print(ans)

    # 尝试解析JSON（看训练是否把格式学稳）
    try:
        j = json.loads(ans)
        print("\n=== JSON OK ===")
        print(j)
    except Exception as e:
        print("\n=== JSON FAIL ===", e)

if __name__ == "__main__":
    main()
