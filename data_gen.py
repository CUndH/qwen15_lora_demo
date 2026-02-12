# data_gen.py
import json
import random
import re
from typing import Dict, Any, List, Tuple

LEVEL_ORDER = ["low", "medium", "high"]
LEVEL_TO_ID = {k: i for i, k in enumerate(LEVEL_ORDER)}

# ====== 词表 / 同义词 / 俗称 / 夹英文 ======
SYN = {
    "pregnant": ["孕妇", "怀孕", "有身子", "孕中", "孕期", "pregnant", "怀韵", "怀yun"],  # 含错别字/拼音干扰
    "child": ["儿童", "小孩", "娃", "kid", "小朋友"],
    "elder": ["老年", "老人", "年纪大", "阿姨叔叔", "elderly"],
    "adult": ["成人", "大人", "成年人"],

    "contrast": ["增强", "造影", "打药", "注射对比剂", "打显影剂", "contrast", "增強", "造映"],
    "ct": ["CT", "电脑断层", "CT平扫", "ct"],
    "mr": ["MR", "核磁", "MRI", "mri"],
    "us": ["超声", "B超", "US", "ultrasound"],
    "xray": ["X光", "X-ray", "DR", "拍片"],

    "allergy": ["过敏", "药物过敏史", "皮疹", "荨麻疹", "喘不上气", "allergy"],
    "renal": ["肾功能差", "肌酐高", "肾不好", "egfr低", "肾功差", "scr高"],
    "sedation": ["镇静", "麻醉", "睡一觉", "sedation"],
    "error": ["报错", "error", "故障", "异常", "E"],
    "appointment": ["预约", "挂号", "明天", "后天", "今天", "排队"],
}

MODS = ["CT", "MR", "US", "X-ray"]
BODIES = ["胸部", "腹部", "头部", "肝脏", "肺", "盆腔", "腰椎", "膝关节"]

# ====== 缺失槽位白名单（schema 校验也会用） ======
MISSING_WHITELIST = {
    "gestational_week",
    "contrast_agent",
    "allergy_history",
    "egfr_or_scr",
    "device_model",
    "error_context",
    "age",
    "weight",
    "sedation_history",
    "urgency",
    "indication",
}

SLOT_WHITELIST = {"modality", "population", "body_part", "need_contrast", "error_code"}

def _pick_syn(key: str) -> str:
    return random.choice(SYN[key])

def _maybe_noise(text: str) -> str:
    # 干扰信息/口头禅/括号乱入/英文夹杂
    fillers = [
        "我有点紧张",
        "上次做这个很难受",
        "医生忙吗",
        "我就问问",
        "（别骂我我不懂）",
        "急不急我也说不清",
        "help pls",
    ]
    if random.random() < 0.35:
        text += "，" + random.choice(fillers)
    if random.random() < 0.25:
        text = text.replace("？", "") + "？"  # 标点乱一下
    if random.random() < 0.20:
        # 插入括号
        text = text.replace("做", "做（检查）", 1) if "做" in text else text
    return text

def _infer_pop_token(pop: str) -> str:
    if pop == "孕妇":
        return _pick_syn("pregnant")
    if pop == "儿童":
        return _pick_syn("child")
    if pop == "老年":
        return _pick_syn("elder")
    return _pick_syn("adult")

def _infer_mod_token(mod: str) -> str:
    return {
        "CT": _pick_syn("ct"),
        "MR": _pick_syn("mr"),
        "US": _pick_syn("us"),
        "X-ray": _pick_syn("xray"),
    }[mod]

def _choose_level(levels: List[str]) -> str:
    # high > medium > low
    best = "low"
    for lv in levels:
        if LEVEL_TO_ID[lv] > LEVEL_TO_ID[best]:
            best = lv
    return best

def _truth_from_facts(facts: Dict[str, Any]) -> Tuple[str, List[str], List[str]]:
    """
    输入 facts（包含 pregnant/contrast/renal/allergy/sedation/error/appointment 等布尔）
    输出：risk_level、missing_slots 真值、risk_reasons 真值
    """
    levels = []
    missing: List[str] = []
    reasons: List[str] = []

    # 孕妇：high（但如果只是备孕/不确定，降一点难度由文本决定；这里按事实来）
    if facts.get("pregnant"):
        levels.append("high")
        missing += ["gestational_week", "urgency", "indication"]
        reasons.append("妊娠相关风险需评估孕周与适应证")

    # 增强/造影：medium
    if facts.get("contrast"):
        levels.append("medium")
        missing += ["contrast_agent", "allergy_history", "egfr_or_scr"]
        reasons.append("增强/造影需确认过敏史与肾功能")

    # 肾功能差：high（叠加增强时尤明显）
    if facts.get("renal"):
        levels.append("high")
        missing += ["egfr_or_scr"]
        reasons.append("肾功能异常需评估对比剂风险")

    # 过敏：medium
    if facts.get("allergy"):
        levels.append("medium")
        missing += ["allergy_history"]
        reasons.append("存在过敏相关描述需进一步确认史")

    # 儿童+镇静：medium（可上升）
    if facts.get("child") and facts.get("sedation"):
        levels.append("medium")
        missing += ["age", "weight", "sedation_history"]
        reasons.append("儿童镇静需确认年龄体重与既往反应")

    # 设备报错：medium
    if facts.get("error"):
        levels.append("medium")
        missing += ["device_model", "error_context"]
        reasons.append("设备报错需补充型号与上下文")

    # 预约：low（本身不提高风险）
    if facts.get("appointment") and not levels:
        levels.append("low")
        reasons.append("常规流程咨询")

    risk_level = _choose_level(levels) if levels else "low"

    # 去重、保持稳定顺序（让评测更稳定）
    def _uniq(xs: List[str]) -> List[str]:
        seen = set()
        out = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    missing = [m for m in _uniq(missing) if m in MISSING_WHITELIST]
    reasons = _uniq(reasons)
    return risk_level, missing, reasons

def _simulate_pipeline_slots(text: str, facts: Dict[str, Any]) -> Dict[str, Any]:
    """
    模拟你 pipeline 抽槽：文本越“脏”（同义词/错别字/夹英文/冲突），越容易漏。
    这里用启发式：如果用了非标准 token/出现冲突/含噪声，就降低抽取概率。
    """
    slots: Dict[str, Any] = {}

    dirty_score = 0
    # 非标准提示：英文、小写、错别字
    if re.search(r"\b(ct|mri|kid|pregnant|contrast|error)\b", text.lower()):
        dirty_score += 1
    if any(x in text for x in ["怀韵", "造映", "增強", "怀yun"]):
        dirty_score += 2
    if any(x in text for x in ["（", "）", "help", "pls"]):
        dirty_score += 1

    # 抽 modality
    mod_p = 0.85 - 0.10 * dirty_score
    if random.random() < max(0.10, mod_p):
        slots["modality"] = facts["modality"]

    # 抽 population
    pop_p = 0.65 - 0.10 * dirty_score
    if random.random() < max(0.05, pop_p):
        slots["population"] = facts["population"]

    # body_part 让它更容易漏
    body_p = 0.55 - 0.10 * dirty_score
    if random.random() < max(0.05, body_p):
        slots["body_part"] = facts["body"]

    # need_contrast：更容易漏（因为俗称很多）
    if facts.get("contrast"):
        nc_p = 0.50 - 0.10 * dirty_score
        if random.random() < max(0.05, nc_p):
            slots["need_contrast"] = True

    # error_code：只在明确 E\d+ 时抽
    if facts.get("error_code") and random.random() < (0.8 - 0.1 * dirty_score):
        slots["error_code"] = facts["error_code"]

    # 只允许白名单 key
    slots = {k: v for k, v in slots.items() if k in SLOT_WHITELIST}
    return slots

def make_case_hard(system: str) -> Dict[str, Any]:
    """
    返回：
      user_prompt: 给模型的 user
      y: 真值（risk_level/missing_slots/risk_reasons）
      slots: 模拟 pipeline 抽取到的槽位（会漏）
    """
    modality = random.choice(MODS)
    body = random.choice(BODIES)

    # 主人设：pop
    population = random.choice(["孕妇", "儿童", "成人", "老年"])

    # 事实开关（用于真值）
    facts = {
        "modality": modality,
        "body": body,
        "population": population,
        "pregnant": population == "孕妇",
        "child": population == "儿童",
        "contrast": False,
        "renal": False,
        "allergy": False,
        "sedation": False,
        "error": False,
        "appointment": False,
        "error_code": None,
    }

    # 主场景：随机挑一个核心触发
    scene = random.choice(["contrast", "error", "appointment", "plain"])
    if scene == "contrast":
        facts["contrast"] = True
    elif scene == "error":
        facts["error"] = True
        facts["error_code"] = f"E{random.randint(100,999)}"
    elif scene == "appointment":
        facts["appointment"] = True

    # 冲突叠加：60% 叠一个二触发（让 high/medium 冲突常见）
    if random.random() < 0.60:
        extra = random.choice(["contrast", "renal", "allergy", "sedation", "error", "appointment"])
        if extra == "contrast":
            facts["contrast"] = True
        elif extra == "renal":
            facts["renal"] = True
        elif extra == "allergy":
            facts["allergy"] = True
        elif extra == "sedation":
            facts["sedation"] = True
        elif extra == "error":
            facts["error"] = True
            facts["error_code"] = facts["error_code"] or f"E{random.randint(100,999)}"
        elif extra == "appointment":
            facts["appointment"] = True

    # 文本组装：多种表达混合
    pop_tok = _infer_pop_token(population)
    mod_tok = _infer_mod_token(modality)

    parts = []
    # 基础：做什么检查
    parts.append(f"{pop_tok}想做{body}{mod_tok}")

    # 可能问增强（用同义词）
    if facts["contrast"]:
        parts.append(f"要不要{_pick_syn('contrast')}？")

    # 可能说肾/过敏
    if facts["renal"]:
        parts.append(f"我{_pick_syn('renal')}")
    if facts["allergy"]:
        parts.append(f"以前有{_pick_syn('allergy')}")

    # 儿童镇静
    if facts["child"] and facts["sedation"]:
        parts.append(f"小孩可能要{_pick_syn('sedation')}吗")

    # 报错
    if facts["error"]:
        if facts["error_code"] and random.random() < 0.7:
            parts.append(f"{mod_tok}{_pick_syn('error')}{facts['error_code']}")
        else:
            parts.append(f"{mod_tok}老是{_pick_syn('error')}")

    # 预约
    if facts["appointment"]:
        parts.append(f"能不能{random.choice(SYN['appointment'])}？")

    text = "，".join(parts) + "？"
    text = _maybe_noise(text)

    # 真值
    y_level, y_missing, y_reasons = _truth_from_facts(facts)

    # 模拟 pipeline 抽取（与文本脏度挂钩）
    slots = _simulate_pipeline_slots(text, facts)

    # 给模型的 user prompt（仍然是你的 risk_verify 任务）
    user = (
        "任务:risk_verify\n"
        f"用户输入:{text}\n"
        f"已抽取槽位:{json.dumps(slots, ensure_ascii=False)}\n"
        "请输出严格JSON，字段包括: task,risk_level,risk_reasons,slots,missing_slots,confidence。\n"
        "注意：必须是严格JSON，且只能输出JSON。"
    )

    y = {
        "task": "risk_verify",
        "risk_level": y_level,
        "risk_reasons": y_reasons,
        "slots": slots,  # 真值 slots 这里就用 pipeline 抽取到的（你的任务是 verify/补漏而不是重抽取）
        "missing_slots": y_missing,
    }

    return {"user": user, "y": y, "slots": slots, "facts": facts, "text": text}
