# run_sweep.py
import os
import csv
import json
import time
import itertools
import subprocess
from pathlib import Path
import sys

PYTHON = sys.executable

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen1.5-1.8B-Chat")

# ✅ 你要 sweep 的维度（都支持）
GRID = {
    "LR": ["5e-5", "1e-4", "2e-4"],
    "R": ["4", "8", "16"],
    "EPOCHS": ["4"],          # epoch 给大一点，early stop 会自动停
    "MAX_LENGTH": ["256"],
    "TRAIN_N": ["100", "200", "400"],   # ✅ 数据规模对比
}

EVAL_N = int(os.environ.get("EVAL_N", "30"))
VAL_N = int(os.environ.get("VAL_N", "50"))

OUT_ROOT = Path(os.environ.get("OUT_ROOT", "sweeps"))
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CSV_PATH = Path(os.environ.get("CSV_PATH", "results.csv"))
BEST_PATH = Path(os.environ.get("BEST_PATH", "best_config.json"))

# early stopping
EARLY_STOP = os.environ.get("EARLY_STOP", "1")
PATIENCE = os.environ.get("PATIENCE", "2")

def run_cmd(cmd, env):
    t0 = time.time()
    p = subprocess.run(cmd, env=env, text=True)
    dt = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}")
    return dt

def load_eval_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj.get("base"), obj.get("lora")

def score(lora_metrics: dict) -> float:
    """
    ✅ 自动选最优：综合评分（你可以改权重）
    更偏向准确性，其次格式稳定性，再考虑延迟（越低越好）
    """
    parse_rate = float(lora_metrics["json_parse_rate"])
    acc = float(lora_metrics["risk_level_acc"])
    recall = float(lora_metrics["missing_recall"])
    latency = float(lora_metrics["avg_latency_ms"])

    # 延迟归一化：>60s 基本就很差（你的 MPS/CPU 会慢）
    latency_penalty = min(latency / 60000.0, 1.0)

    return (0.50 * acc) + (0.30 * recall) + (0.20 * parse_rate) - (0.10 * latency_penalty)

def iter_grid(grid: dict):
    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    for combo in itertools.product(*values):
        yield dict(zip(keys, combo))

def main():
    write_header = not CSV_PATH.exists()
    best_run = None
    best_score = -1e9

    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "lr", "r", "epochs", "max_length", "train_n", "val_n", "eval_n",
            "out_dir", "train_seconds", "eval_seconds",
            "lora_json_parse_rate", "lora_risk_level_acc", "lora_missing_recall", "lora_avg_latency_ms",
            "score", "lora_schema_valid_rate", "lora_macro_f1", "lora_slot_f1"
        ])
        if write_header:
            w.writeheader()

        for cfg in iter_grid(GRID):
            lr = cfg["LR"]
            r = cfg["R"]
            epochs = cfg["EPOCHS"]
            max_length = cfg["MAX_LENGTH"]
            train_n = cfg["TRAIN_N"]

            run_name = f"lr{lr}_r{r}_e{epochs}_ml{max_length}_tn{train_n}"
            out_dir = str(OUT_ROOT / run_name)
            eval_json_path = str(Path(out_dir) / "eval_result.json")

            env = os.environ.copy()
            env["BASE_MODEL"] = BASE_MODEL
            env["LR"] = str(lr)
            env["R"] = str(r)
            env["EPOCHS"] = str(epochs)
            env["MAX_LENGTH"] = str(max_length)
            env["TRAIN_N"] = str(train_n)
            env["VAL_N"] = str(VAL_N)
            env["OUT_DIR"] = out_dir

            # early stop
            env["EARLY_STOP"] = str(EARLY_STOP)
            env["PATIENCE"] = str(PATIENCE)
            env["EVAL_STEPS"] = env.get("EVAL_STEPS", "50")
            env["SAVE_STEPS"] = env.get("SAVE_STEPS", env["EVAL_STEPS"])

            print("\n==============================")
            print("RUN:", run_name)
            print("OUT_DIR:", out_dir)

            # 1) train
            train_dt = run_cmd([PYTHON, "train.py"], env)

            # 2) eval: ✅ 每组只测 lora（base 不变，没必要每次都测）
            env_eval = env.copy()
            env_eval["MODE"] = "lora"
            env_eval["N"] = str(EVAL_N)
            env_eval["ADAPTER"] = out_dir
            env_eval["LORA_PATH"] = out_dir
            env_eval["EVAL_OUT"] = eval_json_path
            env_eval["MAX_NEW_TOKENS"] = env_eval.get("MAX_NEW_TOKENS", "128")

            eval_dt = run_cmd([PYTHON, "eval.py"], env_eval)

            _base, lora = load_eval_json(eval_json_path)
            if not lora:
                raise RuntimeError(f"eval_result.json missing lora metrics: {eval_json_path}")

            s = score(lora)
            row = {
                "lr": lr,
                "r": r,
                "epochs": epochs,
                "max_length": max_length,
                "train_n": train_n,
                "val_n": VAL_N,
                "eval_n": EVAL_N,
                "out_dir": out_dir,
                "train_seconds": round(train_dt, 2),
                "eval_seconds": round(eval_dt, 2),
                "lora_json_parse_rate": lora["json_parse_rate"],
                "lora_risk_level_acc": lora["risk_level_acc"],
                "lora_missing_recall": lora["missing_recall"],
                "lora_avg_latency_ms": lora["avg_latency_ms"],
                "lora_schema_valid_rate": lora["schema_valid_rate"],
                "lora_macro_f1": lora["macro_f1"],
                "lora_slot_f1": lora["slot_f1"],
                "score": round(s, 6),
            }
            w.writerow(row)
            f.flush()
            print("✅ wrote:", row)

            if s > best_score:
                best_score = s
                best_run = {"score": best_score, "row": row}
                with BEST_PATH.open("w", encoding="utf-8") as bf:
                    json.dump(best_run, bf, ensure_ascii=False, indent=2)
                print("🏆 new best:", best_run)

    print("\nDONE. results saved to:", str(CSV_PATH))
    print("BEST saved to:", str(BEST_PATH))

if __name__ == "__main__":
    main()
