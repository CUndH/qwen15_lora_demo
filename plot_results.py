# plot_results.py
import os
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

CSV_PATH = os.environ.get("CSV_PATH", "results.csv")
OUT_ROOT = Path(os.environ.get("OUT_ROOT", "sweeps"))

def load_rows(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # numeric casts
            r["lr"] = float(r["lr"])
            r["r"] = int(r["r"])
            r["epochs"] = int(r["epochs"])
            r["max_length"] = int(r["max_length"])
            r["train_n"] = int(r["train_n"])
            r["score"] = float(r["score"])
            for k in ["lora_json_parse_rate","lora_risk_level_acc","lora_missing_recall","lora_avg_latency_ms","train_seconds","eval_seconds"]:
                r[k] = float(r[k])
            rows.append(r)
    return rows

def plot_lr_curves(rows, metric, group_by=("r","train_n")):
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r[g] for g in group_by)
        groups[key].append(r)

    plt.figure()
    for key, items in sorted(groups.items()):
        items = sorted(items, key=lambda x: x["lr"])
        xs = [it["lr"] for it in items]
        ys = [it[metric] for it in items]
        label = f"{group_by[0]}={key[0]}, {group_by[1]}={key[1]}"
        plt.plot(xs, ys, marker="o", label=label)
    plt.xlabel("learning_rate")
    plt.ylabel(metric)
    plt.title(metric + " vs learning_rate (grouped)")
    plt.legend()
    plt.show()

def plot_heatmap_lr_r(rows, metric, train_n_pick=None):
    # 选一个 train_n（默认取最大）
    if train_n_pick is None:
        train_n_pick = max(r["train_n"] for r in rows)

    subset = [r for r in rows if r["train_n"] == train_n_pick]
    lrs = sorted(set(r["lr"] for r in subset))
    rs = sorted(set(r["r"] for r in subset))

    # grid
    grid = [[None for _ in lrs] for _ in rs]
    for r in subset:
        i = rs.index(r["r"])
        j = lrs.index(r["lr"])
        # 若同格多条（比如 epochs 变化），取最高
        val = r[metric]
        if grid[i][j] is None or val > grid[i][j]:
            grid[i][j] = val

    # replace None with min
    vals = [v for row in grid for v in row if v is not None]
    fill = min(vals) if vals else 0.0
    z = [[fill if v is None else v for v in row] for row in grid]

    plt.figure()
    plt.imshow(z, aspect="auto")
    plt.xticks(range(len(lrs)), [str(x) for x in lrs])
    plt.yticks(range(len(rs)), [str(x) for x in rs])
    plt.xlabel("learning_rate")
    plt.ylabel("lora_r (rank)")
    plt.title(f"Heatmap {metric} (train_n={train_n_pick})")

    # annotate
    for i in range(len(rs)):
        for j in range(len(lrs)):
            plt.text(j, i, f"{z[i][j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar()
    plt.show()

def plot_train_size_tradeoff(rows, metric):
    # 取每个 train_n 下 score 最大的那条，画 train_n -> metric
    best_by_n = {}
    for r in rows:
        n = r["train_n"]
        if n not in best_by_n or r["score"] > best_by_n[n]["score"]:
            best_by_n[n] = r

    xs = sorted(best_by_n.keys())
    ys = [best_by_n[n][metric] for n in xs]

    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xlabel("TRAIN_N")
    plt.ylabel(metric)
    plt.title(f"Best {metric} vs TRAIN_N (best score per TRAIN_N)")
    plt.show()

def plot_overfit_curve(run_out_dir: str):
    # 读 train_log.jsonl，画 train_loss 与 eval_loss
    log_path = Path(run_out_dir) / "train_log.jsonl"
    if not log_path.exists():
        print("train_log.jsonl not found:", str(log_path))
        return

    steps_train, loss_train = [], []
    steps_eval, loss_eval = [], []

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if "loss" in obj and "eval_loss" not in obj and "step" in obj:
                steps_train.append(obj["step"])
                loss_train.append(obj["loss"])
            if "eval_loss" in obj and "step" in obj:
                steps_eval.append(obj["step"])
                loss_eval.append(obj["eval_loss"])

    plt.figure()
    if steps_train:
        plt.plot(steps_train, loss_train, marker="o", label="train_loss")
    if steps_eval:
        plt.plot(steps_eval, loss_eval, marker="o", label="eval_loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title(f"Overfit curve: {run_out_dir}")
    plt.legend()
    plt.show()

def pick_best_run(rows):
    best = max(rows, key=lambda r: r["score"])
    return best

def main():
    rows = load_rows(CSV_PATH)
    if not rows:
        print("No rows found in", CSV_PATH)
        return

    # 1) 曲线（lr 维度）
    plot_lr_curves(rows, "lora_risk_level_acc", group_by=("r","train_n"))
    plot_lr_curves(rows, "lora_missing_recall", group_by=("r","train_n"))
    plot_lr_curves(rows, "lora_json_parse_rate", group_by=("r","train_n"))
    plot_lr_curves(rows, "lora_avg_latency_ms", group_by=("r","train_n"))

    # 2) Heatmap（lr × r）
    plot_heatmap_lr_r(rows, "lora_risk_level_acc")
    plot_heatmap_lr_r(rows, "lora_missing_recall")

    # 3) 数据规模对比
    plot_train_size_tradeoff(rows, "lora_risk_level_acc")
    plot_train_size_tradeoff(rows, "lora_missing_recall")
    plot_train_size_tradeoff(rows, "score")

    # 4) 过拟合曲线（挑最优那条 run）
    best = pick_best_run(rows)
    print("BEST RUN:", best)
    plot_overfit_curve(best["out_dir"])

if __name__ == "__main__":
    main()
