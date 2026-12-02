import os
import re
import ast
import math
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(".")
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "plot_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEBLUR_LOGS = [
    "DeblurGANv2.log",
    "fftformer_infer.log",
    "HM-TIR.log",
    "MIMO.log",
    "stripe_former.log",
]

TRAIN_LOGS = {
    "ir": ROOT / "ir.log",
    "ir_no_ng": ROOT / "ir_final_new_pure_test.log",
    "ir_ng": ROOT / "ir_final_new_adapter_hlup_test.log",
}


def safe_float(x):
    x = x.strip()
    if x.lower() == "nan":
        return float("nan")
    return float(x)


def parse_last_metrics_from_log(log_path: Path):
    """
    从单个 deblur log 中提取最后一次出现的:
    metrics: {...}
    weighted_metrics: {...}
    """
    if not log_path.exists():
        print(f"[Warning] log not found: {log_path}")
        return None

    text = log_path.read_text(encoding="utf-8", errors="ignore")

    metrics_matches = re.findall(r"metrics:\s*(\{.*?\})", text)
    weighted_matches = re.findall(r"weighted_metrics:\s*(\{.*?\})", text)

    if not metrics_matches:
        print(f"[Warning] no metrics found in: {log_path}")
        return None

    raw_metrics = metrics_matches[-1]
    raw_weighted = weighted_matches[-1] if weighted_matches else None

    # 把 nan 替换成 None 再解析
    raw_metrics_clean = raw_metrics.replace("nan", "None")
    metrics = ast.literal_eval(raw_metrics_clean)

    weighted_metrics = None
    if raw_weighted is not None:
        raw_weighted_clean = raw_weighted.replace("nan", "None")
        weighted_metrics = ast.literal_eval(raw_weighted_clean)

    return {
        "metrics": metrics,
        "weighted_metrics": weighted_metrics,
    }


def collect_deblur_metrics():
    """
    收集所有 deblur 方法的 metrics
    """
    all_results = {}
    for log_name in DEBLUR_LOGS:
        log_path = RESULTS_DIR / log_name
        method = log_name.replace(".log", "")
        parsed = parse_last_metrics_from_log(log_path)
        if parsed is not None:
            all_results[method] = parsed
    return all_results


def plot_deblur_bar_charts(all_results):
    """
    对 metrics 和 weighted_metrics 各画一组柱状图
    """
    if not all_results:
        print("[Warning] no deblur metrics to plot.")
        return

    methods = list(all_results.keys())

    metrics_keys = list(next(iter(all_results.values()))["metrics"].keys())

    # 普通 metrics
    for group_name in ["metrics", "weighted_metrics"]:
        sample = next(iter(all_results.values())).get(group_name)
        if sample is None:
            print(f"[Warning] no {group_name} found.")
            continue

        keys = list(sample.keys())

        for key in keys:
            values = []
            valid_methods = []

            for method in methods:
                val = all_results[method].get(group_name, None)
                if val is None:
                    continue
                v = val.get(key, None)
                if v is None:
                    v = float("nan")
                values.append(v)
                valid_methods.append(method)

            if not valid_methods:
                continue

            plt.figure(figsize=(10, 5))
            plt.bar(valid_methods, values)
            plt.title(f"{group_name} - {key}")
            plt.ylabel(key)
            plt.xticks(rotation=30)
            plt.tight_layout()
            out_path = OUT_DIR / f"{group_name}_{key}.png"
            plt.savefig(out_path, dpi=200)
            plt.close()

    # 额外画一个总览文本图，方便快速看
    summary_txt = []
    summary_txt.append("=== Deblur Metrics Summary ===\n")
    for method, content in all_results.items():
        summary_txt.append(f"[{method}]")
        summary_txt.append(f"metrics: {content['metrics']}")
        summary_txt.append(f"weighted_metrics: {content['weighted_metrics']}")
        summary_txt.append("")
    (OUT_DIR / "deblur_metrics_summary.txt").write_text(
        "\n".join(summary_txt), encoding="utf-8"
    )


def parse_train_val_log(log_path: Path):
    """
    解析训练日志，提取：
    [Train][Epoch 30] silog_loss: 1.0178 grad_loss: 1.4161 total_loss: 1.1594 time: 170.0s
    [Val][Epoch 30] a1: 0.7514 a2: 0.9757 a3: 0.9991 abs_rel: 0.1805 rmse: 4.4193 ...
    """
    if not log_path.exists():
        print(f"[Warning] train log not found: {log_path}")
        return None

    train_pattern = re.compile(
        r"\[Train\]\[Epoch\s+(\d+)\]\s+"
        r"silog_loss:\s+([-\d\.nan]+)\s+"
        r"grad_loss:\s+([-\d\.nan]+)\s+"
        r"total_loss:\s+([-\d\.nan]+)\s+"
        r"time:\s+([-\d\.nan]+)s"
    )

    val_pattern = re.compile(
        r"\[Val\]\[Epoch\s+(\d+)\]\s+"
        r"a1:\s+([-\d\.nan]+)\s+"
        r"a2:\s+([-\d\.nan]+)\s+"
        r"a3:\s+([-\d\.nan]+)\s+"
        r"abs_rel:\s+([-\d\.nan]+)\s+"
        r"rmse:\s+([-\d\.nan]+)\s+"
        r"log_10:\s+([-\d\.nan]+)\s+"
        r"rmse_log:\s+([-\d\.nan]+)\s+"
        r"silog:\s+([-\d\.nan]+)\s+"
        r"sq_rel:\s+([-\d\.nan]+)"
    )

    epochs_train = []
    train_data = {
        "silog_loss": [],
        "grad_loss": [],
        "total_loss": [],
        "time": [],
    }

    epochs_val = []
    val_data = {
        "a1": [],
        "a2": [],
        "a3": [],
        "abs_rel": [],
        "rmse": [],
        "log_10": [],
        "rmse_log": [],
        "silog": [],
        "sq_rel": [],
    }

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            m_train = train_pattern.search(line)
            if m_train:
                epoch = int(m_train.group(1))
                epochs_train.append(epoch)
                train_data["silog_loss"].append(safe_float(m_train.group(2)))
                train_data["grad_loss"].append(safe_float(m_train.group(3)))
                train_data["total_loss"].append(safe_float(m_train.group(4)))
                train_data["time"].append(safe_float(m_train.group(5)))
                continue

            m_val = val_pattern.search(line)
            if m_val:
                epoch = int(m_val.group(1))
                epochs_val.append(epoch)
                val_data["a1"].append(safe_float(m_val.group(2)))
                val_data["a2"].append(safe_float(m_val.group(3)))
                val_data["a3"].append(safe_float(m_val.group(4)))
                val_data["abs_rel"].append(safe_float(m_val.group(5)))
                val_data["rmse"].append(safe_float(m_val.group(6)))
                val_data["log_10"].append(safe_float(m_val.group(7)))
                val_data["rmse_log"].append(safe_float(m_val.group(8)))
                val_data["silog"].append(safe_float(m_val.group(9)))
                val_data["sq_rel"].append(safe_float(m_val.group(10)))
                continue

    return {
        "epochs_train": epochs_train,
        "train": train_data,
        "epochs_val": epochs_val,
        "val": val_data,
    }


def plot_single_curve(x_dict, y_key, title, out_path, ylabel=None):
    """
    x_dict:
    {
        "ir": {"x": [...], "y": [...]},
        "ir_test": ...
    }
    """
    plt.figure(figsize=(10, 5))
    for name, content in x_dict.items():
        x = content["x"]
        y = content["y"]
        if len(x) == 0 or len(y) == 0:
            continue
        plt.plot(x, y, marker="o", label=name)

    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel if ylabel else y_key)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_train_val_curves(all_logs):
    """
    为 ir.log / ir_test.log / ir_ng.log 画训练曲线
    """
    parsed_logs = {}
    for name, path in all_logs.items():
        parsed = parse_train_val_log(path)
        if parsed is not None:
            parsed_logs[name] = parsed

    if not parsed_logs:
        print("[Warning] no train/val logs parsed.")
        return

    # Train 曲线
    train_keys = ["silog_loss", "grad_loss", "total_loss", "time"]
    for key in train_keys:
        x_dict = {}
        for name, parsed in parsed_logs.items():
            x_dict[name] = {
                "x": parsed["epochs_train"],
                "y": parsed["train"][key],
            }
        plot_single_curve(
            x_dict,
            key,
            f"Train Curve - {key}",
            OUT_DIR / f"train_{key}.png",
            ylabel=key,
        )

    # Val 曲线
    val_keys = ["a1", "a2", "a3", "abs_rel", "rmse", "log_10", "rmse_log", "silog", "sq_rel"]
    for key in val_keys:
        x_dict = {}
        for name, parsed in parsed_logs.items():
            x_dict[name] = {
                "x": parsed["epochs_val"],
                "y": parsed["val"][key],
            }
        plot_single_curve(
            x_dict,
            key,
            f"Val Curve - {key}",
            OUT_DIR / f"val_{key}.png",
            ylabel=key,
        )

    # 再输出一个最终指标汇总
    summary_lines = []
    summary_lines.append("=== Train/Val Final Summary ===\n")

    for name, parsed in parsed_logs.items():
        summary_lines.append(f"[{name}]")

        if parsed["epochs_train"]:
            idx_t = -1
            summary_lines.append(
                f"Last Train Epoch {parsed['epochs_train'][idx_t]}: "
                f"silog_loss={parsed['train']['silog_loss'][idx_t]}, "
                f"grad_loss={parsed['train']['grad_loss'][idx_t]}, "
                f"total_loss={parsed['train']['total_loss'][idx_t]}, "
                f"time={parsed['train']['time'][idx_t]}"
            )

        if parsed["epochs_val"]:
            idx_v = -1
            summary_lines.append(
                f"Last Val Epoch {parsed['epochs_val'][idx_v]}: "
                f"a1={parsed['val']['a1'][idx_v]}, "
                f"a2={parsed['val']['a2'][idx_v]}, "
                f"a3={parsed['val']['a3'][idx_v]}, "
                f"abs_rel={parsed['val']['abs_rel'][idx_v]}, "
                f"rmse={parsed['val']['rmse'][idx_v]}, "
                f"log_10={parsed['val']['log_10'][idx_v]}, "
                f"rmse_log={parsed['val']['rmse_log'][idx_v]}, "
                f"silog={parsed['val']['silog'][idx_v]}, "
                f"sq_rel={parsed['val']['sq_rel'][idx_v]}"
            )

        summary_lines.append("")

    (OUT_DIR / "train_val_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )


def main():
    print("[1/2] Parsing deblur logs...")
    deblur_results = collect_deblur_metrics()
    plot_deblur_bar_charts(deblur_results)

    print("[2/2] Parsing train/val logs...")
    plot_train_val_curves(TRAIN_LOGS)

    print(f"[Done] Figures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
# import torch
# from pathlib import Path


# ROOT = Path(".")

# CKPT_DIRS = {
#     "ir": ROOT / "checkpoints_ir",
#     "ir_ng": ROOT / "checkpoints_ir_ng",
#     "ir_test": ROOT / "checkpoints_ir_test",
# }


# def find_ckpt_file(ckpt_dir: Path):
#     candidates = [
#         ckpt_dir / "best.pt",
#         ckpt_dir / "latest.pt",
#     ]
#     for p in candidates:
#         if p.exists():
#             return p
#     return None


# def extract_state_dict(obj):
#     """
#     尽量从 checkpoint 中提取真正的参数字典
#     兼容常见保存格式
#     """
#     if not isinstance(obj, dict):
#         return None

#     # 情况1：本身就是 state_dict
#     if all(isinstance(k, str) for k in obj.keys()):
#         tensor_like_count = 0
#         for v in obj.values():
#             if torch.is_tensor(v):
#                 tensor_like_count += 1
#         if tensor_like_count > 0:
#             return obj

#     # 情况2：常见字段
#     for key in ["state_dict", "model", "model_state_dict", "net", "network", "module"]:
#         if key in obj and isinstance(obj[key], dict):
#             candidate = obj[key]
#             tensor_like_count = 0
#             for v in candidate.values():
#                 if torch.is_tensor(v):
#                     tensor_like_count += 1
#             if tensor_like_count > 0:
#                 return candidate

#     # 情况3：嵌套里再找一层
#     for k, v in obj.items():
#         if isinstance(v, dict):
#             candidate = extract_state_dict(v)
#             if candidate is not None:
#                 return candidate

#     return None


# def load_ckpt_keys_and_shapes(ckpt_path: Path):
#     print(f"[Load] {ckpt_path}")
#     ckpt = torch.load(ckpt_path, map_location="cpu")

#     state_dict = extract_state_dict(ckpt)
#     if state_dict is None:
#         raise RuntimeError(f"Cannot find state_dict in: {ckpt_path}")

#     keys = set(state_dict.keys())
#     shapes = {}
#     for k, v in state_dict.items():
#         if torch.is_tensor(v):
#             shapes[k] = tuple(v.shape)
#         else:
#             shapes[k] = str(type(v))

#     return state_dict, keys, shapes


# def write_lines(path: Path, lines):
#     path.write_text("\n".join(lines), encoding="utf-8")


# def main():
#     out_dir = ROOT / "ckpt_compare_outputs"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     ckpt_files = {}
#     for name, ckpt_dir in CKPT_DIRS.items():
#         ckpt_path = find_ckpt_file(ckpt_dir)
#         if ckpt_path is None:
#             print(f"[Warning] No best.pt/latest.pt found in {ckpt_dir}")
#         else:
#             ckpt_files[name] = ckpt_path

#     if len(ckpt_files) < 2:
#         print("[Error] Need at least two checkpoints to compare.")
#         return

#     loaded = {}
#     for name, path in ckpt_files.items():
#         state_dict, keys, shapes = load_ckpt_keys_and_shapes(path)
#         loaded[name] = {
#             "path": path,
#             "state_dict": state_dict,
#             "keys": keys,
#             "shapes": shapes,
#         }

#     names = list(loaded.keys())

#     summary = []
#     summary.append("=== Checkpoint Key Comparison Summary ===")
#     summary.append("")

#     for name in names:
#         summary.append(f"[{name}]")
#         summary.append(f"path: {loaded[name]['path']}")
#         summary.append(f"num_keys: {len(loaded[name]['keys'])}")
#         summary.append("")

#     # 三者公共 key
#     common_keys = set.intersection(*(loaded[name]["keys"] for name in names))
#     summary.append(f"[Common keys across all checkpoints] {len(common_keys)}")
#     summary.append("")

#     # 各自独有 key
#     for name in names:
#         other_names = [n for n in names if n != name]
#         other_union = set.union(*(loaded[n]["keys"] for n in other_names)) if other_names else set()
#         unique_keys = loaded[name]["keys"] - other_union

#         summary.append(f"[Unique keys in {name}] {len(unique_keys)}")
#         for k in sorted(unique_keys):
#             summary.append(k)
#         summary.append("")

#         write_lines(out_dir / f"{name}_unique_keys.txt", sorted(unique_keys))

#     # 两两比较
#     for i in range(len(names)):
#         for j in range(i + 1, len(names)):
#             a = names[i]
#             b = names[j]

#             keys_a = loaded[a]["keys"]
#             keys_b = loaded[b]["keys"]

#             only_a = sorted(keys_a - keys_b)
#             only_b = sorted(keys_b - keys_a)
#             shared = sorted(keys_a & keys_b)

#             summary.append(f"=== Pairwise: {a} vs {b} ===")
#             summary.append(f"{a} only: {len(only_a)}")
#             summary.append(f"{b} only: {len(only_b)}")
#             summary.append(f"shared: {len(shared)}")
#             summary.append("")

#             write_lines(out_dir / f"{a}_only_vs_{b}.txt", only_a)
#             write_lines(out_dir / f"{b}_only_vs_{a}.txt", only_b)

#             # 比较 shared keys 的 shape
#             shape_mismatch_lines = []
#             for k in shared:
#                 sa = loaded[a]["shapes"].get(k)
#                 sb = loaded[b]["shapes"].get(k)
#                 if sa != sb:
#                     shape_mismatch_lines.append(f"{k}: {a}{sa}  |  {b}{sb}")

#             summary.append(f"shape mismatch between {a} and {b}: {len(shape_mismatch_lines)}")
#             summary.append("")
#             write_lines(out_dir / f"shape_mismatch_{a}_vs_{b}.txt", shape_mismatch_lines)

#     # 公共 key 单独保存
#     write_lines(out_dir / "common_keys_all.txt", sorted(common_keys))
#     write_lines(out_dir / "summary.txt", summary)

#     # 终端打印简版
#     print("\n".join(summary[:40]))
#     print(f"\n[Done] Results saved to: {out_dir}")


# if __name__ == "__main__":
#     main()