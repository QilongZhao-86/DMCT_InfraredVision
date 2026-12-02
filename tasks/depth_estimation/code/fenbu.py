#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import math
import json
import argparse
from pathlib import Path


STAT_LINE_RE = re.compile(
    r'^\s*\[(?P<name>[^\]]+)\]\s+'
    r'shape=(?P<shape>\([^\)]*\))\s+'
    r'mean=(?P<mean>[-+eE0-9\.]+)\s+'
    r'std=(?P<std>[-+eE0-9\.]+)\s+'
    r'min=(?P<min>[-+eE0-9\.]+)\s+'
    r'max=(?P<max>[-+eE0-9\.]+)\s+'
    r'abs_mean=(?P<abs_mean>[-+eE0-9\.]+)\s*$'
)

HIST_LINE_RE = re.compile(
    r'^\s*\[(?P<name>[^\]]+)\s+hist\]\s+'
    r'bins=(?P<bins>\d+)\s+'
    r'range=\((?P<range_min>[-+eE0-9\.]+),\s*(?P<range_max>[-+eE0-9\.]+)\)\s+'
    r'counts=\[(?P<counts>.*)\]\s*$'
)

TOP_LINE_RE = re.compile(
    r'^\s*top1_mean=(?P<top1>[-+eE0-9\.]+)\s+entropy_mean=(?P<entropy>[-+eE0-9\.]+)\s*$'
)


def parse_counts(counts_str: str):
    if not counts_str.strip():
        return []
    return [float(x.strip()) for x in counts_str.split(",") if x.strip()]


def normalize_hist(counts):
    s = sum(counts)
    if s <= 0:
        return [0.0 for _ in counts]
    return [c / s for c in counts]


def l1_distance(p, q):
    return sum(abs(a - b) for a, b in zip(p, q))


def l2_distance(p, q):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, q)))


def js_divergence(p, q, eps=1e-12):
    m = [(a + b) / 2.0 for a, b in zip(p, q)]

    def kl(a, b):
        out = 0.0
        for x, y in zip(a, b):
            x = max(x, eps)
            y = max(y, eps)
            out += x * math.log(x / y)
        return out

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def parse_log_file(path: Path):
    text = path.read_text(encoding="utf-8", errors="ignore").splitlines()

    stats = {}
    hists = {}
    extras = {}

    for line in text:
        line = line.rstrip()

        m = STAT_LINE_RE.match(line)
        if m:
            name = m.group("name").strip()
            stats[name] = {
                "shape": m.group("shape"),
                "mean": float(m.group("mean")),
                "std": float(m.group("std")),
                "min": float(m.group("min")),
                "max": float(m.group("max")),
                "abs_mean": float(m.group("abs_mean")),
            }
            continue

        m = HIST_LINE_RE.match(line)
        if m:
            name = m.group("name").strip()
            hists[name] = {
                "bins": int(m.group("bins")),
                "range_min": float(m.group("range_min")),
                "range_max": float(m.group("range_max")),
                "counts": parse_counts(m.group("counts")),
            }
            continue

        m = TOP_LINE_RE.match(line)
        if m:
            extras["probs_summary"] = {
                "top1_mean": float(m.group("top1")),
                "entropy_mean": float(m.group("entropy")),
            }

    return {
        "stats": stats,
        "hists": hists,
        "extras": extras,
    }


def compare_stats(stats_a, stats_b):
    shared = sorted(set(stats_a.keys()) & set(stats_b.keys()))
    rows = []

    for key in shared:
        a = stats_a[key]
        b = stats_b[key]
        rows.append({
            "name": key,
            "shape_a": a["shape"],
            "shape_b": b["shape"],
            "mean_a": a["mean"],
            "mean_b": b["mean"],
            "mean_diff": b["mean"] - a["mean"],
            "std_a": a["std"],
            "std_b": b["std"],
            "std_diff": b["std"] - a["std"],
            "min_a": a["min"],
            "min_b": b["min"],
            "max_a": a["max"],
            "max_b": b["max"],
            "abs_mean_a": a["abs_mean"],
            "abs_mean_b": b["abs_mean"],
            "abs_mean_diff": b["abs_mean"] - a["abs_mean"],
        })

    return rows


def compare_hists(hists_a, hists_b):
    shared = sorted(set(hists_a.keys()) & set(hists_b.keys()))
    rows = []

    for key in shared:
        a = hists_a[key]
        b = hists_b[key]

        if a["bins"] != b["bins"]:
            rows.append({
                "name": key,
                "status": "bins_mismatch",
                "bins_a": a["bins"],
                "bins_b": b["bins"],
            })
            continue

        if len(a["counts"]) != len(b["counts"]):
            rows.append({
                "name": key,
                "status": "count_len_mismatch",
                "len_a": len(a["counts"]),
                "len_b": len(b["counts"]),
            })
            continue

        pa = normalize_hist(a["counts"])
        pb = normalize_hist(b["counts"])

        rows.append({
            "name": key,
            "status": "ok",
            "bins": a["bins"],
            "range_a": (a["range_min"], a["range_max"]),
            "range_b": (b["range_min"], b["range_max"]),
            "l1": l1_distance(pa, pb),
            "l2": l2_distance(pa, pb),
            "js": js_divergence(pa, pb),
            "counts_a": a["counts"],
            "counts_b": b["counts"],
        })

    return rows


def format_float(x, nd=6):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(
    out_path: Path,
    name_a: str,
    name_b: str,
    parsed_a,
    parsed_b,
    stat_rows,
    hist_rows,
):
    lines = []
    lines.append(f"=== Compare Debug Logs ===")
    lines.append(f"A: {name_a}")
    lines.append(f"B: {name_b}")
    lines.append("")

    only_a_stats = sorted(set(parsed_a["stats"]) - set(parsed_b["stats"]))
    only_b_stats = sorted(set(parsed_b["stats"]) - set(parsed_a["stats"]))
    only_a_hists = sorted(set(parsed_a["hists"]) - set(parsed_b["hists"]))
    only_b_hists = sorted(set(parsed_b["hists"]) - set(parsed_a["hists"]))

    lines.append("[Stats only in A]")
    lines.extend(only_a_stats or ["(none)"])
    lines.append("")

    lines.append("[Stats only in B]")
    lines.extend(only_b_stats or ["(none)"])
    lines.append("")

    lines.append("[Hists only in A]")
    lines.extend(only_a_hists or ["(none)"])
    lines.append("")

    lines.append("[Hists only in B]")
    lines.extend(only_b_hists or ["(none)"])
    lines.append("")

    if "probs_summary" in parsed_a["extras"] or "probs_summary" in parsed_b["extras"]:
        lines.append("[Probs Summary]")
        pa = parsed_a["extras"].get("probs_summary", {})
        pb = parsed_b["extras"].get("probs_summary", {})
        lines.append(
            f"top1_mean: {name_a}={format_float(pa.get('top1_mean', float('nan')))} | "
            f"{name_b}={format_float(pb.get('top1_mean', float('nan')))} | "
            f"diff={format_float(pb.get('top1_mean', 0.0) - pa.get('top1_mean', 0.0))}"
        )
        lines.append(
            f"entropy_mean: {name_a}={format_float(pa.get('entropy_mean', float('nan')))} | "
            f"{name_b}={format_float(pb.get('entropy_mean', float('nan')))} | "
            f"diff={format_float(pb.get('entropy_mean', 0.0) - pa.get('entropy_mean', 0.0))}"
        )
        lines.append("")

    lines.append("=== Stat Differences ===")
    important = [
        "seed_b_centers",
        "b_centers_final_before_interp",
        "b_centers_interp",
        "metric_depth",
        "probs",
        "max_prob",
        "argmax_bin",
        "x_d0",
    ]
    important_rows = [r for r in stat_rows if r["name"] in important]
    other_rows = [r for r in stat_rows if r["name"] not in important]

    def dump_stat_block(rows, title):
        lines.append(f"[{title}]")
        if not rows:
            lines.append("(none)")
            lines.append("")
            return
        for r in rows:
            lines.append(
                f"{r['name']}: "
                f"mean {name_a}={format_float(r['mean_a'])} -> {name_b}={format_float(r['mean_b'])} "
                f"(diff={format_float(r['mean_diff'])}), "
                f"std {name_a}={format_float(r['std_a'])} -> {name_b}={format_float(r['std_b'])} "
                f"(diff={format_float(r['std_diff'])}), "
                f"abs_mean diff={format_float(r['abs_mean_diff'])}"
            )
        lines.append("")

    dump_stat_block(important_rows, "Important Stats")
    dump_stat_block(other_rows, "Other Stats")

    lines.append("=== Histogram Differences ===")
    ok_rows = [r for r in hist_rows if r["status"] == "ok"]
    bad_rows = [r for r in hist_rows if r["status"] != "ok"]

    ok_rows = sorted(ok_rows, key=lambda x: x["js"], reverse=True)

    lines.append("[Sorted by JS divergence desc]")
    if ok_rows:
        for r in ok_rows:
            lines.append(
                f"{r['name']}: JS={format_float(r['js'])}, "
                f"L1={format_float(r['l1'])}, "
                f"L2={format_float(r['l2'])}, "
                f"range_a={r['range_a']}, range_b={r['range_b']}"
            )
    else:
        lines.append("(none)")
    lines.append("")

    lines.append("[Histogram Parse Issues]")
    if bad_rows:
        for r in bad_rows:
            lines.append(json.dumps(r, ensure_ascii=False))
    else:
        lines.append("(none)")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_a", type=str, default='./ir_final_new_adapter_test.log')
    parser.add_argument("--log_b", type=str, default='./ir_final_new_adapter_no_ng_test.log')
    parser.add_argument("--name_a", type=str, default="ng+adapter")
    parser.add_argument("--name_b", type=str, default="no-ng")
    parser.add_argument("--out", type=str, default="compare_report.txt")
    args = parser.parse_args()

    log_a = Path(args.log_a)
    log_b = Path(args.log_b)
    out_path = Path(args.out)

    parsed_a = parse_log_file(log_a)
    parsed_b = parse_log_file(log_b)

    stat_rows = compare_stats(parsed_a["stats"], parsed_b["stats"])
    hist_rows = compare_hists(parsed_a["hists"], parsed_b["hists"])

    write_report(
        out_path=out_path,
        name_a=args.name_a,
        name_b=args.name_b,
        parsed_a=parsed_a,
        parsed_b=parsed_b,
        stat_rows=stat_rows,
        hist_rows=hist_rows,
    )

    print(f"[Done] report saved to: {out_path}")


if __name__ == "__main__":
    main()