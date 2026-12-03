"""评测脱敏识别器在虚构样本集上的召回率 / 精确率 / 负例误报率。

用法：
    python tools/eval_pii.py --samples .work/samples/samples.jsonl \
                              --labels  .work/samples/labels.jsonl \
                              --report  docs/checks/eval-report.md

口径说明（评测报告与本文一致）：
  * 匹配粒度是「实体区间」：预测区间与标注区间 type/start/end 三者完全相同
    才算命中（TP）；其余预测都算误报（FP）。
  * 召回率 recall    = TP / 正例中该类型的实体数
  * 精确率 precision = TP / 预测出的该类型实体数
  * 负例误报率 fpr   = 负例中「至少误报 1 个该类型实体」的样本数 / 负例总数

门槛（--thresholds 可覆盖，默认取本单 scope 里的口径）：
    phone  recall >= 0.99
    email  recall >= 0.99
    id_card recall >= 1.0   （只统计校验位有效的身份证正例）
    负例误报率 <= 0.01（对 phone/id_card/email/passport 四个类型各自判定）

退出码：0 = 全部达标；1 = 有门槛未达标（CI 里据此让任务失败）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from pii_detector import ENTITY_TYPES, Detector  # noqa: E402

# AC2 要求报告的三类实体（手机号 / 身份证 / 邮箱）
REPORT_TYPES: Tuple[str, ...] = ("phone", "id_card", "email")
# 门槛覆盖的全部类型（护照号本单只统计，不设召回门槛，但负例误报率同样受门槛约束）
GATE_TYPES: Tuple[str, ...] = ("phone", "id_card", "email", "passport")

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "phone.recall_min": 0.99,
    "email.recall_min": 0.99,
    "id_card.recall_min": 1.0,
    "negative_fpr_max": 0.01,
}


# --------------------------------------------------------------------------
# 数据读取
# --------------------------------------------------------------------------
def _display_path(path: str) -> str:
    """把路径渲染成仓库内相对路径，避免报告里泄漏本机绝对路径。"""
    try:
        rel = os.path.relpath(os.path.abspath(path), REPO_ROOT)
    except ValueError:
        return os.path.basename(path)
    if rel.startswith(".."):
        return os.path.basename(path)
    return rel.replace(os.sep, "/")


def load_jsonl(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset(samples_path: str, labels_path: str) -> List[Dict[str, object]]:
    samples = load_jsonl(samples_path)
    labels = {row["id"]: row for row in load_jsonl(labels_path)}
    merged: List[Dict[str, object]] = []
    for s in samples:
        sid = s["id"]
        if sid not in labels:
            raise SystemExit(f"样本 {sid} 在标注文件里没有对应行")
        merged.append(
            {
                "id": sid,
                "text": s["text"],
                "label": labels[sid]["label"],
                "entity_type": labels[sid]["entity_type"],
                "entities": labels[sid]["entities"],
            }
        )
    return merged


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------
def evaluate(rows: List[Dict[str, object]], detector: Detector) -> Dict[str, object]:
    """跑一遍评测，返回逐类型统计与逐样本明细。"""
    stats: Dict[str, Dict[str, int]] = {
        t: {"tp": 0, "fp": 0, "fn": 0, "gold": 0, "pred": 0} for t in ENTITY_TYPES
    }
    neg_total = 0
    neg_fp_samples: Dict[str, int] = {t: 0 for t in ENTITY_TYPES}
    details: List[Dict[str, object]] = []

    for row in rows:
        text = str(row["text"])
        gold = row["entities"] or []
        spans = detector.detect(text)

        gold_keys = {(g["type"], g["start"], g["end"]) for g in gold}
        pred_keys = {(s.type, s.start, s.end) for s in spans}

        for t in ENTITY_TYPES:
            g_n = sum(1 for k in gold_keys if k[0] == t)
            p_n = sum(1 for k in pred_keys if k[0] == t)
            tp = sum(1 for k in gold_keys & pred_keys if k[0] == t)
            stats[t]["gold"] += g_n
            stats[t]["pred"] += p_n
            stats[t]["tp"] += tp
            stats[t]["fn"] += g_n - tp
            stats[t]["fp"] += p_n - tp

        if row["label"] == "negative":
            neg_total += 1
            for t in ENTITY_TYPES:
                if any(k[0] == t for k in pred_keys):
                    neg_fp_samples[t] += 1

        details.append(
            {
                "id": row["id"],
                "label": row["label"],
                "entity_type": row["entity_type"],
                "gold": sorted(gold_keys),
                "pred": sorted(pred_keys),
                "matched": sorted(gold_keys & pred_keys),
                "missed": sorted(gold_keys - pred_keys),
                "spurious": sorted(pred_keys - gold_keys),
            }
        )

    metrics: Dict[str, Dict[str, float]] = {}
    for t in ENTITY_TYPES:
        st = stats[t]
        recall = st["tp"] / st["gold"] if st["gold"] else 0.0
        precision = st["tp"] / st["pred"] if st["pred"] else 1.0
        fpr = neg_fp_samples[t] / neg_total if neg_total else 0.0
        metrics[t] = {
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "gold": st["gold"],
            "pred": st["pred"],
            "recall": recall,
            "precision": precision,
            "negative_fpr": fpr,
            "negative_fp_samples": neg_fp_samples[t],
        }

    return {
        "metrics": metrics,
        "details": details,
        "negative_total": neg_total,
        "positive_total": len(rows) - neg_total,
        "sample_total": len(rows),
    }


# --------------------------------------------------------------------------
# 门槛
# --------------------------------------------------------------------------
def check_thresholds(
    metrics: Dict[str, Dict[str, float]],
    thresholds: Dict[str, float],
    gate_types: Sequence[str] = GATE_TYPES,
) -> Tuple[List[Dict[str, object]], bool]:
    """逐条判定门槛，返回 (明细列表, 是否全过)。"""
    checks: List[Dict[str, object]] = []

    for t in gate_types:
        key = t + ".recall_min"
        if key not in thresholds:
            continue
        limit = thresholds[key]
        actual = metrics[t]["recall"]
        ok = actual >= limit - 1e-12
        checks.append(
            {
                "name": t + " 召回率 >= " + format(limit, ".4f"),
                "expected": ">= " + format(limit, ".4f"),
                "actual": format(actual, ".4f"),
                "passed": ok,
            }
        )

    fpr_limit = thresholds["negative_fpr_max"]
    for t in gate_types:
        actual = metrics[t]["negative_fpr"]
        ok = actual <= fpr_limit + 1e-12
        checks.append(
            {
                "name": t + " 负例误报率 <= " + format(fpr_limit, ".4f"),
                "expected": "<= " + format(fpr_limit, ".4f"),
                "actual": format(actual, ".4f"),
                "passed": ok,
            }
        )

    return checks, all(c["passed"] for c in checks)


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------
def render_report(
    result: Dict[str, object],
    checks: List[Dict[str, object]],
    passed: bool,
    thresholds: Dict[str, float],
    samples_path: str,
    labels_path: str,
    profile: str,
) -> str:
    metrics: Dict[str, Dict[str, float]] = result["metrics"]  # type: ignore[assignment]
    lines: List[str] = []
    lines.append("# 脱敏识别评测报告")
    lines.append("")
    lines.append("> 全部数字由 `tools/eval_pii.py` 现算生成；样本全部为合成虚构数据，不含真实个人信息。")
    lines.append("")
    lines.append("## 1. 运行输入")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("| --- | --- |")
    lines.append("| 样本文件 | `" + _display_path(samples_path) + "` |")
    lines.append("| 标注文件 | `" + _display_path(labels_path) + "` |")
    lines.append("| 样本总数 | " + str(result["sample_total"]) + " |")
    lines.append("| 正例数 | " + str(result["positive_total"]) + " |")
    lines.append("| 负例数 | " + str(result["negative_total"]) + " |")
    lines.append("| 识别器 profile | " + profile + " |")
    lines.append("")
    lines.append("## 2. 三类实体主指标（AC2）")
    lines.append("")
    lines.append("| 实体类型 | 召回率 | 精确率 | 负例误报率 | TP | FP | FN | 标注实体数 | 预测实体数 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for t in REPORT_TYPES:
        m = metrics[t]
        lines.append(
            "| " + t
            + " | " + format(m["recall"] * 100, ".2f") + "%"
            + " | " + format(m["precision"] * 100, ".2f") + "%"
            + " | " + format(m["negative_fpr"] * 100, ".2f") + "%"
            + " | " + str(m["tp"]) + " | " + str(m["fp"]) + " | " + str(m["fn"])
            + " | " + str(m["gold"]) + " | " + str(m["pred"]) + " |"
        )
    lines.append("")
    lines.append("## 3. 护照号（只统计，不设召回门槛）")
    lines.append("")
    lines.append("| 实体类型 | 召回率 | 精确率 | 负例误报率 | TP | FP | FN |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    m = metrics["passport"]
    lines.append(
        "| passport"
        + " | " + format(m["recall"] * 100, ".2f") + "%"
        + " | " + format(m["precision"] * 100, ".2f") + "%"
        + " | " + format(m["negative_fpr"] * 100, ".2f") + "%"
        + " | " + str(m["tp"]) + " | " + str(m["fp"]) + " | " + str(m["fn"]) + " |"
    )
    lines.append("")
    lines.append("## 4. 门槛判定")
    lines.append("")
    lines.append("| 门槛项 | 期望 | 实测 | 结论 |")
    lines.append("| --- | --- | --- | --- |")
    for c in checks:
        lines.append(
            "| " + str(c["name"]) + " | " + str(c["expected"]) + " | " + str(c["actual"])
            + " | " + ("PASS" if c["passed"] else "FAIL") + " |"
        )
    lines.append("")
    lines.append("**总体结论：" + ("PASS（全部门槛达标）" if passed else "FAIL（存在未达标门槛）") + "**")
    lines.append("")
    lines.append("## 5. 统计口径")
    lines.append("")
    lines.append("- 匹配粒度为「实体区间」：预测区间的 type/start/end 与标注区间完全相同才算命中。")
    lines.append("- 召回率 = TP / 该类型标注实体数；精确率 = TP / 该类型预测实体数。")
    lines.append("- 负例误报率 = 负例中至少误报 1 个该类型实体的样本数 / 负例总数。")
    lines.append("- 身份证召回率只统计校验位有效（GB 11643）的正例；校验位错误的 18 位串属于负例。")
    lines.append("- 护照号必须带关键词才判定为实体，无关键词的同形态串计入负例。")
    lines.append("- 本报告不包含任何具体号码或邮箱字面量，仅含聚合统计值。")
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------
def parse_thresholds(args: argparse.Namespace) -> Dict[str, float]:
    th = dict(DEFAULT_THRESHOLDS)
    if args.thresholds and os.path.exists(args.thresholds):
        with open(args.thresholds, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if not key or not value:
                    continue
                if key not in th:
                    raise SystemExit("未知门槛键: " + key + "（可用: " + ", ".join(sorted(th)) + "）")
                th[key] = float(value)
    return th


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="评测脱敏识别器的召回率 / 精确率 / 负例误报率")
    ap.add_argument("--samples", default=os.path.join(".work", "samples", "samples.jsonl"))
    ap.add_argument("--labels", default=os.path.join(".work", "samples", "labels.jsonl"))
    ap.add_argument("--report", default=os.path.join("docs", "checks", "eval-report.md"))
    ap.add_argument("--thresholds", default=os.path.join("config", "thresholds.txt"))
    ap.add_argument("--profile", default="full", choices=("full", "weakened"))
    ap.add_argument("--details-json", default="", help="把逐样本明细写到该 JSON 文件")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    thresholds = parse_thresholds(args)
    rows = load_dataset(args.samples, args.labels)
    detector = Detector(args.profile)
    result = evaluate(rows, detector)
    checks, passed = check_thresholds(result["metrics"], thresholds)  # type: ignore[arg-type]

    if args.report:
        parent = os.path.dirname(os.path.abspath(args.report))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.report, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(
                render_report(
                    result, checks, passed, thresholds, args.samples, args.labels, args.profile
                )
            )

    if args.details_json:
        parent = os.path.dirname(os.path.abspath(args.details_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.details_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "metrics": result["metrics"],
                    "checks": checks,
                    "passed": passed,
                    "details": result["details"],
                },
                fh,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            fh.write("\n")

    if not args.quiet:
        metrics = result["metrics"]
        for t in REPORT_TYPES + ("passport",):
            m = metrics[t]
            print(
                t + ": recall=" + format(m["recall"] * 100, ".2f") + "%"
                + " precision=" + format(m["precision"] * 100, ".2f") + "%"
                + " negative_fpr=" + format(m["negative_fpr"] * 100, ".2f") + "%"
                + " (tp=" + str(m["tp"]) + " fp=" + str(m["fp"]) + " fn=" + str(m["fn"]) + ")"
            )
        print("--- 门槛判定 ---")
        for c in checks:
            print("[" + ("PASS" if c["passed"] else "FAIL") + "] " + str(c["name"]) + " -> " + str(c["actual"]))
        print("RESULT: " + ("PASS" if passed else "FAIL"))
        if args.report:
            print("report: " + _display_path(args.report))

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
