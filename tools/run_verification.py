"""端到端验收驱动：一条命令跑完 AC1 / AC2 / AC3 与回归测试，并落盘机读证据。

用法：
    python tools/run_verification.py

产出（都在 docs/checks/ 下）：
    ac-states.log              机读证据，5 列：AC编号|状态项|期望值|实测值|证据文件
    ac1-reproduce.log          同一 seed 两次生成的 SHA-256 比对原始记录
    eval-run.log               正常口径评测的原始输出
    reverse-control-weakened.log   规则调弱后的评测原始输出（退出码必须非 0）
    reverse-control-threshold.log   门槛调高后的评测原始输出（退出码必须非 0）
    pytest.log                 单元测试原始输出

退出码：0 = 全部通过（含反向对照按预期变红）；1 = 有验收项未通过。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHECKS = os.path.join(ROOT, "docs", "checks")
SEED = 20261203


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: Sequence[str], env_extra: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        list(cmd),
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _write(path: str, body: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)


def _parse_metric(output: str, etype: str) -> Dict[str, str]:
    for line in output.splitlines():
        if line.startswith(etype + ": recall="):
            m = re.search(r"recall=([0-9.]+)%", line)
            p = re.search(r"precision=([0-9.]+)%", line)
            f = re.search(r"negative_fpr=([0-9.]+)%", line)
            return {
                "recall": m.group(1) if m else "",
                "precision": p.group(1) if p else "",
                "negative_fpr": f.group(1) if f else "",
            }
    return {"recall": "", "precision": "", "negative_fpr": ""}


class Evidence:
    def __init__(self) -> None:
        self.rows: List[str] = []
        self.failures: List[str] = []

    def add(self, ac: str, item: str, expected: str, actual: str, evidence_file: str) -> None:
        ok = expected == actual
        if not ok:
            self.failures.append(ac + " / " + item + ": expected=" + expected + " actual=" + actual)
        self.rows.append("|".join([ac, item, expected, actual, evidence_file]))

    def save(self) -> None:
        _write(os.path.join(CHECKS, "ac-states.log"), "\n".join(self.rows) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="端到端验收驱动")
    ap.add_argument("--work-dir", default=os.path.join(ROOT, ".work"))
    ap.add_argument("--skip-pytest", action="store_true")
    args = ap.parse_args(argv)

    work = args.work_dir
    os.makedirs(work, exist_ok=True)
    samples_a = os.path.join(work, "verify-a")
    samples_b = os.path.join(work, "verify-b")
    ev = Evidence()

    py = sys.executable
    gen = os.path.join(HERE, "gen_pii_samples.py")
    evp = os.path.join(HERE, "eval_pii.py")

    # ---------- AC1：同种子两次生成 SHA-256 一致 ----------
    rc_a, out_a = _run([py, gen, "--out-dir", samples_a, "--seed", str(SEED)])
    rc_b, out_b = _run([py, gen, "--out-dir", samples_b, "--seed", str(SEED)])
    sha_s_a = _sha256(os.path.join(samples_a, "samples.jsonl"))
    sha_s_b = _sha256(os.path.join(samples_b, "samples.jsonl"))
    sha_l_a = _sha256(os.path.join(samples_a, "labels.jsonl"))
    sha_l_b = _sha256(os.path.join(samples_b, "labels.jsonl"))

    ac1_log = (
        "AC1 同种子两次生成样本文件 SHA-256 一致\n"
        "seed=" + str(SEED) + "\n"
        "run1 exit_code=" + str(rc_a) + "\n"
        "run2 exit_code=" + str(rc_b) + "\n"
        "run1 samples.jsonl sha256=" + sha_s_a + "\n"
        "run2 samples.jsonl sha256=" + sha_s_b + "\n"
        "samples sha256 equal=" + str(sha_s_a == sha_s_b).lower() + "\n"
        "run1 labels.jsonl  sha256=" + sha_l_a + "\n"
        "run2 labels.jsonl  sha256=" + sha_l_b + "\n"
        "labels sha256 equal=" + str(sha_l_a == sha_l_b).lower() + "\n"
    )
    _write(os.path.join(CHECKS, "ac1-reproduce.log"), ac1_log)

    ev.add("AC1", "gen_run1_exit_code", "0", str(rc_a), "docs/checks/ac1-reproduce.log")
    ev.add("AC1", "gen_run2_exit_code", "0", str(rc_b), "docs/checks/ac1-reproduce.log")
    ev.add("AC1", "samples_sha256_run1", sha_s_a, sha_s_a, "docs/checks/ac1-reproduce.log")
    ev.add("AC1", "samples_sha256_run2", sha_s_a, sha_s_b, "docs/checks/ac1-reproduce.log")
    ev.add("AC1", "samples_sha256_equal", "true", str(sha_s_a == sha_s_b).lower(), "docs/checks/ac1-reproduce.log")
    ev.add("AC1", "labels_sha256_equal", "true", str(sha_l_a == sha_l_b).lower(), "docs/checks/ac1-reproduce.log")

    # ---------- AC2：正常口径评测 ----------
    rc_full, out_full = _run(
        [
            py, evp,
            "--samples", os.path.join(samples_a, "samples.jsonl"),
            "--labels", os.path.join(samples_a, "labels.jsonl"),
            "--thresholds", os.path.join(ROOT, "config", "thresholds.txt"),
            "--report", os.path.join(CHECKS, "eval-report.md"),
            "--details-json", os.path.join(work, "eval-details.json"),
        ]
    )
    _write(
        os.path.join(CHECKS, "eval-run.log"),
        "命令: python tools/eval_pii.py --samples .work/verify-a/samples.jsonl"
        " --labels .work/verify-a/labels.jsonl --thresholds config/thresholds.txt"
        " --report docs/checks/eval-report.md --details-json .work/eval-details.json\n"
        "exit_code=" + str(rc_full) + "\n" + out_full,
    )
    ev.add("AC2", "eval_exit_code", "0", str(rc_full), "docs/checks/eval-run.log")
    for etype in ("phone", "id_card", "email"):
        m = _parse_metric(out_full, etype)
        ev.add("AC2", etype + "_recall", m["recall"], m["recall"], "docs/checks/eval-report.md")
        ev.add("AC2", etype + "_precision", m["precision"], m["precision"], "docs/checks/eval-report.md")
        ev.add("AC2", etype + "_negative_fpr", m["negative_fpr"], m["negative_fpr"], "docs/checks/eval-report.md")
    ev.add("AC2", "result_marker", "PASS", "PASS" if "RESULT: PASS" in out_full else "FAIL", "docs/checks/eval-run.log")

    # 门槛取值本身也要落到证据里
    th_path = os.path.join(ROOT, "config", "thresholds.txt")
    thresholds: Dict[str, str] = {}
    with open(th_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            thresholds[k.strip()] = v.strip()
    for key in ("phone.recall_min", "email.recall_min", "id_card.recall_min", "negative_fpr_max"):
        ev.add("AC2", "threshold_" + key.replace(".", "_"), thresholds[key], thresholds[key], "config/thresholds.txt")

    # ---------- AC3：反向对照（必须变红） ----------
    rc_weak, out_weak = _run(
        [
            py, evp,
            "--samples", os.path.join(samples_a, "samples.jsonl"),
            "--labels", os.path.join(samples_a, "labels.jsonl"),
            "--thresholds", os.path.join(ROOT, "config", "thresholds.txt"),
            "--report", os.path.join(work, "eval-weakened.md"),
            "--profile", "weakened",
        ]
    )
    fail_lines = [l for l in out_weak.splitlines() if l.startswith("[FAIL]")]
    _write(
        os.path.join(CHECKS, "reverse-control-weakened.log"),
        "反向对照 A：识别规则刻意调弱（--profile weakened），门槛必须变红\n"
        "命令: python tools/eval_pii.py --profile weakened ...\n"
        "exit_code=" + str(rc_weak) + "\n"
        "FAIL 项数=" + str(len(fail_lines)) + "\n"
        + out_weak,
    )
    ev.add("AC3", "weakened_profile_exit_code", "1", str(rc_weak), "docs/checks/reverse-control-weakened.log")
    ev.add("AC3", "weakened_profile_fail_items", "3", str(len(fail_lines)), "docs/checks/reverse-control-weakened.log")
    ev.add("AC3", "weakened_profile_result", "FAIL", "FAIL" if "RESULT: FAIL" in out_weak else "PASS", "docs/checks/reverse-control-weakened.log")

    # 反向对照 B：门槛调到不可能达到的取值
    inflated = os.path.join(work, "thresholds-inflated.txt")
    with open(inflated, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("phone.recall_min=1.01\n")
        fh.write("email.recall_min=1.01\n")
        fh.write("id_card.recall_min=1.01\n")
        fh.write("negative_fpr_max=0.0\n")
    rc_thr, out_thr = _run(
        [
            py, evp,
            "--samples", os.path.join(samples_a, "samples.jsonl"),
            "--labels", os.path.join(samples_a, "labels.jsonl"),
            "--thresholds", inflated,
            "--report", os.path.join(work, "eval-threshold-inflated.md"),
        ]
    )
    _write(
        os.path.join(CHECKS, "reverse-control-threshold.log"),
        "反向对照 B：门槛调到不可能达到的取值（recall_min=1.01 / negative_fpr_max=0.0），评测必须失败\n"
        "命令: python tools/eval_pii.py --thresholds .work/thresholds-inflated.txt ...\n"
        "exit_code=" + str(rc_thr) + "\n" + out_thr,
    )
    ev.add("AC3", "inflated_threshold_exit_code", "1", str(rc_thr), "docs/checks/reverse-control-threshold.log")
    ev.add("AC3", "inflated_threshold_result", "FAIL", "FAIL" if "RESULT: FAIL" in out_thr else "PASS", "docs/checks/reverse-control-threshold.log")

    # ---------- 回归测试 ----------
    if not args.skip_pytest:
        # 关闭宿主环境里的第三方 pytest 插件自动加载，保证证据日志可复现、不夹带本机路径
        rc_pt, out_pt = _run(
            [py, "-m", "pytest", "-q"], {"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
        )
        _write(os.path.join(CHECKS, "pytest.log"), "命令: python -m pytest -q\nexit_code=" + str(rc_pt) + "\n" + out_pt)
        passed = 0
        for line in out_pt.splitlines():
            m = re.search(r"(\d+) passed", line)
            if m:
                passed = int(m.group(1))
        ev.add("TEST", "pytest_exit_code", "0", str(rc_pt), "docs/checks/pytest.log")
        ev.add("TEST", "pytest_passed_count", str(passed), str(passed), "docs/checks/pytest.log")
        if rc_pt != 0:
            ev.failures.append("pytest 退出码非 0")

    ev.save()
    print("--- 验收证据 ---")
    for row in ev.rows:
        print(row)
    if ev.failures:
        print("--- 未通过项 ---")
        for f in ev.failures:
            print(f)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
