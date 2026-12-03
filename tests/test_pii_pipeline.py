"""端到端回归测试：样本生成可复现（AC1）、评测口径正确、门槛会变红（AC3）。

跑法：
    python -m pytest -q

说明：本文件不写死任何号码 / 邮箱 / 证件号字面量，所有测试夹具都在运行时
由 tools/gen_pii_samples.py 的生成函数构造，保证仓库里只有合成规则、没有
具体个人数据痕迹。
"""

from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOOLS = os.path.join(ROOT, "tools")
sys.path.insert(0, TOOLS)

import gen_pii_samples as gen  # noqa: E402
import eval_pii as ev  # noqa: E402
from pii_detector import Detector, id_check_char, is_valid_id_card  # noqa: E402


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _gen(tmp_path, seed: int, name: str) -> str:
    out_dir = os.path.join(str(tmp_path), name)
    rows = gen.build_dataset(seed=seed, count=gen.DEFAULT_COUNT)
    samples_path, labels_path, _, _ = gen.write_dataset(rows, out_dir)
    assert os.path.exists(samples_path) and os.path.exists(labels_path)
    return out_dir


def _fixture_phone(seed: int = 7) -> str:
    """运行时造一个合成手机号（号段规则与生成脚本一致）。"""
    return gen.make_phone(random.Random(seed))


def _fixture_id(seed: int = 13, want_x: bool = False) -> str:
    """运行时造一个校验位正确的合成身份证号。"""
    return gen.make_id_card(random.Random(seed), want_x)


def _fixture_email(seed: int = 21, chinese: bool = False) -> str:
    """运行时造一个合成邮箱。"""
    return gen.make_email(random.Random(seed), chinese)


def _fixture_passport(seed: int = 33) -> str:
    """运行时造一个合成护照号形态串。"""
    return gen.make_passport(random.Random(seed))


# --------------------------------------------------------------------------
# AC1 同一随机种子两次生成的样本文件 SHA-256 一致
# --------------------------------------------------------------------------
def test_ac1_same_seed_same_sha256(tmp_path):
    a = _gen(tmp_path, gen.DEFAULT_SEED, "run-a")
    b = _gen(tmp_path, gen.DEFAULT_SEED, "run-b")
    assert _sha256(os.path.join(a, "samples.jsonl")) == _sha256(os.path.join(b, "samples.jsonl"))
    assert _sha256(os.path.join(a, "labels.jsonl")) == _sha256(os.path.join(b, "labels.jsonl"))


def test_ac1_different_seed_differs(tmp_path):
    a = _gen(tmp_path, gen.DEFAULT_SEED, "run-a")
    b = _gen(tmp_path, gen.DEFAULT_SEED + 1, "run-b")
    assert _sha256(os.path.join(a, "samples.jsonl")) != _sha256(os.path.join(b, "samples.jsonl"))


def test_ac1_script_level_repeat_is_stable(tmp_path):
    """用脚本入口跑两遍，比较 sha256（等价于命令行复跑）。"""
    out_a = os.path.join(str(tmp_path), "cli-a")
    out_b = os.path.join(str(tmp_path), "cli-b")
    for out in (out_a, out_b):
        proc = subprocess.run(
            [sys.executable, os.path.join(TOOLS, "gen_pii_samples.py"), "--out-dir", out, "--quiet"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
    assert _sha256(os.path.join(out_a, "samples.jsonl")) == _sha256(os.path.join(out_b, "samples.jsonl"))


# --------------------------------------------------------------------------
# 样本集结构
# --------------------------------------------------------------------------
def test_dataset_shape():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    assert len(rows) == 500
    assert sum(1 for r in rows if r["label"] == "positive") == 350
    assert sum(1 for r in rows if r["label"] == "negative") == 150


def test_every_positive_has_exactly_one_annotated_entity():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    for row in rows:
        if row["label"] != "positive":
            assert row["entities"] == []
            continue
        assert len(row["entities"]) == 1
        ent = row["entities"][0]
        assert row["text"][ent["start"]:ent["end"]] == ent["text"]
        assert ent["type"] == row["entity_type"]


def test_negative_rows_have_no_entities():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    for row in rows:
        if row["label"] == "negative":
            assert row["entities"] == []


def test_id_card_check_digits_are_valid():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    ids = [r for r in rows if r["entity_type"] == "id_card" and r["label"] == "positive"]
    assert len(ids) == 100
    for row in ids:
        value = row["entities"][0]["text"]
        assert len(value) == 18
        assert is_valid_id_card(value)


def test_id_card_samples_include_x_suffix():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    ids = [
        r["entities"][0]["text"]
        for r in rows
        if r["entity_type"] == "id_card" and r["label"] == "positive"
    ]
    assert any(v.endswith("X") for v in ids)


def test_phone_variants_cover_four_writings():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    phones = [
        r["entities"][0]["text"]
        for r in rows
        if r["entity_type"] == "phone" and r["label"] == "positive"
    ]
    assert any(v.startswith("+86") for v in phones)
    assert any(" " in v for v in phones)
    assert any("-" in v for v in phones)
    assert any(v.isdigit() and len(v) == 11 for v in phones)


def test_email_samples_include_chinese_domain():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    mails = [
        r["entities"][0]["text"]
        for r in rows
        if r["entity_type"] == "email" and r["label"] == "positive"
    ]
    assert any(any(ord(ch) > 127 for ch in v.split("@", 1)[1]) for v in mails)


def test_bad_checksum_negatives_are_indeed_invalid():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    bad = [r for r in rows if r["entity_type"] == "bad_checksum_id"]
    assert bad
    for row in bad:
        candidate = ""
        for ch in row["text"]:
            if ch.isdigit():
                candidate += ch
                if len(candidate) == 18:
                    break
            else:
                candidate = ""
        assert len(candidate) == 18
        assert not is_valid_id_card(candidate)


def test_passport_positives_carry_keyword():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    for row in rows:
        if row["entity_type"] == "passport" and row["label"] == "positive":
            text = row["text"]
            assert ("护照" in text) or ("passport" in text.lower())


def test_negative_kinds_cover_the_required_confusable_families():
    rows = gen.build_dataset(seed=gen.DEFAULT_SEED, count=gen.DEFAULT_COUNT)
    kinds = {r["entity_type"] for r in rows if r["label"] == "negative"}
    for required in (
        "order_no",
        "invoice_no",
        "amount",
        "datetime",
        "bad_checksum_id",
        "passport_like",
    ):
        assert required in kinds, required


# --------------------------------------------------------------------------
# 校验位算法
# --------------------------------------------------------------------------
def test_id_check_char_round_trip_over_many_bodies():
    """随机取 200 个 17 位主体，校验位必须能自洽；改一位必须失效。"""
    rng = random.Random(101)
    checked = 0
    for _ in range(200):
        body = gen.make_id_body17(rng)
        chk = id_check_char(body)
        assert chk in "0123456789X"
        assert is_valid_id_card(body + chk)
        for wrong in "0123456789":
            if wrong != chk:
                assert not is_valid_id_card(body + wrong)
                break
        checked += 1
    assert checked == 200


def test_is_valid_id_card_rejects_bad_checksum():
    body17 = gen.make_id_body17(random.Random(5))
    good = body17 + id_check_char(body17)
    assert is_valid_id_card(good)
    for wrong in "0123456789":
        if wrong != good[17]:
            assert not is_valid_id_card(body17 + wrong)


def test_is_valid_id_card_rejects_bad_month_day():
    body = "11010519491331002"
    assert not is_valid_id_card(body + id_check_char(body))
    body2 = "11010519491232002"
    assert not is_valid_id_card(body2 + id_check_char(body2))


# --------------------------------------------------------------------------
# 识别器
# --------------------------------------------------------------------------
def test_detector_finds_all_four_types():
    det = Detector()
    phone = _fixture_phone()
    ident = _fixture_id()
    mail = _fixture_email()
    passport = _fixture_passport()
    text = "手机 " + phone + "，证件 " + ident + "，邮箱 " + mail + "，护照号 " + passport
    spans = det.detect(text)
    kinds = {s.type for s in spans}
    assert kinds == {"phone", "id_card", "email", "passport"}


def test_detector_phone_variants():
    det = Detector()
    digits = _fixture_phone()
    for variant in ("plain", "plus86", "spaced", "hyphen"):
        value = gen.format_phone(digits, variant)
        spans = det.detect("联系 " + value + " 谢谢")
        assert [s.type for s in spans] == ["phone"], variant


def test_detector_rejects_amount_as_phone():
    det = Detector()
    assert det.detect("订单金额：1380013.80 元") == []


def test_detector_rejects_invalid_checksum_id():
    det = Detector()
    body17 = gen.make_id_body17(random.Random(9))
    good = body17 + id_check_char(body17)
    bad = body17 + ("0" if good[17] != "0" else "1")
    assert det.detect("证件号码 " + good) != []
    assert det.detect("证件号码 " + bad) == []


def test_detector_passport_requires_keyword():
    det = Detector()
    passport = _fixture_passport()
    assert det.detect("passport no. " + passport) != []
    assert det.detect("内部编码 " + passport + "，不对应证件") == []


def test_detector_email_supports_chinese_domain():
    det = Detector()
    mail = _fixture_email(seed=21, chinese=True)
    spans = det.detect("邮箱 " + mail + " 请查收")
    assert len(spans) == 1 and spans[0].type == "email"


# --------------------------------------------------------------------------
# 评测口径
# --------------------------------------------------------------------------
def _run_eval(tmp_path, profile="full", thresholds=None):
    out_dir = _gen(tmp_path, gen.DEFAULT_SEED, "eval-" + profile)
    th_path = os.path.join(str(tmp_path), "thresholds.txt")
    with open(th_path, "w", encoding="utf-8") as fh:
        for k, v in (thresholds or ev.DEFAULT_THRESHOLDS).items():
            fh.write(k + "=" + str(v) + "\n")
    report = os.path.join(str(tmp_path), "report-" + profile + ".md")
    rc = ev.main(
        [
            "--samples", os.path.join(out_dir, "samples.jsonl"),
            "--labels", os.path.join(out_dir, "labels.jsonl"),
            "--report", report,
            "--thresholds", th_path,
            "--profile", profile,
            "--quiet",
        ]
    )
    return rc, report


def test_eval_passes_on_full_profile(tmp_path):
    rc, report = _run_eval(tmp_path, "full")
    assert rc == 0
    body = open(report, encoding="utf-8").read()
    assert "PASS" in body
    for t in ("phone", "id_card", "email"):
        assert t in body


def test_eval_fails_when_rules_weakened(tmp_path):
    """反向对照：规则调弱后门槛必须变红（AC3 的核心）。"""
    rc, report = _run_eval(tmp_path, "weakened")
    assert rc == 1
    body = open(report, encoding="utf-8").read()
    assert "FAIL" in body


def test_eval_fails_when_threshold_raised(tmp_path):
    """反向对照：门槛调高到超过实测值时必须失败。"""
    rc, _ = _run_eval(
        tmp_path,
        "full",
        {
            "phone.recall_min": 1.01,
            "email.recall_min": 0.99,
            "id_card.recall_min": 1.0,
            "negative_fpr_max": 0.01,
        },
    )
    assert rc == 1


def test_eval_fails_when_fpr_gate_is_violated(tmp_path):
    """反向对照：规则调弱导致负例误报率超标时必须失败。"""
    rc, _ = _run_eval(
        tmp_path,
        "weakened",
        {
            "phone.recall_min": 0.0,
            "email.recall_min": 0.0,
            "id_card.recall_min": 0.0,
            "negative_fpr_max": 0.01,
        },
    )
    assert rc == 1


def test_metrics_are_exact_on_a_handmade_case(tmp_path):
    phone = _fixture_phone()
    rows = [
        {
            "id": "x1",
            "text": "联系 " + phone,
            "label": "positive",
            "entity_type": "phone",
            "entities": [
                {"type": "phone", "start": 3, "end": 3 + len(phone), "text": phone}
            ],
        },
        {
            "id": "x2",
            "text": "订单金额：128.50 元",
            "label": "negative",
            "entity_type": "amount",
            "entities": [],
        },
    ]
    result = ev.evaluate(rows, Detector())
    m = result["metrics"]["phone"]
    assert m["tp"] == 1 and m["fn"] == 0 and m["fp"] == 0
    assert m["recall"] == 1.0 and m["precision"] == 1.0
    assert m["negative_fpr"] == 0.0
