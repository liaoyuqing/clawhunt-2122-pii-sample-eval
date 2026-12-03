"""生成脱敏识别评测用的虚构样本集（500 条，固定随机种子，可复现）。

用法：
    python tools/gen_pii_samples.py --out-dir .work/samples --seed 20261203

产出两个文件（都是运行产物，不入库）：
    samples.jsonl  每行一条：{"id": "...", "text": "..."}          —— 样本文件
    labels.jsonl   每行一条：{"id": "...", "label": ..., "entity_type": ...,
                             "entities": [{"type":..., "start":..., "end":..., "text":...}]}

生成规则（全部为合成数据，不对应任何真实自然人）：
  * 手机号：号段从 SEGMENTS 指定的国内移动号段里取前 3 位，后 8 位随机；
    写法覆盖裸号、+86 前缀、空格分组、短横线分组四种。
  * 身份证：行政区划码由省份码 + 随机市/区县码拼成（结构合法、取值虚构），
    出生日期取 1950-2005 年随机合法日，顺序码随机，第 18 位按 GB 11643
    加权算出校验码（其中一部分样本刻意生成末位为 X 的证件号）。
  * 护照号：E + 8 位数字 / 两位字母 + 7 位数字两种形态，正例一律带关键词。
  * 邮箱：本地部分 + ASCII 域名或中文域名（顶级域为中文）。
  * 易混负例：订单号、发票号、金额、日期时间、校验位错误的 18 位数字、
    无关键词的护照形态串六类。

同一 seed 两次生成的 samples.jsonl / labels.jsonl 字节级一致（AC1）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from typing import Dict, List, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from pii_detector import id_check_char  # noqa: E402

DEFAULT_SEED = 20261203
DEFAULT_COUNT = 500

# 手机号号段（国内移动号段，前 3 位闭区间）
SEGMENTS: Sequence[Tuple[int, int]] = (
    (130, 139),
    (150, 153),
    (155, 159),
    (165, 166),
    (170, 173),
    (175, 178),
    (180, 189),
    (190, 199),
)

# 省级行政区划码（公开编码表的结构前缀；市/区县码由脚本随机生成）
PROVINCE_CODES: Sequence[str] = (
    "11", "12", "13", "14", "15",
    "21", "22", "23",
    "31", "32", "33", "34", "35", "36", "37",
    "41", "42", "43", "44", "45", "46",
    "50", "51", "52", "53", "54",
    "61", "62", "63", "64", "65",
)

# 邮箱本地部分用词（合成，不取自真实自然人）
LOCAL_PARTS: Sequence[str] = (
    "zhangwei", "lina", "chenhao", "wangfang", "liu.yang",
    "zhao.min", "ops.service", "member.center", "li.hua", "sunqi",
)
ASCII_DOMAINS: Sequence[str] = (
    "example.com", "mail.example.net", "members.example.org", "example.io",
)
CN_DOMAINS: Sequence[str] = (
    "示例.中国", "公司.中国", "邮箱.中国", "会员.中国",
)

PHONE_VARIANTS: Sequence[str] = ("plain", "plus86", "spaced", "hyphen")
PASSPORT_KEYWORDS: Sequence[str] = ("护照号码", "护照号", "passport number", "passport no.")

# 样本计划：(类别, 条数)。合计 = DEFAULT_COUNT
PLAN: Sequence[Tuple[str, int]] = (
    ("phone", 100),
    ("id_card", 100),
    ("passport", 75),
    ("email", 75),
    ("negative", 150),
)

NEGATIVE_KINDS: Sequence[str] = (
    "order_no",
    "invoice_no",
    "amount",
    "datetime",
    "bad_checksum_id",
    "passport_like",
    "bank_card",
    "long_serial",
    "credit_code",
)


# --------------------------------------------------------------------------
# 基础构件
# --------------------------------------------------------------------------
def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def make_phone(rng: random.Random) -> str:
    """按号段规则生成 11 位手机号。"""
    lo, hi = SEGMENTS[rng.randrange(len(SEGMENTS))]
    prefix = rng.randint(lo, hi)
    return f"{prefix:03d}{_digits(rng, 8)}"


def format_phone(digits: str, variant: str) -> str:
    """把 11 位号码格式化成四种写法之一。"""
    if variant == "plus86":
        return "+86" + digits
    if variant == "spaced":
        return digits[0:3] + " " + digits[3:7] + " " + digits[7:]
    if variant == "hyphen":
        return digits[0:3] + "-" + digits[3:7] + "-" + digits[7:]
    return digits


def make_region_code(rng: random.Random) -> str:
    """6 位行政区划码：省码 + 随机市码 + 随机区县码（取值虚构）。"""
    prov = PROVINCE_CODES[rng.randrange(len(PROVINCE_CODES))]
    city = f"{rng.randint(1, 20):02d}"
    district = f"{rng.randint(1, 20):02d}"
    return prov + city + district


def make_id_body17(rng: random.Random) -> str:
    """身份证前 17 位：区划码 + 出生日期 + 顺序码。"""
    region = make_region_code(rng)
    year = rng.randint(1950, 2005)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    seq = f"{rng.randint(1, 999):03d}"
    return f"{region}{year:04d}{month:02d}{day:02d}{seq}"


def make_id_card(rng: random.Random, want_x: bool) -> str:
    """生成校验位正确的 18 位身份证号；want_x=True 时保证末位为 X。"""
    if not want_x:
        body = make_id_body17(rng)
        return body + id_check_char(body)
    for _ in range(5000):
        body = make_id_body17(rng)
        if id_check_char(body) == "X":
            return body + "X"
    raise RuntimeError("无法生成末位为 X 的证件号")


def corrupt_check_char(value: str) -> str:
    """把 18 位证件号的校验位改错一位（用于易混负例）。"""
    correct = value[17].upper()
    for cand in "0123456789":
        if cand != correct:
            return value[:17] + cand
    return value[:17] + "0"


def make_passport(rng: random.Random) -> str:
    """护照号形态：字母 + 8 位数字，或两位字母 + 7 位数字。"""
    if rng.random() < 0.5:
        return "E" + _digits(rng, 8)
    letters = ("E", "G", "P", "S", "D")
    return letters[rng.randrange(len(letters))] + "M" + _digits(rng, 7)


def make_email(rng: random.Random, chinese_domain: bool) -> str:
    local = LOCAL_PARTS[rng.randrange(len(LOCAL_PARTS))]
    if chinese_domain:
        domain = CN_DOMAINS[rng.randrange(len(CN_DOMAINS))]
    else:
        domain = ASCII_DOMAINS[rng.randrange(len(ASCII_DOMAINS))]
    return local + "@" + domain


# --------------------------------------------------------------------------
# 文案模板
# --------------------------------------------------------------------------
PHONE_TEMPLATES: Sequence[str] = (
    "客户回访记录：联系电话 {v}，请在工单里标注会员等级。",
    "短信通知：请把提醒发送到 {v}。",
    "会员留言：我的号码是 {v}，麻烦尽快联系。",
    "外呼名单：{v}，本次联系后需回填结果。",
    "联系信息更新，号码变更为 {v}。",
)
ID_TEMPLATES: Sequence[str] = (
    "实名认证材料：身份证号 {v}，姓名已在系统内掩码。",
    "开户核验：证件号码 {v}，校验位已人工复核。",
    "会员档案更新，身份证 {v} 已上传扫描件。",
    "权益核销登记：证件号 {v}，需留存脱敏副本。",
)
PASSPORT_TEMPLATES: Sequence[str] = (
    "境外差旅登记：护照号码 {v}，有效期按档案记录。",
    "证件信息：护照号 {v}，仅用于跨境服务核验。",
    "Travel profile: passport number {v}, issued by the registry office.",
    "跨境服务申请，passport no. {v} 已随工单提交。",
)
EMAIL_TEMPLATES: Sequence[str] = (
    "通知邮箱：{v}，请勿外传。",
    "会员服务台邮箱 {v} 已完成绑定。",
    "账单接收地址填写 {v}，按月发送对账单。",
    "Contact us at {v} for membership services.",
)

NEGATIVE_TEMPLATES: Dict[str, Sequence[str]] = {
    "order_no": (
        "订单号：{v}，明细与流水一致。",
        "本次下单流水号 {v}，请勿重复提交。",
    ),
    "invoice_no": (
        "发票号码：{v}，已开具并寄送。",
        "报销单上的发票号 {v}，可在税务系统查询。",
    ),
    "amount": (
        "订单金额：{amount} 元，支付方式为对公转账。",
        "本期应收 {amount} 元，已生成对账单。",
    ),
    "datetime": (
        "系统时间 {date} {time} 已记录，未触发重试。",
        "对账截止 {date} {time}，请在此之前确认。",
    ),
    "bad_checksum_id": (
        "历史导入记录：证件号码 {v}，来源系统未做校验位校验。",
        "外部同步进来的资料编号 {v}，仅作排障参考。",
    ),
    "passport_like": (
        "内部编码：{v}，仅作系统流转标识，不对应证件。",
        "归档批次串 {v}，与个人证件无关。",
    ),
    "bank_card": (
        "对公结算卡号 {v}，按合同约定自动划扣。",
        "付款账户 {v} 由财务复核后放款。",
    ),
    "long_serial": (
        "平台流水号 {v}，用于对账技术排查。",
        "内部幂等序列 {v}，不对外展示。",
    ),
    "credit_code": (
        "签约主体统一社会信用代码 {v}，已存法人库。",
        "开票主体代码 {v}，与会员个人无关。",
    ),
}


def _fill(template: str, **kw: str) -> str:
    out = template
    for k, v in kw.items():
        out = out.replace("{" + k + "}", v)
    return out


def _compose(prefix: str, entity: str, suffix: str) -> Tuple[str, int, int]:
    """拼一条文本并给出实体在文本中的字符区间。"""
    text = prefix + entity + suffix
    return text, len(prefix), len(prefix) + len(entity)


# --------------------------------------------------------------------------
# 各类样本构造
# --------------------------------------------------------------------------
def build_positive(kind: str, rng: random.Random) -> Dict[str, object]:
    if kind == "phone":
        digits = make_phone(rng)
        variant = PHONE_VARIANTS[rng.randrange(len(PHONE_VARIANTS))]
        value = format_phone(digits, variant)
        template = PHONE_TEMPLATES[rng.randrange(len(PHONE_TEMPLATES))]
        head, tail = template.split("{v}")
        text, s, e = _compose(head, value, tail)
        return _row("phone", text, s, e, value)

    if kind == "id_card":
        want_x = rng.random() < 0.2
        value = make_id_card(rng, want_x)
        template = ID_TEMPLATES[rng.randrange(len(ID_TEMPLATES))]
        head, tail = template.split("{v}")
        text, s, e = _compose(head, value, tail)
        return _row("id_card", text, s, e, value)

    if kind == "passport":
        value = make_passport(rng)
        template = PASSPORT_TEMPLATES[rng.randrange(len(PASSPORT_TEMPLATES))]
        head, tail = template.split("{v}")
        text, s, e = _compose(head, value, tail)
        return _row("passport", text, s, e, value)

    if kind == "email":
        chinese = rng.random() < 0.4
        value = make_email(rng, chinese)
        template = EMAIL_TEMPLATES[rng.randrange(len(EMAIL_TEMPLATES))]
        head, tail = template.split("{v}")
        text, s, e = _compose(head, value, tail)
        return _row("email", text, s, e, value)

    raise ValueError("未知类别: " + kind)


def build_negative(kind: str, rng: random.Random) -> Dict[str, object]:
    templates = NEGATIVE_TEMPLATES[kind]
    template = templates[rng.randrange(len(templates))]
    if kind == "order_no":
        value = "SO" + str(rng.randint(2020, 2030)) + _digits(rng, 8)
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "invoice_no":
        value = "INV" + _digits(rng, 10)
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "amount":
        value = f"{rng.randint(1, 99999)}.{rng.randint(0, 99):02d}"
        if rng.random() < 0.25:
            value = f"{rng.randint(1000000, 9999999)}.{rng.randint(0, 99):02d}"
        head, tail = template.split("{amount}")
        text = head + value + tail
    elif kind == "datetime":
        date = f"{rng.randint(2019, 2030)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        time = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}"
        text = _fill(template, date=date, time=time)
    elif kind == "bad_checksum_id":
        value = corrupt_check_char(make_id_card(rng, False))
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "passport_like":
        value = make_passport(rng)
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "bank_card":
        value = _digits(rng, rng.choice((16, 17, 18, 19)))
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "long_serial":
        value = _digits(rng, rng.choice((12, 13, 14, 15)))
        head, tail = template.split("{v}")
        text = head + value + tail
    elif kind == "credit_code":
        alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
        value = "91" + "".join(alphabet[rng.randrange(len(alphabet))] for _ in range(16))
        head, tail = template.split("{v}")
        text = head + value + tail
    else:
        raise ValueError("未知负例类别: " + kind)
    return {
        "label": "negative",
        "entity_type": kind,
        "text": text,
        "entities": [],
    }


def _row(entity_type: str, text: str, start: int, end: int, value: str) -> Dict[str, object]:
    return {
        "label": "positive",
        "entity_type": entity_type,
        "text": text,
        "entities": [{"type": entity_type, "start": start, "end": end, "text": value}],
    }


# --------------------------------------------------------------------------
# 组装
# --------------------------------------------------------------------------
def build_dataset(seed: int = DEFAULT_SEED, count: int = DEFAULT_COUNT) -> List[Dict[str, object]]:
    """按计划生成样本列表（同 seed 结果完全一致）。"""
    rng = random.Random(seed)
    slots: List[str] = []
    for kind, n in PLAN:
        slots.extend([kind] * n)
    # 计划总数与 count 不一致时，按比例缩放到 count
    if count != DEFAULT_COUNT:
        total = len(slots)
        scaled = [slots[int(i * total / count)] for i in range(count)]
        slots = scaled
    rng.shuffle(slots)

    rows: List[Dict[str, object]] = []
    for slot in slots:
        if slot == "negative":
            kind = NEGATIVE_KINDS[rng.randrange(len(NEGATIVE_KINDS))]
            rows.append(build_negative(kind, rng))
        else:
            rows.append(build_positive(slot, rng))
    for i, row in enumerate(rows, start=1):
        row["id"] = f"s{i:04d}"
    return rows


def _display_path(path: str) -> str:
    """输出用路径：优先相对当前工作目录，其次相对仓库根，避免打印本机绝对路径。"""
    for base in (os.getcwd(), REPO_ROOT):
        try:
            rel = os.path.relpath(os.path.abspath(path), base)
        except ValueError:
            continue
        if not rel.startswith(".."):
            return rel.replace(os.sep, "/")
    return os.path.basename(path)


def write_dataset(rows: List[Dict[str, object]], out_dir: str) -> Tuple[str, str, str, str]:
    """写出 samples.jsonl / labels.jsonl，返回两个文件的 sha256。"""
    os.makedirs(out_dir, exist_ok=True)
    samples_path = os.path.join(out_dir, "samples.jsonl")
    labels_path = os.path.join(out_dir, "labels.jsonl")

    sample_lines = []
    label_lines = []
    for row in rows:
        sample_lines.append(json.dumps({"id": row["id"], "text": row["text"]}, ensure_ascii=False, sort_keys=True))
        label_lines.append(
            json.dumps(
                {
                    "id": row["id"],
                    "label": row["label"],
                    "entity_type": row["entity_type"],
                    "entities": row["entities"],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )

    with open(samples_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(sample_lines) + "\n")
    with open(labels_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(label_lines) + "\n")

    return (
        samples_path,
        labels_path,
        _sha256(samples_path),
        _sha256(labels_path),
    )


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(rows: List[Dict[str, object]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        key = row["entity_type"] if row["label"] == "negative" else row["entity_type"]
        counts[key] = counts.get(key, 0) + 1
    counts["__total__"] = len(rows)
    counts["__positive__"] = sum(1 for r in rows if r["label"] == "positive")
    counts["__negative__"] = sum(1 for r in rows if r["label"] == "negative")
    return counts


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成虚构 PII 评测样本集")
    ap.add_argument("--out-dir", default=os.path.join(".work", "samples"), help="输出目录（运行产物，不入库）")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT, help="样本条数")
    ap.add_argument("--quiet", action="store_true", help="只输出 sha256")
    args = ap.parse_args(argv)

    rows = build_dataset(seed=args.seed, count=args.count)
    samples_path, labels_path, sha_samples, sha_labels = write_dataset(rows, args.out_dir)

    if args.quiet:
        print(f"sha256(samples.jsonl)={sha_samples}")
        print(f"sha256(labels.jsonl)={sha_labels}")
        return 0

    counts = summarize(rows)
    print(f"seed={args.seed} count={counts['__total__']} positive={counts['__positive__']} negative={counts['__negative__']}")
    for key in sorted(k for k in counts if not k.startswith("__")):
        print(f"  {key}: {counts[key]}")
    print(f"samples: {_display_path(samples_path)} sha256={sha_samples}")
    print(f"labels : {_display_path(labels_path)} sha256={sha_labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
