"""规则基线脱敏识别器 —— 模型网关 / AI 复核队列的接口桩。

对外只有一个能力：给一段文本，标出其中的 PII 实体区间。

    spans = detect(text)   # -> list[Span]

Span 字段：type / start / end / text；type 取值见 ENTITY_TYPES。

对接点：真实环境里本模块会被模型网关的 AI 复核队列替换，接口保持
「输入一段文本 -> 输出若干带类型的区间」即可。tools/eval_pii.py 与本模块
解耦，替换实现后评测脚本、门槛口径、CI 都不需要改。

本模块只做「识别」，不做掩码输出；掩码由下游 AI 复核队列处理。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

ENTITY_TYPES: Tuple[str, ...] = ("phone", "id_card", "passport", "email")

# 身份证：GB 11643 的 17 位加权因子与校验码表（顺序表，索引即 sum % 11）
ID_WEIGHTS: Tuple[int, ...] = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
ID_CHECK_CHARS: str = "10X98765432"

# 实体左右不能再接字母或数字，防止从更长的数字串里切出片段
_NB = r"(?<![0-9A-Za-z])"
_NA = r"(?![0-9A-Za-z])"
# 数字后面不能再接「小数点 + 数字」，否则金额会被当成手机号
_NA_NUM = r"(?![0-9A-Za-z])(?!.[0-9])"


@dataclass(frozen=True)
class Span:
    """一段文本里的一个 PII 实体区间。"""

    type: str
    start: int
    end: int
    text: str

    def as_dict(self) -> Dict[str, object]:
        return {"type": self.type, "start": self.start, "end": self.end, "text": self.text}


def id_check_char(body17: str) -> str:
    """按 GB 11643 由 17 位主体算出第 18 位校验码。"""
    if len(body17) != 17 or not body17.isdigit():
        raise ValueError("身份证主体必须是 17 位数字")
    total = sum(int(c) * w for c, w in zip(body17, ID_WEIGHTS))
    return ID_CHECK_CHARS[total % 11]


def is_valid_id_card(value: str) -> bool:
    """校验 18 位身份证：长度、主体数字、出生日期段合法、校验位正确。"""
    if len(value) != 18 or not value[:17].isdigit():
        return False
    last = value[17].upper()
    if last not in "0123456789X":
        return False
    if value[0] == "0":
        return False
    month = int(value[10:12])
    day = int(value[12:14])
    if not 1 <= month <= 12 or not 1 <= day <= 31:
        return False
    return id_check_char(value[:17]) == last


# 手机号：+86 前缀 / 空格分组 / 短横线分组 / 纯 11 位，四种写法同一条规则
_PHONE_RE = re.compile(
    _NB + r"(?:(?:\+?86)[ \t]?)?" + r"(?:1[3-9][0-9](?:[ \t-]?[0-9]{4}){2})" + _NA_NUM
)
# 故意调弱的对照规则：只认纯 11 位数字（用于证明评测门禁会变红）
_PHONE_WEAK_RE = re.compile(_NB + r"1[3-9][0-9]{9}" + _NA_NUM)

# 身份证：6 位区划码 + 4 位出生年 + 2 位月 + 2 位日 + 3 位顺序码 + 1 位校验码
_ID_RE = re.compile(
    _NB
    + r"[1-9][0-9]{5}(?:19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx]"
    + _NA
)

# 护照号：必须带关键词才认（无关键词的同形态串是易混负例）
_PASSPORT_RE = re.compile(
    r"(?:护照号码|护照号|passport[ \t]*(?:no[.]?|number)?)[ \t]*[:：]?[ \t]*"
    + _NB
    + r"([A-Z][0-9]{8}|[A-Z]{2}[0-9]{7})"
    + _NA,
    re.IGNORECASE,
)

# 邮箱：本地部分 + 域名 + 顶级域；顶级域允许中文（IDN）
_MAIL_LABEL = r"[A-Za-z0-9\u4e00-\u9fff](?:[A-Za-z0-9\u00b7\u2010\u4e00-\u9fff-]*[A-Za-z0-9\u4e00-\u9fff])?"
_MAIL_TLD = r"(?:[A-Za-z]{2,}|xn--[A-Za-z0-9-]+|[\u4e00-\u9fff]{2,})"
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    + r"[A-Za-z0-9._%+-]+@"
    + _MAIL_LABEL
    + r"(?:\."
    + _MAIL_LABEL
    + r")*\."
    + _MAIL_TLD
)
# 故意调弱的对照规则：只认纯 ASCII 域名（中文域名会漏掉）
_MAIL_WEAK_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
_MAIL_WEAK_TLD = r"[A-Za-z]{2,}"
_EMAIL_WEAK_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    + r"[A-Za-z0-9._%+-]+@"
    + _MAIL_WEAK_LABEL
    + r"(?:\."
    + _MAIL_WEAK_LABEL
    + r")*\."
    + _MAIL_WEAK_TLD
)


class Detector:
    """规则基线识别器。

    profile="full"     生产口径的规则集；
    profile="weakened" 故意调弱的规则集，只用于反向对照（证明门禁会变红）。
    """

    def __init__(self, profile: str = "full") -> None:
        if profile not in ("full", "weakened"):
            raise ValueError("profile 只能是 full 或 weakened")
        self.profile = profile
        self._weakened = profile == "weakened"

    def detect(self, text: str) -> List[Span]:
        """返回文本中识别到的 PII 实体区间（按起点排序）。"""
        found: List[Span] = []
        found.extend(self._detect_phone(text))
        found.extend(self._detect_id_card(text))
        found.extend(self._detect_passport(text))
        found.extend(self._detect_email(text))
        found.sort(key=lambda s: (s.start, s.end))
        return found

    # -- 手机号 --
    def _detect_phone(self, text: str) -> List[Span]:
        pattern = _PHONE_WEAK_RE if self._weakened else _PHONE_RE
        return [
            Span("phone", m.start(), m.end(), m.group(0))
            for m in pattern.finditer(text)
        ]

    # -- 身份证 --
    def _detect_id_card(self, text: str) -> List[Span]:
        out: List[Span] = []
        for m in _ID_RE.finditer(text):
            value = m.group(0)
            if self._weakened:
                # 调弱口径不校验校验位：校验位错误的 18 位串会被误判成身份证
                out.append(Span("id_card", m.start(), m.end(), value))
                continue
            if is_valid_id_card(value):
                out.append(Span("id_card", m.start(), m.end(), value))
        return out

    # -- 护照号 --
    def _detect_passport(self, text: str) -> List[Span]:
        return [
            Span("passport", m.start(1), m.end(1), m.group(1))
            for m in _PASSPORT_RE.finditer(text)
        ]

    # -- 邮箱 --
    def _detect_email(self, text: str) -> List[Span]:
        pattern = _EMAIL_WEAK_RE if self._weakened else _EMAIL_RE
        return [
            Span("email", m.start(), m.end(), m.group(0))
            for m in pattern.finditer(text)
        ]


def detect(text: str, profile: str = "full") -> List[Span]:
    """便捷入口：一次识别。"""
    return Detector(profile).detect(text)