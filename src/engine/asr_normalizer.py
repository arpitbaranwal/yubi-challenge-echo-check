"""Linear-time O(n) ASR phonetic, Hinglish-SMS, and spoken-digit canonicalizer."""

from __future__ import annotations

import re
from typing import Any

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_GAP_ONLY_RE = re.compile(r"[\s,-]+")
_WHITESPACE_RE = re.compile(r"\s+")


def build_trie_body(phrases: list[str] | tuple[str, ...]) -> str:
    """Build a compact prefix-trie regex body string for literal phrases."""
    cleaned = sorted({p.strip().lower() for p in phrases if p.strip()}, key=len, reverse=True)
    if not cleaned:
        return r"(?!)"

    trie: dict[str, Any] = {}
    for phrase in cleaned:
        node = trie
        for ch in phrase:
            node = node.setdefault(ch, {})
        node[""] = True

    def _render(node: dict[str, Any]) -> str:
        is_end = "" in node
        chars = sorted(k for k in node if k != "")
        if not chars:
            return ""
        branches: list[str] = []
        for ch in chars:
            sub = _render(node[ch])
            branches.append(re.escape(ch) + sub)
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        if is_end:
            return f"(?:{body})?"
        return body

    return _render(trie)


def build_trie_regex(phrases: list[str] | tuple[str, ...]) -> re.Pattern[str]:
    """Compile literal phrases into a prefix-trie boundary regex for fast O(n) scanning."""
    body = build_trie_body(phrases)
    if body == r"(?!)":
        return re.compile(r"(?!)")
    return re.compile(r"\b(?:" + body + r")\b", re.IGNORECASE)


_ACRONYM_EXACT: dict[str, str] = {
    "oh tee pee": "otp",
    "o t p": "otp",
    "p a n": "pan",
    "c v v": "cvv",
    "p i n": "pin",
    "i c u": "icu",
    "e m i": "emi",
}

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "o": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_TOKEN_CANON_MAP: dict[str, str] = {
    "rekording": "recording",
    "recordin": "recording",
    "recordng": "recording",
    "assistent": "assistant",
    "asistant": "assistant",
    "assistnt": "assistant",
    "transfar": "transfer",
    "transfr": "transfer",
    "trnsfer": "transfer",
    "emergancy": "emergency",
    "emrgency": "emergency",
    "registred": "registered",
    "regestered": "registered",
    "garenteed": "guaranteed",
    "garanteed": "guaranteed",
    "guaranted": "guaranteed",
    "aadhar": "aadhaar",
    "vrna": "warna",
    "wrna": "warna",
    "kr": "kar",
    "krna": "karna",
    "krni": "karni",
    "kro": "karo",
    "kre": "kare",
    "krenge": "karenge",
    "bta": "bata",
    "btao": "batao",
    "btayenge": "batayenge",
    "tk": "tak",
    "ni": "nahi",
    "nhi": "nahi",
    "nai": "nahi",
    "lga": "laga",
    "lgao": "lagao",
    "pkka": "pakka",
    "pka": "pakka",
    "hm": "hum",
    "pls": "please",
    "plz": "please",
}

_COMBINED_FAST_RE = re.compile(
    r"\b(?:"
    r"oh\s+tee\s+pee|o\s+t\s+p|p\s+(?:a\s+n|i\s+n)|c\s+v\s+v|i\s+c\s+u|e\s+m\s+i|"
    r"kal\s+(?:rekording|recordin|recordng|recording|record)|"
    + build_trie_body(list(_TOKEN_CANON_MAP.keys()))
    + r")\b",
    re.IGNORECASE,
)
_HAS_DIGIT_WORD_RE = build_trie_regex(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
)
_H_SMS_RE = re.compile(r"([A-Za-z]{2,}\s+)h\b")


def _replace_combined(match: re.Match[str]) -> str:
    raw_low = match.group(0).lower()
    mapped = _TOKEN_CANON_MAP.get(raw_low)
    if mapped is not None:
        return mapped
    collapsed = _WHITESPACE_RE.sub(" ", raw_low)
    if collapsed in _ACRONYM_EXACT:
        return _ACRONYM_EXACT[collapsed]
    parts = collapsed.split(" ", 1)
    if len(parts) == 2 and parts[0] == "kal":
        root = _TOKEN_CANON_MAP.get(parts[1], parts[1])
        return f"call {root}"
    return match.group(0)


def collapse_spoken_digits(text: str, min_run: int = 6) -> str:
    """Collapse >= min_run contiguous spoken digit words into numeric digits in O(n) time."""
    if not _HAS_DIGIT_WORD_RE.search(text):
        return text

    matches = list(_ALPHA_WORD_RE.finditer(text))
    if len(matches) < min_run:
        return text

    runs: list[tuple[int, int, str]] = []
    idx = 0
    n = len(matches)
    while idx < n:
        tok = matches[idx].group(0).lower()
        if tok not in _DIGIT_WORDS:
            idx += 1
            continue

        run_end = idx
        digits = [_DIGIT_WORDS[tok]]
        while run_end + 1 < n:
            gap = text[matches[run_end].end() : matches[run_end + 1].start()]
            if not _GAP_ONLY_RE.fullmatch(gap):
                break
            nxt_tok = matches[run_end + 1].group(0).lower()
            if nxt_tok not in _DIGIT_WORDS:
                break
            digits.append(_DIGIT_WORDS[nxt_tok])
            run_end += 1

        if len(digits) >= min_run:
            non_o_count = sum(
                1 for k in range(idx, run_end + 1) if matches[k].group(0).lower() not in ("oh", "o")
            )
            if non_o_count >= 2:
                runs.append((matches[idx].start(), matches[run_end].end(), "".join(digits)))
        idx = run_end + 1

    if not runs:
        return text

    out: list[str] = []
    cursor = 0
    for start, end, collapsed in runs:
        out.append(text[cursor:start])
        out.append(collapsed)
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def normalize_asr_text(text: str) -> str:
    """Normalize ASR acronyms, phonetic typos, Hinglish SMS shorthand, and spoken digits in O(n)."""
    if not text:
        return text
    out = _COMBINED_FAST_RE.sub(_replace_combined, text)
    if " h" in out or "\th" in out:
        out = _H_SMS_RE.sub(r"\g<1>hai", out)
    return collapse_spoken_digits(out, min_run=6)
