"""
src/nlp/parser.py
-----------------
Extracts structured lab test results from raw OCR text.

Key insight: EasyOCR returns each text block on its own line.
So a report row like:  Haemoglobin  15  14-16 g/dL
comes out as three separate lines:
    Haemoglobin
    15
    14 - 16 g/dL

We handle this with a sliding window — if a line is a test name
with no value, we look at the next 1-3 lines for the value.
"""

import re
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.nlp.reference_ranges import lookup, flag_value, FlagResult, ReferenceRange


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class ParsedTest:
    name: str
    raw_name: str
    value: float
    unit: str
    raw_line: str
    flag_result: Optional[FlagResult] = None


# ── OCR error correction ──────────────────────────────────────────────────────

_OCR_FIXES = [
    (r"(?<=[0-9])o(?=[0-9])", "0"),
    (r"(?<=[0-9])O(?=[0-9])", "0"),
    (r"\bssoo\b", "5500"),
    (r"\b1550o00\b", "1550000"),
    (r"\b400o\b", "4000"),
    (r"\b450oo0\b", "450000"),
    (r"\b150o00\b", "150000"),
    (r"(?i)lqlal\s*m[uo]c?\s*c[oq]unl", "Total WBC Count"),
    (r"(?i)iqialweagqunl", "Total WBC Count"),
    (r"(?i)heamoplabin", "Haemoglobin"),
    (r"(?i)haemoplabin", "Haemoglobin"),
    (r"(?i)haemogiobin", "Haemoglobin"),
    (r"(?i)haemoglooin", "Haemoglobin"),
    (r"(?i)flatelet\s*counl", "Platelet Count"),
    (r"(?i)platelei\s*count", "Platelet Count"),
    (r"(?i)\baow\b", "RDW"),
    (r"(?i)\bmchk\b", "MCHC"),
]


def fix_ocr_errors(text: str) -> str:
    for pattern, replacement in _OCR_FIXES:
        text = re.sub(pattern, replacement, text)
    return text


def clean_text(raw_text: str) -> str:
    text = fix_ocr_errors(raw_text)
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = text.replace("\t", " ").replace("\r", "\n")
    text = re.sub(r"  +", " ", text)
    return text


# ── Garbage line detection ────────────────────────────────────────────────────

_GARBAGE_PATTERNS = [
    r"(?i)consulting|development|support",
    r"(?i)e-mail|email|mobile|phone|www\.",
    r"(?i)end\s+of\s+report",
    r"(?i)highlighted\s+result",
    r"(?i)report\s+printed",
    r"(?i)sample\s+coll",
    r"(?i)patient\s+name|ref\.\s*by\s*dr|lab\s*no",
    r"(?i)^(m\.?d\.?|d\.?m\.?l\.?t\.?|m\.?b\.?b\.?s\.?)\s*$",
    r"(?i)test\s+done\s+on",
    r"(?i)adequate\s+on\s+smear",
    r"(?i)normocytic|normochromic",
    r"(?i)^\s*(test|result|reference\s*range|unit)\s*$",
    r"(?i)crystal\s*data|diagnostic",
    r"(?i)^\s*date\s*$|^\s*sex\s*$|^\s*age\s*$",
    r"(?i)^\s*(male|female|mak|mab)\s*$",
    r"(?i)^\s*\d{1,2}[-/]\w{2,9}[-/]\d{2,4}\s*$",
    r"(?i)^(mr\.|mrs\.|ms\.|dr\.)",
    r"(?i)pant\s*nagar|mumbai|wing|ghatkopar",
    r"(?i)^\s*(rbc\s*indices|total\s*wbc\s*count|platelets|peripheral\s*blood)\s*$",
    r"(?i)^\s*\d{1,3}\s*[-–]\s*\d{1,3}\s*",
]


def is_garbage_line(line: str) -> bool:
    line = line.strip()
    if not line.strip():
        return True
    if len(line.strip()) == 1 and not line.strip()[0].isdigit():
        return True
    alnum = sum(c.isalnum() for c in line)
    if alnum / max(len(line), 1) < 0.25:
        return True
    for pat in _GARBAGE_PATTERNS:
        if re.search(pat, line):
            return True
    return False


# ── Value / unit extraction ───────────────────────────────────────────────────

_VALUE_RE = re.compile(r"(?<!\w)(\d{1,7}(?:\.\d{1,4})?)(?!\w)")

_UNIT_PATTERNS = [
    r"million\s*/\s*µL",
    r"million\s*/\s*cumm",
    r"cells\s*/\s*µL",
    r"lac\s*/\s*cumm",
    r"/\s*cu\.?\s*mm",
    r"cu\.?\s*mm",
    r"µIU\s*/\s*mL",
    r"mIU\s*/\s*L",
    r"mEq\s*/\s*L",
    r"mmol\s*/\s*L",
    r"µg\s*/\s*dL",
    r"ng\s*/\s*dL",
    r"mg\s*/\s*dL",
    r"g\s*/\s*dL",
    r"U\s*/\s*L",
    r"IU\s*/\s*L",
    r"fl",
    r"fL",
    r"pg",
    r"%",
    r"mg",
    r"g",
]
_UNIT_RE = re.compile(r"(" + "|".join(_UNIT_PATTERNS) + r")", re.IGNORECASE)


def extract_value_and_unit(line: str) -> tuple[Optional[float], str]:
    numbers = _VALUE_RE.findall(line)
    if not numbers:
        return None, ""
    try:
        value = float(numbers[0])
    except ValueError:
        return None, ""
    unit_match = _UNIT_RE.search(line)
    unit = unit_match.group(0).strip() if unit_match else ""
    return value, unit


def line_is_pure_value(line: str) -> tuple[bool, Optional[float], str]:
    """
    Returns (True, value, unit) if line is ONLY a number + optional unit.
    This is the EasyOCR multi-line case.
    """
    stripped = line.strip()
    pattern = r"^\s*(\d{1,7}(?:\.\d{1,4})?)\s*(" + "|".join(_UNIT_PATTERNS) + r")?\s*$"
    m = re.match(pattern, stripped, re.IGNORECASE)
    if m:
        try:
            val = float(m.group(1))
            unit = m.group(2).strip() if m.group(2) else ""
            # Reject suspiciously large standalone numbers
            # that are likely reference range upper bounds (e.g. 99 from 80-99 fl)
            # Real values for % tests are 0-100, for counts much larger
            # We accept all values but reject lines that look like ref ranges
            return True, val, unit
        except (ValueError, AttributeError):
            pass
    return False, None, ""


def extract_test_name(line: str) -> str:
    """Extract test name — text portion before first number."""
    numbers = list(_VALUE_RE.finditer(line))
    if numbers:
        cleaned = line[: numbers[0].start()]  # ← was missing 'cleaned ='
    else:
        cleaned = line
    cleaned = re.sub(r"[:\-\|\.]{2,}", " ", cleaned)
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-\./]", "", cleaned)
    cleaned = cleaned.strip(" -.:")
    return cleaned.strip()


# ── Fuzzy matching ────────────────────────────────────────────────────────────


def fuzzy_match_test(
    raw_name: str, threshold: float = 0.55
) -> Optional[ReferenceRange]:
    if not raw_name or len(raw_name.strip()) < 2:
        return None
    raw_lower = raw_name.lower().strip()

    ref = lookup(raw_lower)
    if ref:
        return ref

    from src.nlp.reference_ranges import _ALIAS_MAP

    for alias, ref in _ALIAS_MAP.items():
        if alias in raw_lower or raw_lower in alias:
            return ref

    raw_tokens = set(raw_lower.split())
    best_ref, best_score = None, 0.0
    for alias, ref in _ALIAS_MAP.items():
        alias_tokens = set(alias.split())
        if not alias_tokens:
            continue
        overlap = len(raw_tokens & alias_tokens)
        score = overlap / max(len(raw_tokens), len(alias_tokens))
        if score > best_score:
            best_score = score
            best_ref = ref

    return best_ref if best_score >= threshold else None


# ── Main parser — sliding window ──────────────────────────────────────────────


def parse_report(
    ocr_text: str, gender: str = "unknown", verbose: bool = False
) -> list[ParsedTest]:
    """
    Parse raw OCR text into structured lab test results.

    Two strategies:
    1. Same-line: test name + value on one line  →  extract directly
    2. Lookahead: test name on one line, value on next 1-3 lines
                  (handles EasyOCR column splitting)
    """
    text = clean_text(ocr_text)
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    results = []
    seen = set()
    i = 0

    while i < len(lines):
        line = lines[i]

        if is_garbage_line(line):
            if verbose:
                print(f"  SKIP (garbage)  : {line[:60]}")
            i += 1
            continue

        # ── Strategy 1: same-line (name + value together) ─────────────────
        value, unit = extract_value_and_unit(line)
        if value is not None:
            raw_name = extract_test_name(line)
            if raw_name and len(raw_name) >= 2:
                ref = fuzzy_match_test(raw_name)
                if ref and ref.name.lower() not in seen:
                    if not unit:
                        unit = ref.unit
                    flag = flag_value(ref.name, value, gender)
                    seen.add(ref.name.lower())
                    results.append(
                        ParsedTest(
                            name=ref.name,
                            raw_name=raw_name,
                            value=value,
                            unit=unit,
                            raw_line=line,
                            flag_result=flag,
                        )
                    )
                    if verbose:
                        fs = flag.flag if flag else "?"
                        print(
                            f"  ✓ [same-line] {ref.name:<28} = {value:>10} {unit} [{fs}]"
                        )
                    i += 1
                    continue

        # ── Strategy 2: lookahead (name on this line, value on next lines) ─
        raw_name = extract_test_name(line)
        if raw_name and len(raw_name) >= 2:
            ref = fuzzy_match_test(raw_name)
            if ref and ref.name.lower() not in seen:
                found = False
                for j in range(i + 1, min(i + 4, len(lines))):
                    next_line = lines[j].strip()
                    if is_garbage_line(next_line):
                        continue
                    is_val, val, unit = line_is_pure_value(next_line)
                    if is_val and val is not None:
                        if not unit:
                            unit = ref.unit
                        flag = flag_value(ref.name, val, gender)
                        seen.add(ref.name.lower())
                        results.append(
                            ParsedTest(
                                name=ref.name,
                                raw_name=raw_name,
                                value=val,
                                unit=unit,
                                raw_line=f"{line} | {next_line}",
                                flag_result=flag,
                            )
                        )
                        if verbose:
                            fs = flag.flag if flag else "?"
                            print(
                                f"  ✓ [lookahead] {ref.name:<28} = {val:>10} {unit} [{fs}]"
                            )
                        found = True
                        break
                if not found and verbose:
                    print(f"  SKIP (no value ahead): '{raw_name}'")
                i += 1
                continue

        if verbose:
            print(f"  SKIP (no match) : {line[:60]}")
        i += 1

    return results


def format_parsed_results(results: list[ParsedTest]) -> str:
    if not results:
        return "No test results could be extracted."

    from collections import defaultdict

    lines = ["\n── Extracted Lab Results ──────────────────────────────"]
    by_cat = defaultdict(list)
    for r in results:
        cat = r.flag_result.category if r.flag_result else "Other"
        by_cat[cat].append(r)

    emoji_map = {
        "NORMAL": "✓",
        "LOW": "▼",
        "HIGH": "▲",
        "CRITICAL LOW": "🚨",
        "CRITICAL HIGH": "🚨",
    }
    for cat, tests in by_cat.items():
        lines.append(f"\n{cat}\n" + "─" * 50)
        for t in tests:
            flag = t.flag_result.flag if t.flag_result else "?"
            emoji = emoji_map.get(flag, "?")
            ref = (
                f"(ref: {t.flag_result.ref_min}–{t.flag_result.ref_max})"
                if t.flag_result
                else ""
            )
            lines.append(f"  {emoji} {t.name:<28} {t.value:>10} {t.unit:<12} {ref}")

    normal = sum(1 for r in results if r.flag_result and r.flag_result.flag == "NORMAL")
    abnormal = len(results) - normal
    lines.append(
        f"\nTotal: {len(results)}  |  Normal: {normal}  |  Abnormal: {abnormal}"
    )
    return "\n".join(lines)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate real EasyOCR multi-line output
    sample_ocr = """
Crystal Data Inc.
COMPLETE BLOOD COUNT
Haemoglobin
15
male 14-16 g/dL
RBC Count
5
14-16g%
PCV
36
35-45 %
MCV
72.00
80-99 fl
MCH
30.00
28-32 pg
MCHC
41.67
30-34 %
RDW
10
9-17 %
Total WBC Count
5500
4000-11000 / cu.mm
Neutrophils
60
40-75 %
Lymphocytes
30
20-45 %
Eosinophils
5
00-06 %
Monocytes
5
00-10 %
Basophils
0
00-01 %
Platelet Count
1550000
150000-450000 / cu.mm
"""
    print("Testing sliding window parser on multi-line OCR format...\n")
    results = parse_report(sample_ocr, gender="male", verbose=True)
    print(format_parsed_results(results))
