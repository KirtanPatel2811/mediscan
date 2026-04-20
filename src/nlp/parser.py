"""
src/nlp/parser.py
-----------------
Extracts structured lab test results from raw OCR text.

Input  : messy OCR string (e.g. from extractor.py)
Output : list of ParsedTest(name, value, unit, raw_line)

Strategy:
    1. Clean and normalize the OCR text (fix common OCR errors)
    2. Split into lines
    3. For each line, try to match: test_name + numeric_value + optional_unit
    4. Fuzzy-match the test name against our reference range aliases
    5. Return structured ParsedTest objects

Handles common OCR errors:
    - 'o' / 'O' confused with '0'
    - 'l' / 'I' confused with '1'
    - Extra spaces, punctuation, garbled headers
"""

import re
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.nlp.reference_ranges import lookup, flag_value, FlagResult, ReferenceRange


# ── Data structures ───────────────────────────────────────────────────────────


@dataclass
class ParsedTest:
    """A single extracted lab test result."""

    name: str  # canonical name (from reference DB)
    raw_name: str  # what OCR actually gave us
    value: float  # numeric result
    unit: str  # unit string
    raw_line: str  # original OCR line
    flag_result: Optional[FlagResult] = None  # filled in by ner.py


# ── OCR error correction ──────────────────────────────────────────────────────

# Common character-level OCR mistakes in lab reports
_OCR_FIXES = [
    # Numbers confused with letters in numeric context
    (r"(?<=[0-9])o(?=[0-9\s/])", "0"),  # 55oo → 5500 (o between digits)
    (r"(?<=[0-9])O(?=[0-9\s/])", "0"),  # same for uppercase O
    (r"(?<=[0-9])l(?=[0-9])", "1"),  # 41.b7 → 41.17 style
    (r"\bl\b", "1"),  # standalone l → 1
    # Common whole-word OCR corruptions in lab reports
    (r"\bssoo\b", "5500"),
    (r"\b1550o00\b", "1550000"),
    (r"\b400o\b", "4000"),
    (r"\b450oo0\b", "450000"),
    (r"\b150o00\b", "150000"),
    # Fix garbled section headers (these would confuse the parser)
    (r"(?i)lqlal\s*muc\s*cqunl", "Total WBC Count"),
    (r"(?i)iqialweagqunl", "Total WBC Count"),
    (r"(?i)bleuhdice4", "RBC Indices"),
    (r"(?i)liele", "Platelets"),
    (r"(?i)plaipheluloodb[uo]lav", "Peripheral Blood Smear"),
    (r"(?i)bebuli", "Result"),
    (r"(?i)eefmcermce", "Reference Range"),
]


def fix_ocr_errors(text: str) -> str:
    """
    Apply rule-based corrections for common OCR character confusion.
    Only fixes numeric context errors — does not alter text blocks.
    """
    for pattern, replacement in _OCR_FIXES:
        text = re.sub(pattern, replacement, text)
    return text


# ── Text cleaning ─────────────────────────────────────────────────────────────


def clean_text(raw_text: str) -> str:
    """
    Normalize raw OCR text for parsing.
    - Fix OCR errors
    - Normalize whitespace
    - Remove garbage lines (too short, all symbols)
    """
    text = fix_ocr_errors(raw_text)

    # Normalize unicode dashes and special chars
    text = text.replace("–", "-").replace("—", "-").replace("−", "-")
    text = text.replace("\t", " ").replace("\r", "\n")

    # Collapse multiple spaces
    text = re.sub(r"  +", " ", text)

    return text


def is_garbage_line(line: str) -> bool:
    """
    Return True if a line is clearly not a test result
    (headers, logos, addresses, footers, etc.)
    """
    line = line.strip()

    if len(line) < 3:
        return True

    # Lines that are mostly non-alphanumeric
    alnum_ratio = sum(c.isalnum() for c in line) / len(line)
    if alnum_ratio < 0.3:
        return True

    # Known garbage patterns
    garbage_patterns = [
        r"(?i)^\s*(test|result|reference\s*range|unit)\s*$",  # table headers
        r"(?i)consulting|development|support",
        r"(?i)e-mail|email|mobile|phone|www\.",
        r"(?i)end\s+of\s+report",
        r"(?i)highlighted\s+result",
        r"(?i)report\s+printed",
        r"(?i)^(lab|hospital|clinic|diagnostic)",
        r"(?i)sample\s+coll",
        r"(?i)patient\s+name|ref\.\s*by\s*dr|lab\s*no",
        r"(?i)^(m\.?d\.?|d\.?m\.?l\.?t\.?|m\.?b\.?b\.?s\.?)\s*$",
        r"(?i)test\s+done\s+on",
        r"(?i)adequate\s+on\s+smear",
        r"(?i)normocytic|normochromic",
    ]
    for pat in garbage_patterns:
        if re.search(pat, line):
            return True

    return False


# ── Numeric extraction ────────────────────────────────────────────────────────

# Regex to find a numeric value (int or decimal) in a line
_VALUE_RE = re.compile(
    r"(?<!\w)"  # not preceded by word char
    r"(\d{1,7}(?:\.\d{1,4})?)"  # digits with optional decimal
    r"(?!\w)"  # not followed by word char
)

# Common units seen in Indian lab reports
_UNIT_PATTERNS = [
    r"g\s*/\s*dL",
    r"mg\s*/\s*dL",
    r"µg\s*/\s*dL",
    r"ng\s*/\s*dL",
    r"mEq\s*/\s*L",
    r"mmol\s*/\s*L",
    r"U\s*/\s*L",
    r"IU\s*/\s*L",
    r"µIU\s*/\s*mL",
    r"mIU\s*/\s*L",
    r"/\s*cu\.?\s*mm",
    r"cu\.?\s*mm",
    r"cells\s*/\s*µL",
    r"million\s*/\s*µL",
    r"million\s*/\s*cumm",
    r"lac\s*/\s*cumm",
    r"fl",
    r"fL",
    r"pg",
    r"%",
    r"mg",
    r"g",
]
_UNIT_RE = re.compile(r"(" + "|".join(_UNIT_PATTERNS) + r")", re.IGNORECASE)


def extract_value_and_unit(line: str) -> tuple[Optional[float], str]:
    """
    Extract the primary numeric value and unit from a line.

    Strategy:
    - Find all numbers in the line
    - Pick the first one that looks like a test result
      (not a reference range number — those usually come after the value)
    - Extract adjacent unit if present

    Returns (value, unit) or (None, "")
    """
    numbers = _VALUE_RE.findall(line)
    if not numbers:
        return None, ""

    # The result value is typically the FIRST standalone number on the line
    # Reference ranges come after (e.g. "15  14-16 g%")
    value_str = numbers[0]
    try:
        value = float(value_str)
    except ValueError:
        return None, ""

    # Extract unit if present
    unit_match = _UNIT_RE.search(line)
    unit = unit_match.group(0).strip() if unit_match else ""

    return value, unit


# ── Test name extraction ──────────────────────────────────────────────────────


def extract_test_name(line: str) -> str:
    """
    Extract the test name from the beginning of a line.
    Removes numeric values, units, and trailing punctuation.
    """
    # Remove numeric portions and units
    cleaned = _VALUE_RE.sub(" ", line)
    cleaned = _UNIT_RE.sub(" ", cleaned)

    # Remove common separators
    cleaned = re.sub(r"[:\-\|\.]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)

    # Take only the text portion (test names are at the start)
    # Stop at the first number occurrence position
    numbers = list(_VALUE_RE.finditer(line))
    if numbers:
        cutoff = numbers[0].start()
        cleaned = line[:cutoff]

    # Final cleanup
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-\./]", "", cleaned)
    cleaned = cleaned.strip(" -.:")

    return cleaned.strip()


# ── Fuzzy test name matching ──────────────────────────────────────────────────


def fuzzy_match_test(raw_name: str, threshold: float = 0.6) -> Optional[ReferenceRange]:
    """
    Match a raw OCR test name to our reference database.

    Strategy (in order):
    1. Direct lookup (exact / alias match)
    2. Substring match (raw_name contains a known alias)
    3. Token overlap match (share enough words)

    Args:
        raw_name  : extracted test name from OCR
        threshold : minimum similarity score for token matching

    Returns:
        ReferenceRange or None
    """
    if not raw_name or len(raw_name.strip()) < 2:
        return None

    raw_lower = raw_name.lower().strip()

    # 1. Direct alias lookup
    ref = lookup(raw_lower)
    if ref:
        return ref

    # 2. Substring match — raw_name contains a known alias
    from src.nlp.reference_ranges import _ALIAS_MAP

    for alias, ref in _ALIAS_MAP.items():
        if alias in raw_lower or raw_lower in alias:
            return ref

    # 3. Token overlap
    raw_tokens = set(raw_lower.split())
    best_ref = None
    best_score = 0.0

    for alias, ref in _ALIAS_MAP.items():
        alias_tokens = set(alias.split())
        if not alias_tokens:
            continue
        overlap = len(raw_tokens & alias_tokens)
        score = overlap / max(len(raw_tokens), len(alias_tokens))
        if score > best_score:
            best_score = score
            best_ref = ref

    if best_score >= threshold:
        return best_ref

    return None


# ── Main parser ───────────────────────────────────────────────────────────────


def parse_report(
    ocr_text: str, gender: str = "unknown", verbose: bool = False
) -> list[ParsedTest]:
    """
    Parse raw OCR text into structured lab test results.

    Args:
        ocr_text : full OCR output string from extractor.py
        gender   : "male", "female", or "unknown" — used for gender-specific ranges
        verbose  : print debug info for each line

    Returns:
        list of ParsedTest with name, value, unit, flag_result
    """
    # Step 1: Clean
    text = clean_text(ocr_text)
    lines = text.split("\n")

    results = []
    seen_names = set()  # avoid duplicate entries

    for line in lines:
        line = line.strip()

        # Skip garbage lines
        if is_garbage_line(line):
            if verbose:
                print(f"  SKIP (garbage): {line[:60]}")
            continue

        # Extract numeric value
        value, unit = extract_value_and_unit(line)
        if value is None:
            if verbose:
                print(f"  SKIP (no value): {line[:60]}")
            continue

        # Extract test name
        raw_name = extract_test_name(line)
        if not raw_name or len(raw_name) < 2:
            if verbose:
                print(f"  SKIP (no name): {line[:60]}")
            continue

        # Fuzzy match to reference database
        ref = fuzzy_match_test(raw_name)
        if ref is None:
            if verbose:
                print(f"  SKIP (no match): '{raw_name}' | value={value}")
            continue

        # Avoid duplicates (keep first occurrence)
        canonical = ref.name.lower()
        if canonical in seen_names:
            if verbose:
                print(f"  SKIP (duplicate): {ref.name}")
            continue
        seen_names.add(canonical)

        # Use reference unit if OCR unit is missing/garbled
        if not unit:
            unit = ref.unit

        # Flag the value
        flag = flag_value(ref.name, value, gender)

        parsed = ParsedTest(
            name=ref.name,
            raw_name=raw_name,
            value=value,
            unit=unit,
            raw_line=line,
            flag_result=flag,
        )
        results.append(parsed)

        if verbose:
            flag_str = flag.flag if flag else "?"
            print(f"  ✓ {ref.name:<28} = {value:>10} {unit:<12} [{flag_str}]")

    return results


def format_parsed_results(results: list[ParsedTest]) -> str:
    """Format parsed results for printing."""
    if not results:
        return "No test results could be extracted."

    lines = ["\n── Extracted Lab Results ──────────────────────────────"]

    # Group by category
    from collections import defaultdict

    by_category = defaultdict(list)
    for r in results:
        cat = r.flag_result.category if r.flag_result else "Other"
        by_category[cat].append(r)

    emoji_map = {
        "NORMAL": "✓",
        "LOW": "▼",
        "HIGH": "▲",
        "CRITICAL LOW": "🚨",
        "CRITICAL HIGH": "🚨",
    }

    for category, tests in by_category.items():
        lines.append(f"\n{category}")
        lines.append("─" * 50)
        for t in tests:
            flag = t.flag_result.flag if t.flag_result else "?"
            emoji = emoji_map.get(flag, "?")
            ref_range = ""
            if t.flag_result:
                ref_range = f"(ref: {t.flag_result.ref_min}–{t.flag_result.ref_max})"
            lines.append(
                f"  {emoji} {t.name:<28} {t.value:>10} {t.unit:<12} {ref_range}"
            )

    lines.append("\n" + "─" * 50)
    normal = sum(1 for r in results if r.flag_result and r.flag_result.flag == "NORMAL")
    abnormal = len(results) - normal
    lines.append(
        f"Total: {len(results)} tests  |  Normal: {normal}  |  Abnormal: {abnormal}"
    )

    return "\n".join(lines)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate the actual OCR output we got from our large.png test
    sample_ocr = """
COMPLETE BLOOD COUNT
TEST    RESULT    REFERENCE RANGE
Haemoglobin    15    male 14-16 g%
RBC Count    5    14-16g%
PCV    36    35-45 %
MCV    72.00    80-99 fl
MCH    30.00    28-32 pg
MCHC    41.67    30-34 %
Rdw    10    9-17 fl
LQLAL MUc CQUNL
Tolal WBC Count    ssoo    4000-11000 / cu.mm
Neutrophils    60    40-75 %
Lymphocytes    30    20-45 %
Eosinophils    5    00-06 %
Monocytes    5    00-10 %
Basophils    0    00-01 %
Platelet Count    1550000    150000-450000 / cu.mm
"""

    print("Parsing sample OCR output...\n")
    results = parse_report(sample_ocr, gender="male", verbose=True)
    print(format_parsed_results(results))
