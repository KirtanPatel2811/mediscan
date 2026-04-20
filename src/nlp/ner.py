"""
src/nlp/ner.py
--------------
Named Entity Recognition and full NLP pipeline for MediScan.

This is the main entry point for Phase 2.
It ties together:
    OCR text → parser → reference ranges → structured report dict

The output of this file feeds directly into Phase 3 (LLM summariser).

Output schema:
    {
        "patient": { name, gender, age, date, lab_name },
        "tests": [
            {
                "name": "Haemoglobin",
                "value": 15.0,
                "unit": "g/dL",
                "flag": "NORMAL",
                "ref_min": 13.5,
                "ref_max": 17.5,
                "category": "CBC",
                "meaning": ""
            },
            ...
        ],
        "summary_stats": {
            "total": 14,
            "normal": 9,
            "low": 3,
            "high": 1,
            "critical": 1
        },
        "categories_found": ["CBC", "CBC - Differential"],
        "has_critical": true
    }
"""

import re
import sys
import json
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.nlp.parser import parse_report, ParsedTest
from src.nlp.reference_ranges import flag_value


# ── Patient info extraction ───────────────────────────────────────────────────

@dataclass
class PatientInfo:
    name    : str = "Unknown"
    gender  : str = "unknown"
    age     : str = "Unknown"
    date    : str = "Unknown"
    lab_name: str = "Unknown"


def extract_patient_info(ocr_text: str) -> PatientInfo:
    """
    Extract patient metadata from OCR text using regex patterns.
    Handles common lab report formats seen in Indian local labs.
    """
    info = PatientInfo()
    text = ocr_text.upper()

    # Patient name
    name_match = re.search(
        r'patient\s*name\s*[:\-]?\s*(?:mr\.?|mrs\.?|ms\.?|dr\.?)?\s*([A-Z][A-Z\s]{2,30})',
        ocr_text, re.IGNORECASE
    )
    if name_match:
        info.name = name_match.group(1).strip().title()

    # Gender
    if re.search(r'\b(male|m)\b', ocr_text, re.IGNORECASE):
        info.gender = "male"
    if re.search(r'\b(female|f)\b', ocr_text, re.IGNORECASE):
        info.gender = "female"

    # Age
    age_match = re.search(
        r'age\s*[:\-]?\s*(\d{1,3})\s*(?:years?|yrs?|y)?',
        ocr_text, re.IGNORECASE
    )
    if age_match:
        info.age = f"{age_match.group(1)} Years"

    # Date
    date_match = re.search(
        r'(?:date|dt)\s*[:\-]?\s*'
        r'(\d{1,2}[-/]\w{2,9}[-/]\d{2,4}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
        ocr_text, re.IGNORECASE
    )
    if date_match:
        info.date = date_match.group(1).strip()

    # Lab name — usually at the top, a capitalized line before patient info
    lines = ocr_text.strip().split('\n')
    for line in lines[:6]:
        line = line.strip()
        if (len(line) > 5 and
                re.search(r'(?i)(lab|diagnostic|clinical|pathology|hospital|centre|center)', line) and
                not re.search(r'(?i)(no\.|number|date|name)', line)):
            info.lab_name = line
            break

    return info


# ── Full NLP pipeline ─────────────────────────────────────────────────────────

def build_report_dict(
    patient  : PatientInfo,
    parsed   : list[ParsedTest]
) -> dict:
    """
    Build the final structured report dictionary from patient info + parsed tests.
    This dict is what gets passed to the LLM summariser in Phase 3.
    """
    tests_list = []
    for t in parsed:
        flag = t.flag_result.flag if t.flag_result else "UNKNOWN"
        meaning = ""
        if t.flag_result:
            if flag in ("LOW", "CRITICAL LOW"):
                meaning = t.flag_result.low_meaning
            elif flag in ("HIGH", "CRITICAL HIGH"):
                meaning = t.flag_result.high_meaning

        tests_list.append({
            "name"    : t.name,
            "value"   : t.value,
            "unit"    : t.unit,
            "flag"    : flag,
            "ref_min" : t.flag_result.ref_min if t.flag_result else None,
            "ref_max" : t.flag_result.ref_max if t.flag_result else None,
            "category": t.flag_result.category if t.flag_result else "Other",
            "meaning" : meaning
        })

    # Summary stats
    flags = [t["flag"] for t in tests_list]
    critical = sum(1 for f in flags if "CRITICAL" in f)
    high     = sum(1 for f in flags if f == "HIGH")
    low      = sum(1 for f in flags if f == "LOW")
    normal   = sum(1 for f in flags if f == "NORMAL")

    categories = list(dict.fromkeys(t["category"] for t in tests_list))

    return {
        "patient": {
            "name"    : patient.name,
            "gender"  : patient.gender,
            "age"     : patient.age,
            "date"    : patient.date,
            "lab_name": patient.lab_name
        },
        "tests": tests_list,
        "summary_stats": {
            "total"   : len(tests_list),
            "normal"  : normal,
            "low"     : low,
            "high"    : high,
            "critical": critical
        },
        "categories_found": categories,
        "has_critical"    : critical > 0
    }


def run_nlp_pipeline(
    ocr_text : str,
    verbose  : bool = False
) -> dict:
    """
    Full NLP pipeline: raw OCR text → structured report dict.

    Args:
        ocr_text : raw text from extractor.py
        verbose  : print debug output

    Returns:
        structured report dict (ready for LLM summariser)
    """
    # Step 1: Extract patient info
    patient = extract_patient_info(ocr_text)

    if verbose:
        print(f"Patient: {patient.name} | Gender: {patient.gender} | "
              f"Age: {patient.age} | Date: {patient.date}")

    # Step 2: Parse test results
    parsed = parse_report(ocr_text, gender=patient.gender, verbose=verbose)

    if verbose:
        print(f"Extracted {len(parsed)} test results")

    # Step 3: Build structured dict
    report = build_report_dict(patient, parsed)

    return report


# ── Pretty console output ─────────────────────────────────────────────────────

def print_report(report: dict) -> None:
    """Print the structured report in a readable format."""
    p = report["patient"]
    s = report["summary_stats"]

    print("\n" + "="*60)
    print("MEDISCAN — STRUCTURED REPORT")
    print("="*60)
    print(f"Patient  : {p['name']}  |  {p['gender'].title()}  |  Age: {p['age']}")
    print(f"Date     : {p['date']}  |  Lab: {p['lab_name']}")
    print(f"Tests    : {s['total']} found  |  "
          f"✓ {s['normal']} Normal  |  "
          f"▼ {s['low']} Low  |  "
          f"▲ {s['high']} High  |  "
          f"🚨 {s['critical']} Critical")

    if report["has_critical"]:
        print("\n⚠️  CRITICAL VALUES DETECTED — Please consult a doctor immediately.")

    emoji_map = {
        "NORMAL"        : "✓",
        "LOW"           : "▼",
        "HIGH"          : "▲",
        "CRITICAL LOW"  : "🚨",
        "CRITICAL HIGH" : "🚨",
        "UNKNOWN"       : "?",
    }

    # Group by category
    from collections import defaultdict
    by_cat = defaultdict(list)
    for t in report["tests"]:
        by_cat[t["category"]].append(t)

    for cat, tests in by_cat.items():
        print(f"\n── {cat} {'─'*(50-len(cat))}")
        for t in tests:
            e = emoji_map.get(t["flag"], "?")
            ref = f"(ref: {t['ref_min']}–{t['ref_max']} {t['unit']})" if t['ref_min'] else ""
            print(f"  {e} {t['name']:<28} {t['value']:>10}  {ref}")
            if t["meaning"] and t["flag"] != "NORMAL":
                # Print first sentence of meaning only
                first_sentence = t["meaning"].split('.')[0] + '.'
                print(f"    → {first_sentence}")

    print("\n" + "="*60)


# ── Full pipeline from image ──────────────────────────────────────────────────

def process_image(
    image_path : str | Path,
    gpu        : bool = True,
    verbose    : bool = False
) -> dict:
    """
    Complete end-to-end pipeline: image → structured report dict.
    Combines OCR (Phase 1) + NLP (Phase 2).

    Args:
        image_path : path to scanned lab report image
        gpu        : use GPU for OCR
        verbose    : print debug info

    Returns:
        structured report dict
    """
    from src.ocr.extractor import preprocess_and_extract

    print(f"\nProcessing: {Path(image_path).name}")
    print("─" * 40)

    # Phase 1: OCR
    ocr_result = preprocess_and_extract(image_path, gpu=gpu)
    print(f"OCR confidence: {ocr_result.confidence:.1%} | Lines: {len(ocr_result.lines)}")

    # Phase 2: NLP
    report = run_nlp_pipeline(ocr_result.full_text, verbose=verbose)

    return report


def process_pdf(
    pdf_path : str | Path,
    gpu      : bool = True,
    verbose  : bool = False
) -> dict:
    """
    Complete pipeline for PDF lab reports.
    Merges results across all pages.
    """
    from src.ocr.pdf_loader import extract_text_from_pdf, merge_page_results

    results = extract_text_from_pdf(pdf_path, gpu=gpu)
    combined_text = merge_page_results(results)
    report = run_nlp_pipeline(combined_text, verbose=verbose)
    return report


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2:
        # Run on a real image
        image_path = Path(sys.argv[1])
        report = process_image(image_path, gpu=True, verbose=False)
    else:
        # Run on our known sample OCR text
        sample_ocr = """
Crystal Data Inc.
CONSULTING, DEVELOPMENT, SUPPORT
LAB NO: 5    DATE: 12-Aug-2011
PATIENT NAME: MR. KETAN CHAVAN    SEX: Male    AGE: 29 Years
SAMPLE COLL AT: CRYSTAL LAB

COMPLETE BLOOD COUNT
Haemoglobin    15    male 14-16 g/dL
RBC Count      5     14-16g%
PCV            36    35-45 %
MCV            72.00 80-99 fl
MCH            30.00 28-32 pg
MCHC           41.67 30-34 %
RDW            10    9-17 %
Total WBC Count  5500  4000-11000 / cu.mm
Neutrophils    60    40-75 %
Lymphocytes    30    20-45 %
Eosinophils    5     00-06 %
Monocytes      5     00-10 %
Basophils      0     00-01 %
Platelet Count 1550000  150000-450000 / cu.mm
"""
        report = run_nlp_pipeline(sample_ocr, verbose=False)

    print_report(report)

    # Also save as JSON (this is what Phase 3 LLM will consume)
    out = Path("data/processed/report_structured.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nStructured JSON saved → {out}")