"""
src/nlp/ner.py
--------------
Named Entity Recognition and full NLP pipeline for MediScan.
Ties together OCR → parser → reference ranges → structured report dict.
"""

import re
import sys
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from collections import defaultdict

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
    Extract patient metadata from OCR text.
    Gender detection looks ONLY near the SEX field to avoid
    false matches from reference range text like 'Female: 12-14 g%'.
    """
    info = PatientInfo()

    # ── Patient name ──────────────────────────────────────────────────────
    name_match = re.search(
        r'patient\s*name\s*[:\-]?\s*(?:mr\.?|mrs\.?|ms\.?|dr\.?)?\s*([A-Z][A-Z\s]{2,30})',
        ocr_text, re.IGNORECASE
    )
    if name_match:
        info.name = name_match.group(1).strip().title()

    # ── Gender — only look within 60 chars of SEX field ──────────────────
    # This prevents false matches from reference range text like "Female: 12-14 g%"
    sex_match = re.search(r'sex\s*[:\-]?\s*(.{1,30})', ocr_text, re.IGNORECASE)
    if sex_match:
        sex_context = sex_match.group(1).strip().lower()
        if re.search(r'\bfemale\b|\bf\b', sex_context):
            info.gender = "female"
        elif re.search(r'\bmale\b|\bm\b|\bmak\b|\bmab\b', sex_context):
            info.gender = "male"
    else:
        # Fallback — look for SEX anywhere but exclude reference range lines
        lines = ocr_text.split('\n')
        for line in lines:
            if re.search(r'(?i)\bsex\b', line) and not re.search(r'(?i)g/dL|g%|mg', line):
                if re.search(r'(?i)\bfemale\b', line):
                    info.gender = "female"
                    break
                elif re.search(r'(?i)\bmale\b|\bmak\b|\bmab\b', line):
                    info.gender = "male"
                    break

    # ── Age ───────────────────────────────────────────────────────────────
    age_match = re.search(
        r'age\s*[:\-]?\s*(\d{1,3})\s*(?:years?|yrs?|y)?',
        ocr_text, re.IGNORECASE
    )
    if age_match:
        info.age = f"{age_match.group(1)} Years"

    # ── Date ─────────────────────────────────────────────────────────────
    date_match = re.search(
        r'(?:date|dt)\s*[:\-]?\s*'
        r'(\d{1,2}[-/\s]\w{2,9}[-/\s]\d{2,4}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
        ocr_text, re.IGNORECASE
    )
    if date_match:
        info.date = date_match.group(1).strip()

    # ── Lab name ──────────────────────────────────────────────────────────
    lines = ocr_text.strip().split('\n')
    for line in lines[:8]:
        line = line.strip()
        if (len(line) > 5 and
                re.search(r'(?i)(lab|diagnostic|clinical|pathology|hospital|centre|data)', line) and
                not re.search(r'(?i)(no\.|number|date|patient|ref)', line)):
            info.lab_name = line
            break

    return info


# ── Build structured report dict ─────────────────────────────────────────────

def build_report_dict(patient: PatientInfo, parsed: list[ParsedTest]) -> dict:
    """Build final structured report dict for LLM summariser."""
    tests_list = []
    for t in parsed:
        flag    = t.flag_result.flag if t.flag_result else "UNKNOWN"
        meaning = ""
        if t.flag_result:
            if "LOW" in flag:
                meaning = t.flag_result.low_meaning
            elif "HIGH" in flag:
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

    flags    = [t["flag"] for t in tests_list]
    critical = sum(1 for f in flags if "CRITICAL" in f)
    high     = sum(1 for f in flags if f == "HIGH")
    low      = sum(1 for f in flags if f == "LOW")
    normal   = sum(1 for f in flags if f == "NORMAL")
    cats     = list(dict.fromkeys(t["category"] for t in tests_list))

    return {
        "patient": {
            "name"    : patient.name,
            "gender"  : patient.gender,
            "age"     : patient.age,
            "date"    : patient.date,
            "lab_name": patient.lab_name
        },
        "tests"          : tests_list,
        "summary_stats"  : {
            "total"   : len(tests_list),
            "normal"  : normal,
            "low"     : low,
            "high"    : high,
            "critical": critical
        },
        "categories_found": cats,
        "has_critical"    : critical > 0
    }


# ── Full NLP pipeline ─────────────────────────────────────────────────────────

def run_nlp_pipeline(ocr_text: str, verbose: bool = False) -> dict:
    """Raw OCR text → structured report dict."""
    patient = extract_patient_info(ocr_text)
    if verbose:
        print(f"  Patient : {patient.name} | {patient.gender} | {patient.age} | {patient.date}")
    parsed  = parse_report(ocr_text, gender=patient.gender, verbose=verbose)
    return build_report_dict(patient, parsed)


# ── Pretty console output ─────────────────────────────────────────────────────

def print_report(report: dict) -> None:
    p = report["patient"]
    s = report["summary_stats"]
    emoji_map = {
        "NORMAL": "✓", "LOW": "▼", "HIGH": "▲",
        "CRITICAL LOW": "🚨", "CRITICAL HIGH": "🚨", "UNKNOWN": "?",
    }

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
        print("\n⚠️  CRITICAL VALUES — Please consult a doctor immediately.")

    by_cat = defaultdict(list)
    for t in report["tests"]:
        by_cat[t["category"]].append(t)

    for cat, tests in by_cat.items():
        print(f"\n── {cat} {'─'*(52 - len(cat))}")
        for t in tests:
            e   = emoji_map.get(t["flag"], "?")
            ref = f"ref: {t['ref_min']}–{t['ref_max']} {t['unit']}" if t['ref_min'] is not None else ""
            print(f"  {e} {t['name']:<28} {t['value']:>10}   {ref}")
            if t["meaning"] and t["flag"] != "NORMAL":
                sentence = t["meaning"].split('.')[0] + '.'
                print(f"    → {sentence}")

    print("\n" + "="*60)


# ── End-to-end from image ─────────────────────────────────────────────────────

def process_image(image_path: str | Path, gpu: bool = True, verbose: bool = False) -> dict:
    """Image → structured report dict (Phase 1 + Phase 2 combined)."""
    from src.ocr.extractor import preprocess_and_extract
    print(f"\nProcessing: {Path(image_path).name}")
    print("─" * 40)
    ocr = preprocess_and_extract(image_path, gpu=gpu)
    print(f"OCR confidence: {ocr.confidence:.1%} | Lines: {len(ocr.lines)}")
    report = run_nlp_pipeline(ocr.full_text, verbose=verbose)
    return report


def process_pdf(pdf_path: str | Path, gpu: bool = True, verbose: bool = False) -> dict:
    """PDF → structured report dict."""
    from src.ocr.pdf_loader import extract_text_from_pdf, merge_page_results
    results       = extract_text_from_pdf(pdf_path, gpu=gpu)
    combined_text = merge_page_results(results)
    return run_nlp_pipeline(combined_text, verbose=verbose)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) >= 2:
        image_path = Path(sys.argv[1])
        report = process_image(image_path, gpu=True, verbose=False)
    else:
        sample_ocr = """
Crystal Data Inc.
LAB NO: 5    DATE: 12-Aug-2011
PATIENT NAME: MR. KETAN CHAVAN    SEX: Male    AGE: 29 Years
COMPLETE BLOOD COUNT
Haemoglobin
15
male 14-16 g/dL
RBC Count
5
PCV
36
MCV
72.00
MCH
30.00
MCHC
41.67
RDW
10
Total WBC Count
5500
Neutrophils
60
Lymphocytes
30
Eosinophils
5
Monocytes
5
Basophils
0
Platelet Count
1550000
"""
        report = run_nlp_pipeline(sample_ocr, verbose=True)

    print_report(report)

    out = Path("data/processed/report_structured.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nJSON saved → {out}")