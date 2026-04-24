"""
tests/test_nlp.py
-----------------
Unit tests for the NLP pipeline.
These run without GPU or LLM — fast CI-friendly tests.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.nlp.reference_ranges import lookup, flag_value
from src.nlp.parser import parse_report, fix_ocr_errors
from src.nlp.ner import extract_patient_info, run_nlp_pipeline


# ── Reference range tests ─────────────────────────────────────────────────────

class TestReferenceRanges:

    def test_lookup_canonical_name(self):
        ref = lookup("haemoglobin")
        assert ref is not None
        assert ref.name == "Haemoglobin"

    def test_lookup_alias(self):
        ref = lookup("hb")
        assert ref is not None
        assert ref.name == "Haemoglobin"

    def test_lookup_ocr_typo(self):
        ref = lookup("haemoplabin")
        assert ref is not None
        assert ref.name == "Haemoglobin"

    def test_lookup_nonexistent(self):
        ref = lookup("xyz_not_a_test")
        assert ref is None

    def test_flag_normal(self):
        result = flag_value("Haemoglobin", 15.0, "male")
        assert result is not None
        assert result.flag == "NORMAL"

    def test_flag_low(self):
        result = flag_value("Haemoglobin", 9.0, "male")
        assert result is not None
        assert result.flag == "LOW"

    def test_flag_high(self):
        result = flag_value("MCHC", 41.67, "unknown")
        assert result is not None
        assert result.flag == "HIGH"

    def test_flag_critical_high(self):
        result = flag_value("Platelet Count", 1550000.0, "unknown")
        assert result is not None
        assert result.flag == "CRITICAL HIGH"

    def test_flag_gender_specific_male(self):
        result = flag_value("Haemoglobin", 14.0, "male")
        assert result.flag == "NORMAL"

    def test_flag_gender_specific_female(self):
        # 14 g/dL is normal for female (11.5–15.5) but borderline for male
        result = flag_value("Haemoglobin", 14.0, "female")
        assert result.flag == "NORMAL"

    def test_flag_low_haemoglobin_female(self):
        result = flag_value("Haemoglobin", 9.0, "female")
        assert result.flag == "LOW"


# ── OCR error correction tests ────────────────────────────────────────────────

class TestOCRFixes:

    def test_fix_ssoo(self):
        assert fix_ocr_errors("ssoo") == "5500"

    def test_fix_1550o00(self):
        assert fix_ocr_errors("1550o00") == "1550000"

    def test_fix_400o(self):
        assert fix_ocr_errors("400o") == "4000"

    def test_fix_haemoplabin(self):
        result = fix_ocr_errors("haemoplabin")
        assert "Haemoglobin" in result

    def test_fix_mchk(self):
        result = fix_ocr_errors("MCHK")
        assert "MCHC" in result

    def test_no_change_clean_text(self):
        text = "Haemoglobin 15 g/dL"
        assert fix_ocr_errors(text) == text


# ── Parser tests ──────────────────────────────────────────────────────────────

class TestParser:

    SAMPLE_OCR = """
Haemoglobin
15
RBC Count
5
PCV
36
MCV
72.00
Platelet Count
1550000
"""

    def test_parse_finds_tests(self):
        results = parse_report(self.SAMPLE_OCR, gender="male")
        names = [r.name for r in results]
        assert "Haemoglobin" in names

    def test_parse_correct_value(self):
        results = parse_report(self.SAMPLE_OCR, gender="male")
        hb = next((r for r in results if r.name == "Haemoglobin"), None)
        assert hb is not None
        assert hb.value == 15.0

    def test_parse_platelet_critical(self):
        results = parse_report(self.SAMPLE_OCR)
        plt = next((r for r in results if r.name == "Platelet Count"), None)
        assert plt is not None
        assert plt.flag_result.flag == "CRITICAL HIGH"

    def test_parse_no_duplicates(self):
        results = parse_report(self.SAMPLE_OCR)
        names = [r.name for r in results]
        assert len(names) == len(set(names))

    def test_parse_empty_text(self):
        results = parse_report("")
        assert results == []


# ── Patient info extraction tests ─────────────────────────────────────────────

class TestPatientInfo:

    def test_extract_name(self):
        text = "PATIENT NAME: MR. KETAN CHAVAN"
        info = extract_patient_info(text)
        assert "Ketan" in info.name or "Chavan" in info.name

    def test_extract_gender_male(self):
        text = "SEX: Male"
        info = extract_patient_info(text)
        assert info.gender == "male"

    def test_extract_gender_female(self):
        text = "SEX: Female"
        info = extract_patient_info(text)
        assert info.gender == "female"

    def test_gender_not_confused_by_ref_range(self):
        # "Female: 12-14 g%" should NOT set gender to female
        text = "SEX: Male\nHaemoglobin 15 male 14-16 g%\nFemale: 12-14 g%"
        info = extract_patient_info(text)
        assert info.gender == "male"

    def test_extract_age(self):
        text = "AGE: 29 Years"
        info = extract_patient_info(text)
        assert "29" in info.age

    def test_extract_date(self):
        text = "DATE: 12-Aug-2011"
        info = extract_patient_info(text)
        assert "2011" in info.date or "Aug" in info.date


# ── Full pipeline integration test ────────────────────────────────────────────

class TestFullPipeline:

    FULL_OCR = """
Crystal Data Inc.
PATIENT NAME: MR. KETAN CHAVAN    SEX: Male    AGE: 29 Years
DATE: 12-Aug-2011
COMPLETE BLOOD COUNT
Haemoglobin
15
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

    def test_pipeline_returns_dict(self):
        report = run_nlp_pipeline(self.FULL_OCR)
        assert isinstance(report, dict)
        assert "patient" in report
        assert "tests" in report
        assert "summary_stats" in report

    def test_pipeline_finds_tests(self):
        report = run_nlp_pipeline(self.FULL_OCR)
        assert report["summary_stats"]["total"] > 0

    def test_pipeline_detects_critical(self):
        report = run_nlp_pipeline(self.FULL_OCR)
        assert report["has_critical"] is True

    def test_pipeline_gender_correct(self):
        report = run_nlp_pipeline(self.FULL_OCR)
        assert report["patient"]["gender"] == "male"
