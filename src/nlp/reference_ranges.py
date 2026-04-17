"""
src/nlp/reference_ranges.py
----------------------------
Reference range database for common lab tests.
Covers CBC, LFT, KFT, Lipid Profile, Thyroid, Blood Sugar,
Urine, and other routine tests done at local labs in India.

Each entry contains:
    - canonical name (how we'll display it)
    - aliases (what OCR might extract — handles typos too)
    - unit
    - reference ranges by gender/age group
    - clinical significance (what abnormal means in plain English)
"""

from dataclasses import dataclass, field
from typing import Optional


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
class ReferenceRange:
    """Reference range for a single test."""
    name          : str
    aliases       : list[str]
    unit          : str
    normal_min    : float
    normal_max    : float
    male_min      : Optional[float] = None
    male_max      : Optional[float] = None
    female_min    : Optional[float] = None
    female_max    : Optional[float] = None
    critical_low  : Optional[float] = None
    critical_high : Optional[float] = None
    category      : str = "General"
    low_meaning   : str = ""
    high_meaning  : str = ""


@dataclass
class FlagResult:
    """Result of flagging a test value."""
    test_name  : str
    value      : float
    unit       : str
    flag       : str          # "NORMAL", "LOW", "HIGH", "CRITICAL LOW", "CRITICAL HIGH"
    ref_min    : float
    ref_max    : float
    low_meaning  : str = ""
    high_meaning : str = ""
    category   : str = ""


# ── Reference range database ──────────────────────────────────────────────────

REFERENCE_RANGES: list[ReferenceRange] = [

    # ── Complete Blood Count (CBC) ────────────────────────────────────────────

    ReferenceRange(
        name        = "Haemoglobin",
        aliases     = ["haemoglobin", "hemoglobin", "hb", "hgb", "haemoplabin",
                       "heamoglobin", "haemogiobin", "hgb", "h b"],
        unit        = "g/dL",
        normal_min  = 11.5,
        normal_max  = 17.5,
        male_min    = 13.5,
        male_max    = 17.5,
        female_min  = 11.5,
        female_max  = 15.5,
        critical_low  = 7.0,
        critical_high = 20.0,
        category    = "CBC",
        low_meaning  = "May indicate anaemia. Common causes: iron deficiency, vitamin B12/folate deficiency, blood loss.",
        high_meaning = "May indicate polycythaemia or dehydration. Consult your doctor."
    ),

    ReferenceRange(
        name        = "RBC Count",
        aliases     = ["rbc count", "rbc", "red blood cell count", "red blood cells",
                       "erythrocyte count", "rbc coum"],
        unit        = "million/µL",
        normal_min  = 3.8,
        normal_max  = 6.1,
        male_min    = 4.5,
        male_max    = 6.1,
        female_min  = 3.8,
        female_max  = 5.2,
        category    = "CBC",
        low_meaning  = "Low red blood cell count — may indicate anaemia or blood loss.",
        high_meaning = "High RBC count — may indicate dehydration or polycythaemia."
    ),

    ReferenceRange(
        name        = "PCV",
        aliases     = ["pcv", "haematocrit", "hematocrit", "hct", "packed cell volume"],
        unit        = "%",
        normal_min  = 33.0,
        normal_max  = 52.0,
        male_min    = 40.0,
        male_max    = 52.0,
        female_min  = 33.0,
        female_max  = 47.0,
        category    = "CBC",
        low_meaning  = "Low haematocrit — consistent with anaemia.",
        high_meaning = "High haematocrit — may indicate dehydration or polycythaemia."
    ),

    ReferenceRange(
        name        = "MCV",
        aliases     = ["mcv", "mean corpuscular volume", "mean cell volume"],
        unit        = "fL",
        normal_min  = 80.0,
        normal_max  = 100.0,
        category    = "CBC",
        low_meaning  = "Small red blood cells (microcytic) — often indicates iron deficiency anaemia.",
        high_meaning = "Large red blood cells (macrocytic) — may indicate B12/folate deficiency."
    ),

    ReferenceRange(
        name        = "MCH",
        aliases     = ["mch", "mean corpuscular haemoglobin", "mean cell hemoglobin"],
        unit        = "pg",
        normal_min  = 27.0,
        normal_max  = 33.0,
        category    = "CBC",
        low_meaning  = "Low MCH — red cells carry less haemoglobin than normal (hypochromic).",
        high_meaning = "High MCH — red cells have excess haemoglobin, often seen in macrocytic anaemia."
    ),

    ReferenceRange(
        name        = "MCHC",
        aliases     = ["mchc", "mean corpuscular haemoglobin concentration",
                       "mean cell hemoglobin concentration", "mchk"],
        unit        = "%",
        normal_min  = 31.5,
        normal_max  = 36.0,
        category    = "CBC",
        low_meaning  = "Low MCHC — pale red cells, commonly seen in iron deficiency.",
        high_meaning = "High MCHC — may indicate hereditary spherocytosis. Consult your doctor."
    ),

    ReferenceRange(
        name        = "RDW",
        aliases     = ["rdw", "red cell distribution width", "rdw-cv", "rdw cv", "rdw-sd", "aow"],
        unit        = "%",
        normal_min  = 11.5,
        normal_max  = 14.5,
        category    = "CBC",
        low_meaning  = "Low RDW — uncommon, usually not clinically significant.",
        high_meaning = "High RDW — red cells vary in size (anisocytosis). May indicate mixed anaemia or early nutritional deficiency."
    ),

    ReferenceRange(
        name        = "Total WBC Count",
        aliases     = ["total wbc count", "wbc", "white blood cell count", "total leukocyte count",
                       "tlc", "wbc count", "total wbc", "lqlal muc cqunl", "iqialweagqunl",
                       "leucocyte count", "leukocyte count"],
        unit        = "/cu.mm",
        normal_min  = 4000.0,
        normal_max  = 11000.0,
        critical_low  = 2000.0,
        critical_high = 30000.0,
        category    = "CBC",
        low_meaning  = "Low WBC (leukopenia) — reduced immunity. May indicate viral infection, bone marrow problem, or medication side effect.",
        high_meaning = "High WBC (leukocytosis) — often indicates bacterial infection, inflammation, or stress response."
    ),

    ReferenceRange(
        name        = "Neutrophils",
        aliases     = ["neutrophils", "neutrophil", "neut", "neutropnil", "neubophib",
                       "polymorphs", "pmn"],
        unit        = "%",
        normal_min  = 40.0,
        normal_max  = 75.0,
        category    = "CBC - Differential",
        low_meaning  = "Low neutrophils (neutropenia) — increased risk of bacterial infection.",
        high_meaning = "High neutrophils — typically indicates bacterial infection or inflammation."
    ),

    ReferenceRange(
        name        = "Lymphocytes",
        aliases     = ["lymphocytes", "lymphocyte", "lymph", "lymphocyes"],
        unit        = "%",
        normal_min  = 20.0,
        normal_max  = 45.0,
        category    = "CBC - Differential",
        low_meaning  = "Low lymphocytes — may indicate viral illness, stress, or immunodeficiency.",
        high_meaning = "High lymphocytes — often seen in viral infections like flu or mono."
    ),

    ReferenceRange(
        name        = "Eosinophils",
        aliases     = ["eosinophils", "eosinophil", "eos", "eosiopnis", "eoshophls"],
        unit        = "%",
        normal_min  = 0.0,
        normal_max  = 6.0,
        category    = "CBC - Differential",
        low_meaning  = "Low eosinophils — usually not significant.",
        high_meaning = "High eosinophils (eosinophilia) — may indicate allergic reaction, asthma, or parasitic infection."
    ),

    ReferenceRange(
        name        = "Monocytes",
        aliases     = ["monocytes", "monocyte", "mono", "monocyto", "monocyles"],
        unit        = "%",
        normal_min  = 0.0,
        normal_max  = 10.0,
        category    = "CBC - Differential",
        low_meaning  = "Low monocytes — usually not clinically significant.",
        high_meaning = "High monocytes — may indicate chronic infection, inflammation, or certain blood disorders."
    ),

    ReferenceRange(
        name        = "Basophils",
        aliases     = ["basophils", "basophil", "baso", "basqphils"],
        unit        = "%",
        normal_min  = 0.0,
        normal_max  = 1.0,
        category    = "CBC - Differential",
        low_meaning  = "Low basophils — usually not significant.",
        high_meaning = "High basophils — may indicate allergic reaction or certain blood disorders."
    ),

    ReferenceRange(
        name        = "Platelet Count",
        aliases     = ["platelet count", "platelets", "plt", "thrombocyte count",
                       "platelet", "flatelet counl", "platelei count"],
        unit        = "/cu.mm",
        normal_min  = 150000.0,
        normal_max  = 450000.0,
        critical_low  = 50000.0,
        critical_high = 1000000.0,
        category    = "CBC",
        low_meaning  = "Low platelet count (thrombocytopenia) — increased risk of bleeding. Below 50,000 is a medical concern.",
        high_meaning = "High platelet count (thrombocytosis) — may indicate infection, inflammation, or iron deficiency."
    ),

    # ── Blood Sugar ───────────────────────────────────────────────────────────

    ReferenceRange(
        name        = "Fasting Blood Sugar",
        aliases     = ["fasting blood sugar", "fbs", "fasting glucose", "blood glucose fasting",
                       "fasting blood glucose", "fbg"],
        unit        = "mg/dL",
        normal_min  = 70.0,
        normal_max  = 100.0,
        critical_low  = 50.0,
        critical_high = 400.0,
        category    = "Blood Sugar",
        low_meaning  = "Low blood sugar (hypoglycaemia) — can cause dizziness, fainting. Eat something immediately if symptomatic.",
        high_meaning = "High fasting glucose — 100–125 indicates pre-diabetes; above 126 may indicate diabetes. Follow up with HbA1c test."
    ),

    ReferenceRange(
        name        = "Post-Prandial Blood Sugar",
        aliases     = ["post prandial blood sugar", "ppbs", "pp blood sugar",
                       "post prandial glucose", "2hr pp glucose", "pp glucose"],
        unit        = "mg/dL",
        normal_min  = 70.0,
        normal_max  = 140.0,
        critical_high = 500.0,
        category    = "Blood Sugar",
        low_meaning  = "Low post-meal glucose — may indicate reactive hypoglycaemia.",
        high_meaning = "High post-meal glucose — 140–199 indicates pre-diabetes; above 200 may indicate diabetes."
    ),

    ReferenceRange(
        name        = "HbA1c",
        aliases     = ["hba1c", "hb a1c", "glycated haemoglobin", "glycosylated hemoglobin",
                       "a1c", "gly hb"],
        unit        = "%",
        normal_min  = 4.0,
        normal_max  = 5.6,
        category    = "Blood Sugar",
        low_meaning  = "Low HbA1c — uncommon, may indicate haemolytic anaemia.",
        high_meaning = "5.7–6.4% indicates pre-diabetes; 6.5% and above indicates diabetes. Reflects average blood sugar over 3 months."
    ),

    # ── Liver Function Tests (LFT) ────────────────────────────────────────────

    ReferenceRange(
        name        = "SGOT",
        aliases     = ["sgot", "ast", "aspartate aminotransferase", "aspartate transaminase"],
        unit        = "U/L",
        normal_min  = 0.0,
        normal_max  = 40.0,
        critical_high = 200.0,
        category    = "LFT",
        low_meaning  = "",
        high_meaning = "Elevated SGOT — may indicate liver damage, heart attack, or muscle injury. Confirm with SGPT."
    ),

    ReferenceRange(
        name        = "SGPT",
        aliases     = ["sgpt", "alt", "alanine aminotransferase", "alanine transaminase"],
        unit        = "U/L",
        normal_min  = 0.0,
        normal_max  = 40.0,
        critical_high = 200.0,
        category    = "LFT",
        low_meaning  = "",
        high_meaning = "Elevated SGPT — more specific to liver damage than SGOT. May indicate hepatitis, fatty liver, or alcohol use."
    ),

    ReferenceRange(
        name        = "Total Bilirubin",
        aliases     = ["total bilirubin", "bilirubin total", "t. bilirubin", "tbil"],
        unit        = "mg/dL",
        normal_min  = 0.2,
        normal_max  = 1.2,
        critical_high = 10.0,
        category    = "LFT",
        low_meaning  = "",
        high_meaning = "High bilirubin — may cause jaundice. Can indicate liver disease, bile duct obstruction, or haemolysis."
    ),

    ReferenceRange(
        name        = "Alkaline Phosphatase",
        aliases     = ["alkaline phosphatase", "alp", "alk phos", "alkphos"],
        unit        = "U/L",
        normal_min  = 44.0,
        normal_max  = 147.0,
        category    = "LFT",
        low_meaning  = "Low ALP — may indicate hypothyroidism or pernicious anaemia.",
        high_meaning = "High ALP — may indicate liver disease, bile duct obstruction, or bone disorders."
    ),

    # ── Kidney Function Tests (KFT) ───────────────────────────────────────────

    ReferenceRange(
        name        = "Serum Creatinine",
        aliases     = ["serum creatinine", "creatinine", "s. creatinine", "creat"],
        unit        = "mg/dL",
        normal_min  = 0.6,
        normal_max  = 1.2,
        male_min    = 0.7,
        male_max    = 1.2,
        female_min  = 0.5,
        female_max  = 1.0,
        critical_high = 10.0,
        category    = "KFT",
        low_meaning  = "Low creatinine — may indicate low muscle mass, malnutrition.",
        high_meaning = "High creatinine — may indicate impaired kidney function. Follow up with eGFR and urine test."
    ),

    ReferenceRange(
        name        = "Blood Urea",
        aliases     = ["blood urea", "urea", "bun", "blood urea nitrogen", "serum urea"],
        unit        = "mg/dL",
        normal_min  = 15.0,
        normal_max  = 45.0,
        critical_high = 100.0,
        category    = "KFT",
        low_meaning  = "Low urea — may indicate liver disease or low protein diet.",
        high_meaning = "High urea — may indicate kidney dysfunction, dehydration, or high protein intake."
    ),

    ReferenceRange(
        name        = "Serum Uric Acid",
        aliases     = ["serum uric acid", "uric acid", "s. uric acid"],
        unit        = "mg/dL",
        normal_min  = 2.4,
        normal_max  = 7.0,
        male_min    = 3.4,
        male_max    = 7.0,
        female_min  = 2.4,
        female_max  = 5.7,
        category    = "KFT",
        low_meaning  = "Low uric acid — may indicate certain medications or rare conditions.",
        high_meaning = "High uric acid (hyperuricaemia) — may indicate gout risk, kidney stones, or kidney disease."
    ),

    # ── Lipid Profile ─────────────────────────────────────────────────────────

    ReferenceRange(
        name        = "Total Cholesterol",
        aliases     = ["total cholesterol", "cholesterol", "serum cholesterol", "t. cholesterol"],
        unit        = "mg/dL",
        normal_min  = 0.0,
        normal_max  = 200.0,
        category    = "Lipid Profile",
        low_meaning  = "",
        high_meaning = "200–239 is borderline high; 240+ is high. Increases cardiovascular disease risk. Lifestyle changes advised."
    ),

    ReferenceRange(
        name        = "HDL Cholesterol",
        aliases     = ["hdl cholesterol", "hdl", "hdl-c", "good cholesterol"],
        unit        = "mg/dL",
        normal_min  = 40.0,
        normal_max  = 999.0,
        male_min    = 40.0,
        female_min  = 50.0,
        category    = "Lipid Profile",
        low_meaning  = "Low HDL (good cholesterol) — increases risk of heart disease. Exercise and dietary changes can help.",
        high_meaning = ""
    ),

    ReferenceRange(
        name        = "LDL Cholesterol",
        aliases     = ["ldl cholesterol", "ldl", "ldl-c", "bad cholesterol"],
        unit        = "mg/dL",
        normal_min  = 0.0,
        normal_max  = 100.0,
        category    = "Lipid Profile",
        low_meaning  = "",
        high_meaning = "100–129 is near optimal; 130–159 borderline high; 160+ is high. Major risk factor for heart disease."
    ),

    ReferenceRange(
        name        = "Triglycerides",
        aliases     = ["triglycerides", "tg", "triglyceride", "serum triglycerides"],
        unit        = "mg/dL",
        normal_min  = 0.0,
        normal_max  = 150.0,
        category    = "Lipid Profile",
        low_meaning  = "",
        high_meaning = "150–199 borderline high; 200–499 high; 500+ very high. Linked to heart disease and pancreatitis risk."
    ),

    # ── Thyroid Function ──────────────────────────────────────────────────────

    ReferenceRange(
        name        = "TSH",
        aliases     = ["tsh", "thyroid stimulating hormone", "thyrotropin", "t.s.h"],
        unit        = "µIU/mL",
        normal_min  = 0.4,
        normal_max  = 4.0,
        critical_low  = 0.01,
        critical_high = 100.0,
        category    = "Thyroid",
        low_meaning  = "Low TSH — may indicate hyperthyroidism (overactive thyroid). Symptoms: rapid heartbeat, weight loss, anxiety.",
        high_meaning = "High TSH — may indicate hypothyroidism (underactive thyroid). Symptoms: fatigue, weight gain, cold intolerance."
    ),

    ReferenceRange(
        name        = "T3",
        aliases     = ["t3", "triiodothyronine", "total t3", "serum t3"],
        unit        = "ng/dL",
        normal_min  = 80.0,
        normal_max  = 200.0,
        category    = "Thyroid",
        low_meaning  = "Low T3 — may indicate hypothyroidism or severe illness.",
        high_meaning = "High T3 — may indicate hyperthyroidism."
    ),

    ReferenceRange(
        name        = "T4",
        aliases     = ["t4", "thyroxine", "total t4", "serum t4"],
        unit        = "µg/dL",
        normal_min  = 5.0,
        normal_max  = 12.0,
        category    = "Thyroid",
        low_meaning  = "Low T4 — consistent with hypothyroidism.",
        high_meaning = "High T4 — consistent with hyperthyroidism."
    ),
]


# ── Lookup helpers ────────────────────────────────────────────────────────────

def _build_alias_map() -> dict[str, ReferenceRange]:
    """Build a flat alias → ReferenceRange lookup map."""
    alias_map = {}
    for ref in REFERENCE_RANGES:
        # Add canonical name
        alias_map[ref.name.lower().strip()] = ref
        # Add all aliases
        for alias in ref.aliases:
            alias_map[alias.lower().strip()] = ref
    return alias_map


# Build once at import time
_ALIAS_MAP = _build_alias_map()


def lookup(test_name: str) -> Optional[ReferenceRange]:
    """
    Look up a test by name or alias.
    Case-insensitive. Returns None if not found.

    Args:
        test_name : raw test name from OCR (may be noisy)

    Returns:
        ReferenceRange or None
    """
    return _ALIAS_MAP.get(test_name.lower().strip())


def flag_value(
    test_name : str,
    value     : float,
    gender    : str = "unknown"      # "male", "female", "unknown"
) -> Optional[FlagResult]:
    """
    Flag a test value as NORMAL, LOW, HIGH, CRITICAL LOW, or CRITICAL HIGH.

    Args:
        test_name : name of the test (will be looked up in alias map)
        value     : numeric test result
        gender    : patient gender for gender-specific ranges

    Returns:
        FlagResult or None if test not found in database
    """
    ref = lookup(test_name)
    if ref is None:
        return None

    # Choose gender-specific range if available
    if gender == "male" and ref.male_min is not None:
        lo, hi = ref.male_min, ref.male_max
    elif gender == "female" and ref.female_min is not None:
        lo, hi = ref.female_min, ref.female_max
    else:
        lo, hi = ref.normal_min, ref.normal_max

    # Determine flag
    if ref.critical_low is not None and value < ref.critical_low:
        flag = "CRITICAL LOW"
    elif ref.critical_high is not None and value > ref.critical_high:
        flag = "CRITICAL HIGH"
    elif value < lo:
        flag = "LOW"
    elif value > hi:
        flag = "HIGH"
    else:
        flag = "NORMAL"

    return FlagResult(
        test_name    = ref.name,
        value        = value,
        unit         = ref.unit,
        flag         = flag,
        ref_min      = lo,
        ref_max      = hi,
        low_meaning  = ref.low_meaning,
        high_meaning = ref.high_meaning,
        category     = ref.category
    )


def get_all_categories() -> list[str]:
    """Return all unique test categories."""
    return list(dict.fromkeys(r.category for r in REFERENCE_RANGES))


def get_tests_by_category(category: str) -> list[ReferenceRange]:
    """Return all tests in a given category."""
    return [r for r in REFERENCE_RANGES if r.category == category]


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Reference Range Lookup Test ===\n")

    tests = [
        ("Haemoglobin",     9.2,  "male"),
        ("haemoplabin",     15.0, "male"),    # OCR typo alias
        ("Total WBC Count", 5500, "unknown"),
        ("Platelet Count",  1550000, "unknown"),
        ("MCHC",            41.67, "unknown"),
        ("MCV",             72.0, "unknown"),
        ("Fasting Blood Sugar", 132, "unknown"),
        ("TSH",             6.5, "unknown"),
    ]

    for name, val, gender in tests:
        result = flag_value(name, val, gender)
        if result:
            emoji = {"NORMAL": "✓", "LOW": "▼", "HIGH": "▲",
                     "CRITICAL LOW": "🚨", "CRITICAL HIGH": "🚨"}.get(result.flag, "?")
            print(f"{emoji} {result.test_name:<25} {val:>10}  [{result.flag}]")
            print(f"   Range: {result.ref_min} – {result.ref_max} {result.unit}")
            if result.flag not in ("NORMAL",) and result.flag.startswith("LOW"):
                print(f"   Note: {result.low_meaning[:80]}")
            elif result.flag not in ("NORMAL",):
                print(f"   Note: {result.high_meaning[:80]}")
            print()
        else:
            print(f"? {name:<25} → not found in database\n")