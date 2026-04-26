"""
src/llm/summariser.py
---------------------
Generates plain-English patient-friendly summaries of lab reports
using a local Llama 3.2 model via Ollama.

Input  : structured report dict (output of src/nlp/ner.py)
Output : SummaryResult with patient_summary, abnormal_findings,
         recommendations, and urgent_flag

The LLM receives only the structured JSON — never raw OCR text.
This makes the output reliable and grounded in verified values.
"""

import json
import sys
from pathlib import Path
from dataclasses import dataclass, field

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from langchain_ollama import OllamaLLM
except ImportError:
    raise ImportError("Run: pip install langchain-ollama")


# ── Data structure ────────────────────────────────────────────────────────────


@dataclass
class SummaryResult:
    """Final output of the MediScan pipeline."""

    patient_name: str = "Unknown"
    report_date: str = "Unknown"
    patient_summary: str = ""  # plain English overview (2-3 sentences)
    abnormal_findings: list = field(default_factory=list)  # per-test plain explanations
    normal_summary: str = ""  # one-liner on what's fine
    recommendations: list = field(default_factory=list)  # action items
    urgent_flag: bool = False
    urgent_message: str = ""
    total_tests: int = 0
    abnormal_count: int = 0


# ── Prompt builder ────────────────────────────────────────────────────────────


def build_prompt(report: dict, language: str = "english") -> str:
    """
    Build the LLM prompt from structured report dict.

    Design principles:
    - Give the LLM only clean structured data, not raw OCR
    - Ask for JSON output so we can parse it reliably
    - Keep medical language simple (8th grade reading level)
    - Never ask it to diagnose — only explain what values mean
    """
    patient = report["patient"]
    stats = report["summary_stats"]

    # Build abnormal tests section
    abnormal_tests = [t for t in report["tests"] if t["flag"] != "NORMAL"]
    normal_tests = [t for t in report["tests"] if t["flag"] == "NORMAL"]

    abnormal_str = ""
    for t in abnormal_tests:
        abnormal_str += (
            f"  - {t['name']}: {t['value']} {t['unit']} "
            f"[{t['flag']}] (normal: {t['ref_min']}–{t['ref_max']})\n"
        )

    normal_str = ", ".join(
        f"{t['name']} ({t['value']} {t['unit']})" for t in normal_tests
    )

    prompt = f"""You are a helpful medical report assistant. Your job is to explain lab results
in simple, clear English that a patient with no medical background can understand.

LANGUAGE INSTRUCTION:
Respond ENTIRELY in {language.upper()}. Every word of your response must be in {language}. 
If language is 'hindi', use Devanagari script. If 'gujarati', use Gujarati script.
The JSON keys must remain in English. Only the values should be translated.

IMPORTANT RULES:
- Do NOT diagnose the patient
- Do NOT use complex medical jargon without explaining it
- Be reassuring but honest about abnormal values
- Keep language simple — explain like you would to a family member
- Always recommend consulting a doctor for abnormal values
- Respond ONLY with valid JSON, no extra text, no markdown, no code blocks



PATIENT INFORMATION:
- Name: {patient['name']}
- Gender: {patient['gender']}
- Age: {patient['age']}
- Test Date: {patient['date']}
- Lab: {patient['lab_name']}

TEST SUMMARY:
- Total tests: {stats['total']}
- Normal: {stats['normal']}
- Low: {stats['low']}
- High: {stats['high']}
- Critical: {stats['critical']}

ABNORMAL RESULTS:
{abnormal_str if abnormal_str else "  None — all values normal"}

NORMAL RESULTS:
{normal_str if normal_str else "None"}

Generate a JSON response with EXACTLY this structure:
{{
  "patient_summary": "2-3 sentence plain English overview of the overall report",
  "abnormal_findings": [
    {{
      "test": "test name",
      "value": "value with unit",
      "flag": "LOW/HIGH/CRITICAL HIGH/CRITICAL LOW",
      "plain_explanation": "1-2 sentence simple explanation of what this means for the patient",
      "action": "what the patient should do about this specific finding"
    }}
  ],
  "normal_summary": "one sentence mentioning what is looking good",
  "recommendations": [
    "specific actionable recommendation 1",
    "specific actionable recommendation 2"
  ],
  "urgent_flag": true or false,
  "urgent_message": "if urgent_flag is true, a clear message about what needs immediate attention, else empty string"
}}"""

    return prompt


# ── LLM caller ────────────────────────────────────────────────────────────────


def get_llm(model: str = "llama3.2", temperature: float = 0.1) -> OllamaLLM:
    """
    Get Ollama LLM instance.
    temperature=0.1 keeps responses consistent and factual.
    Low temperature is important for medical summaries.
    """
    return OllamaLLM(model=model, temperature=temperature)


def call_llm(prompt: str, model: str = "llama3.2") -> str:
    """Call local Ollama LLM and return raw response string."""
    llm = get_llm(model=model)
    print("  Generating summary with Llama 3.2...")
    response = llm.invoke(prompt)
    return response


def parse_llm_response(raw: str, report: dict) -> SummaryResult:
    """
    Parse LLM JSON response into SummaryResult.
    Falls back gracefully if JSON is malformed.
    """
    patient = report["patient"]
    stats = report["summary_stats"]

    result = SummaryResult(
        patient_name=patient["name"],
        report_date=patient["date"],
        total_tests=stats["total"],
        abnormal_count=stats["low"] + stats["high"] + stats["critical"],
    )

    # Strip markdown fences if model added them
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = (
            "\n".join(lines[1:-1])
            if lines[-1].strip() == "```"
            else "\n".join(lines[1:])
        )
    raw = raw.strip()

    try:
        parsed = json.loads(raw)

        result.patient_summary = parsed.get("patient_summary", "")
        result.abnormal_findings = parsed.get("abnormal_findings", [])
        result.normal_summary = parsed.get("normal_summary", "")
        result.recommendations = parsed.get("recommendations", [])
        result.urgent_flag = parsed.get("urgent_flag", False)
        result.urgent_message = parsed.get("urgent_message", "")

    except json.JSONDecodeError as e:
        # Fallback — extract what we can
        print(f"  ⚠ JSON parse failed ({e}) — using fallback summary")
        result.patient_summary = (
            f"Your report from {patient['date']} shows {stats['total']} tests. "
            f"{stats['normal']} are normal and {stats['low'] + stats['high'] + stats['critical']} need attention. "
            f"Please consult your doctor for a detailed explanation."
        )
        result.recommendations = [
            "Please consult your doctor to discuss these results."
        ]
        result.urgent_flag = stats["critical"] > 0

    return result


# ── Main summariser ───────────────────────────────────────────────────────────


def summarise(
    report: dict, model: str = "llama3.2", language: str = "english"
) -> SummaryResult:
    """
    Generate plain-English summary from structured report dict.

    Args:
        report : structured dict from src/nlp/ner.py
        model  : Ollama model name (default: llama3.2)

    Returns:
        SummaryResult with all summary fields populated
    """
    prompt = build_prompt(report, language=language)
    raw = call_llm(prompt, model=model)
    result = parse_llm_response(raw, report)
    return result


# ── Pretty printer ────────────────────────────────────────────────────────────


def print_summary(result: SummaryResult) -> None:
    """Print the final patient-friendly summary."""

    print("\n" + "=" * 65)
    print("  MEDISCAN — YOUR REPORT EXPLAINED IN PLAIN ENGLISH")
    print("=" * 65)
    print(f"  Patient : {result.patient_name}   |   Date: {result.report_date}")
    print(
        f"  Tests   : {result.total_tests} total  |  {result.abnormal_count} need attention"
    )
    print("=" * 65)

    if result.urgent_flag:
        print(f"\n🚨 URGENT: {result.urgent_message}\n")

    print(f"\n📋 OVERVIEW\n{result.patient_summary}")

    if result.abnormal_findings:
        print(f"\n⚠️  FINDINGS THAT NEED ATTENTION")
        print("─" * 65)
        for i, finding in enumerate(result.abnormal_findings, 1):
            flag_emoji = {
                "LOW": "▼",
                "HIGH": "▲",
                "CRITICAL LOW": "🚨",
                "CRITICAL HIGH": "🚨",
            }.get(finding.get("flag", ""), "•")

            print(
                f"\n{i}. {flag_emoji} {finding.get('test', '')} — {finding.get('value', '')}"
            )
            print(f"   {finding.get('plain_explanation', '')}")
            if finding.get("action"):
                print(f"   👉 {finding.get('action', '')}")

    if result.normal_summary:
        print(f"\n✅ WHAT'S LOOKING GOOD\n{result.normal_summary}")

    if result.recommendations:
        print(f"\n📌 RECOMMENDED NEXT STEPS")
        print("─" * 65)
        for i, rec in enumerate(result.recommendations, 1):
            print(f"  {i}. {rec}")

    print("\n" + "=" * 65)
    print("  ⚕ This summary is for informational purposes only.")
    print("  Always consult a qualified doctor for medical advice.")
    print("=" * 65)


# ── Save outputs ──────────────────────────────────────────────────────────────


def save_summary(
    result: SummaryResult, output_dir: str | Path = "data/processed"
) -> dict:
    """
    Save summary as JSON and return the dict.
    This JSON is what the Streamlit app will display.
    """
    from dataclasses import asdict

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_dict = asdict(result)
    out_path = output_dir / "report_summary.json"

    with open(out_path, "w") as f:
        json.dump(summary_dict, f, indent=2)

    print(f"\n  Summary saved → {out_path}")
    return summary_dict


# ── Full pipeline convenience ─────────────────────────────────────────────────


def process_report_full(
    image_path: str | Path, gpu: bool = True, model: str = "llama3.2", save: bool = True
) -> SummaryResult:
    """
    Complete end-to-end pipeline:
    Image → OCR → NLP → LLM Summary

    Args:
        image_path : path to scanned lab report image
        gpu        : use GPU for OCR
        model      : Ollama model name
        save       : save JSON outputs to data/processed/

    Returns:
        SummaryResult
    """
    from src.nlp.ner import process_image

    # Phase 1 + 2: OCR + NLP
    report = process_image(image_path, gpu=gpu)

    if save:
        out = Path("data/processed/report_structured.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Structured JSON saved → {out}")

    # Phase 3: LLM Summary
    result = summarise(report, model=model)

    if save:
        save_summary(result)

    return result


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    if len(sys.argv) >= 2:
        # Run full pipeline on real image
        result = process_report_full(sys.argv[1], gpu=True)
    else:
        # Test with known structured JSON
        sample_report = {
            "patient": {
                "name": "Ketan Chavan",
                "gender": "male",
                "age": "29 Years",
                "date": "12-Aug-2011",
                "lab_name": "Crystal Data Inc.",
            },
            "tests": [
                {
                    "name": "Haemoglobin",
                    "value": 15.0,
                    "unit": "g/dL",
                    "flag": "NORMAL",
                    "ref_min": 13.5,
                    "ref_max": 17.5,
                    "category": "CBC",
                    "meaning": "",
                },
                {
                    "name": "RBC Count",
                    "value": 5.0,
                    "unit": "million/µL",
                    "flag": "NORMAL",
                    "ref_min": 4.5,
                    "ref_max": 6.1,
                    "category": "CBC",
                    "meaning": "",
                },
                {
                    "name": "PCV",
                    "value": 36.0,
                    "unit": "%",
                    "flag": "LOW",
                    "ref_min": 40.0,
                    "ref_max": 52.0,
                    "category": "CBC",
                    "meaning": "Low haematocrit — consistent with anaemia.",
                },
                {
                    "name": "MCV",
                    "value": 72.0,
                    "unit": "fL",
                    "flag": "LOW",
                    "ref_min": 80.0,
                    "ref_max": 100.0,
                    "category": "CBC",
                    "meaning": "Small red blood cells — often indicates iron deficiency anaemia.",
                },
                {
                    "name": "MCH",
                    "value": 30.0,
                    "unit": "pg",
                    "flag": "NORMAL",
                    "ref_min": 27.0,
                    "ref_max": 33.0,
                    "category": "CBC",
                    "meaning": "",
                },
                {
                    "name": "MCHC",
                    "value": 41.67,
                    "unit": "%",
                    "flag": "HIGH",
                    "ref_min": 31.5,
                    "ref_max": 36.0,
                    "category": "CBC",
                    "meaning": "High MCHC — may indicate hereditary spherocytosis.",
                },
                {
                    "name": "RDW",
                    "value": 10.0,
                    "unit": "%",
                    "flag": "LOW",
                    "ref_min": 11.5,
                    "ref_max": 14.5,
                    "category": "CBC",
                    "meaning": "Low RDW — uncommon, usually not clinically significant.",
                },
                {
                    "name": "Total WBC Count",
                    "value": 5500.0,
                    "unit": "/cu.mm",
                    "flag": "NORMAL",
                    "ref_min": 4000.0,
                    "ref_max": 11000.0,
                    "category": "CBC",
                    "meaning": "",
                },
                {
                    "name": "Platelet Count",
                    "value": 1550000.0,
                    "unit": "/cu.mm",
                    "flag": "CRITICAL HIGH",
                    "ref_min": 150000.0,
                    "ref_max": 450000.0,
                    "category": "CBC",
                    "meaning": "High platelet count — may indicate infection, inflammation, or iron deficiency.",
                },
                {
                    "name": "Neutrophils",
                    "value": 60.0,
                    "unit": "%",
                    "flag": "NORMAL",
                    "ref_min": 40.0,
                    "ref_max": 75.0,
                    "category": "CBC - Differential",
                    "meaning": "",
                },
                {
                    "name": "Lymphocytes",
                    "value": 30.0,
                    "unit": "%",
                    "flag": "NORMAL",
                    "ref_min": 20.0,
                    "ref_max": 45.0,
                    "category": "CBC - Differential",
                    "meaning": "",
                },
                {
                    "name": "Eosinophils",
                    "value": 5.0,
                    "unit": "%",
                    "flag": "NORMAL",
                    "ref_min": 0.0,
                    "ref_max": 6.0,
                    "category": "CBC - Differential",
                    "meaning": "",
                },
                {
                    "name": "Monocytes",
                    "value": 5.0,
                    "unit": "%",
                    "flag": "NORMAL",
                    "ref_min": 0.0,
                    "ref_max": 10.0,
                    "category": "CBC - Differential",
                    "meaning": "",
                },
                {
                    "name": "Basophils",
                    "value": 0.0,
                    "unit": "%",
                    "flag": "NORMAL",
                    "ref_min": 0.0,
                    "ref_max": 1.0,
                    "category": "CBC - Differential",
                    "meaning": "",
                },
            ],
            "summary_stats": {
                "total": 14,
                "normal": 9,
                "low": 3,
                "high": 1,
                "critical": 1,
            },
            "categories_found": ["CBC", "CBC - Differential"],
            "has_critical": True,
        }

        print("Testing LLM summariser with sample report...\n")
        result = summarise(sample_report)

    print_summary(result)
    save_summary(result)
