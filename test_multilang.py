"""
test_multilang.py
Quick test for multi-language summariser.
Run: python test_multilang.py
"""

import sys
import json

sys.path.insert(0, ".")

from src.llm.summariser import summarise

report = json.load(open("data/processed/report_structured.json"))

print("=" * 50)
print("Testing HINDI output...")
print("=" * 50)
result_hi = summarise(report, language="hindi")
print("Summary:", result_hi.patient_summary)
print("Recommendations:")
for r in result_hi.recommendations:
    print(" -", r)

print()
print("=" * 50)
print("Testing GUJARATI output...")
print("=" * 50)
result_gu = summarise(report, language="gujarati")
print("Summary:", result_gu.patient_summary)
print("Recommendations:")
for r in result_gu.recommendations:
    print(" -", r)
