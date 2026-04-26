"""
src/api/schemas.py
------------------
Pydantic models for MediScan REST API.
Defines all request and response shapes.
"""

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ── Enums ─────────────────────────────────────────────────────────────────────


class FlagEnum(str, Enum):
    NORMAL = "NORMAL"
    LOW = "LOW"
    HIGH = "HIGH"
    CRITICAL_LOW = "CRITICAL LOW"
    CRITICAL_HIGH = "CRITICAL HIGH"
    UNKNOWN = "UNKNOWN"


class GenderEnum(str, Enum):
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


# ── Sub-models ────────────────────────────────────────────────────────────────


class PatientOut(BaseModel):
    name: str = Field(..., example="Ketan Chavan")
    gender: str = Field(..., example="male")
    age: str = Field(..., example="29 Years")
    date: str = Field(..., example="12-Aug-2011")
    lab_name: str = Field(..., example="Crystal Data Inc.")


class TestResultOut(BaseModel):
    name: str = Field(..., example="Haemoglobin")
    value: float = Field(..., example=15.0)
    unit: str = Field(..., example="g/dL")
    flag: str = Field(..., example="NORMAL")
    ref_min: Optional[float] = Field(None, example=13.5)
    ref_max: Optional[float] = Field(None, example=17.5)
    category: str = Field(..., example="CBC")
    meaning: str = Field("", example="")


class SummaryStatsOut(BaseModel):
    total: int = Field(..., example=14)
    normal: int = Field(..., example=9)
    low: int = Field(..., example=3)
    high: int = Field(..., example=1)
    critical: int = Field(..., example=1)


class AbnormalFindingOut(BaseModel):
    test: str = Field(..., example="Platelet Count")
    value: str = Field(..., example="1550000.0 /cu.mm")
    flag: str = Field(..., example="CRITICAL HIGH")
    plain_explanation: str = Field(
        ..., example="Your platelet count is much higher than normal..."
    )
    action: str = Field(..., example="Seek immediate medical attention.")


# ── Main response models ──────────────────────────────────────────────────────


class StructuredReportOut(BaseModel):
    """
    Structured report — output of OCR + NLP pipeline.
    Contains raw extracted test values with flags.
    """

    patient: PatientOut
    tests: list[TestResultOut]
    summary_stats: SummaryStatsOut
    categories_found: list[str]
    has_critical: bool
    ocr_confidence: float = Field(..., example=0.578)


class SummaryOut(BaseModel):
    """
    AI summary — output of LLM summariser.
    Plain-English patient-friendly explanation.
    """

    patient_name: str
    report_date: str
    patient_summary: str
    abnormal_findings: list[AbnormalFindingOut]
    normal_summary: str
    recommendations: list[str]
    urgent_flag: bool
    urgent_message: str
    total_tests: int
    abnormal_count: int


class AnalyseResponse(BaseModel):
    """
    Full response from POST /analyse.
    Combines structured report + AI summary.
    """

    success: bool = True
    message: str = "Analysis complete"
    structured_report: StructuredReportOut
    ai_summary: SummaryOut
    processing_time_s: float = Field(..., example=12.4)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"
    ollama_up: bool = False
    gpu_available: bool = False


class ErrorResponse(BaseModel):
    success: bool = False
    error: str
    detail: Optional[str] = None
