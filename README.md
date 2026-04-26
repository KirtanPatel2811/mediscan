<div align="center">

<img src="https://img.shields.io/badge/MediScan-AI%20Medical%20Report%20Analyser-4FC3F7?style=for-the-badge&logoColor=white" alt="MediScan"/>

<br><br>

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Llama](https://img.shields.io/badge/Llama_3.2-Local_LLM-7C3AED?style=flat-square)
![EasyOCR](https://img.shields.io/badge/EasyOCR-GPU_Accelerated-00C49A?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)
![CI](https://github.com/KirtanPatel2811/mediscan/actions/workflows/ci.yml/badge.svg)

<h1>🩺 MediScan</h1>
<h3>AI-Powered Medical Report Analyser</h3>

**Upload any scanned lab report → get a plain-English AI summary with normal/abnormal flags**

*Runs 100% locally · No API keys required · Patient data never leaves your machine*

<br>

[🚀 Quick Start](#-quick-start) · [📖 Architecture](#-architecture) · [🔌 API Reference](#-api-reference) · [⭐ Star this repo](https://github.com/KirtanPatel2811/mediscan)

</div>

---

## 📸 Screenshots

<div align="center">

| Upload & Analyse | Summary Tab | All Results |
|:---:|:---:|:---:|
| ![upload](data/samples/demo_upload.png) | ![summary](data/samples/demo_summary.png) | ![results](data/samples/demo_results.png) |

| Export Tab | Generated PDF | REST API Swagger |
|:---:|:---:|:---:|
| ![export](data/samples/demo_export.png) | ![pdf](data/samples/demo_pdf.png) | ![api](data/samples/demo_api.png) |

</div>

> 📌 Replace the image paths above with real screenshots from your running app

---

## 🧠 What It Does

MediScan takes **any scanned or digital lab report** and runs it through a 3-phase AI pipeline:

```
📄 Scanned Report (JPG / PNG / PDF)
        │
        ▼
🔍 Phase 1 — OCR
        EasyOCR + OpenCV adaptive preprocessing
        Clean reports  → light CLAHE enhancement only
        Noisy scans    → denoise + deskew + binarize
        │
        ▼
🧬 Phase 2 — NLP Extraction
        Sliding window parser (handles EasyOCR multi-line output)
        OCR error correction  →  ssoo=5500, haemoplabin=Haemoglobin
        30+ test reference range database with gender-specific ranges
        Normal / Low / High / Critical flagging
        │
        ▼
🤖 Phase 3 — LLM Summary
        Llama 3.2 (3B) via Ollama — runs on your GPU
        Plain-English patient-friendly explanation
        English · हिन्दी · ગુજરાતી
        │
        ▼
🖥️  Streamlit Web App  +  FastAPI REST API  +  PDF Report
```

---

## ✨ Features

- **🔍 Smart OCR** — GPU-accelerated EasyOCR with quality-adaptive preprocessing. Detects clean digital scans vs noisy physical scans and applies the appropriate pipeline
- **🧬 Intelligent NLP** — Sliding window parser handles multi-line OCR output. Fuzzy matching catches OCR typos. Reference range database covers 30+ tests with gender-specific ranges
- **🤖 Local LLM** — Llama 3.2 3B runs entirely on your GPU via Ollama. No API key, no data leaves your machine, no cost
- **🌐 Multi-language** — Summaries available in English, Hindi (हिन्दी), and Gujarati (ગુજરાતી)
- **⚡ REST API** — FastAPI backend with `/analyse`, `/ocr`, `/nlp`, `/health` endpoints and auto-generated Swagger UI at `/docs`
- **📄 PDF Export** — Clean patient-friendly PDF with colour-coded results, AI summary, and actionable recommendations
- **🚨 Critical Alerts** — Urgent banner instantly flags critically abnormal values
- **🔒 Privacy First** — 100% local processing, no external API calls, no data logging

---

## 🔬 Supported Tests

| Category | Tests |
|---|---|
| **CBC** | Haemoglobin, RBC Count, PCV, MCV, MCH, MCHC, RDW, Total WBC Count, Platelet Count |
| **CBC Differential** | Neutrophils, Lymphocytes, Eosinophils, Monocytes, Basophils |
| **Blood Sugar** | Fasting Blood Sugar, Post-Prandial Blood Sugar, HbA1c |
| **Liver (LFT)** | SGOT, SGPT, Total Bilirubin, Alkaline Phosphatase |
| **Kidney (KFT)** | Serum Creatinine, Blood Urea, Serum Uric Acid |
| **Lipid Profile** | Total Cholesterol, HDL Cholesterol, LDL Cholesterol, Triglycerides |
| **Thyroid** | TSH, T3, T4 |

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.10 | Via Miniconda recommended |
| [Ollama](https://ollama.com/download) | For local LLM — free |
| NVIDIA GPU | Optional — runs on CPU too, slower |

### 1. Clone & setup environment

```bash
git clone https://github.com/KirtanPatel2811/mediscan.git
cd mediscan

conda create -n mediscan python=3.10 -y
conda activate mediscan
conda install -c conda-forge poppler -y
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### 3. Pull the LLM

```bash
ollama pull llama3.2
```

### 4. Run the web app

```bash
streamlit run src/app/streamlit_app.py
```

Open **http://localhost:8501** — upload any lab report and click Analyse.

### 5. (Optional) Run the REST API

```bash
uvicorn src.api.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 🏗️ Architecture

```
mediscan/
│
├── src/
│   ├── ocr/
│   │   ├── preprocess.py        # Smart adaptive preprocessing
│   │   ├── extractor.py         # EasyOCR GPU extraction + confidence scoring
│   │   └── pdf_loader.py        # PDF → image → OCR pipeline
│   │
│   ├── nlp/
│   │   ├── parser.py            # Sliding window parser + OCR error correction
│   │   ├── reference_ranges.py  # 30+ test reference range database
│   │   └── ner.py               # Full NLP pipeline + patient info extraction
│   │
│   ├── llm/
│   │   ├── summariser.py        # Llama 3.2 multilingual summariser
│   │   └── pdf_generator.py     # ReportLab PDF generator
│   │
│   ├── app/
│   │   └── streamlit_app.py     # Streamlit web UI
│   │
│   └── api/
│       ├── main.py              # FastAPI REST API
│       └── schemas.py           # Pydantic models
│
├── data/samples/                # Demo lab reports
├── notebooks/                   # Exploration notebooks
├── tests/                       # Pytest unit tests
└── .github/workflows/ci.yml     # GitHub Actions CI
```

---

## 🔌 API Reference

### `GET /health`
```json
{
  "status": "ok",
  "version": "1.0.0",
  "ollama_up": true,
  "gpu_available": true
}
```

### `POST /analyse` — Full pipeline
```bash
curl -X POST http://localhost:8000/analyse \
  -F "file=@report.png" \
  -F "gpu=true" \
  -F "model=llama3.2"
```

```json
{
  "success": true,
  "processing_time_s": 18.4,
  "structured_report": {
    "patient": { "name": "Ketan Chavan", "gender": "male", "age": "29 Years" },
    "tests": [
      { "name": "Haemoglobin", "value": 15.0, "unit": "g/dL", "flag": "NORMAL" },
      { "name": "Platelet Count", "value": 1550000, "unit": "/cu.mm", "flag": "CRITICAL HIGH" }
    ],
    "summary_stats": { "total": 14, "normal": 9, "low": 3, "high": 1, "critical": 1 },
    "has_critical": true
  },
  "ai_summary": {
    "patient_summary": "Your blood report shows mostly normal results...",
    "urgent_flag": true,
    "recommendations": ["Consult a haematologist...", "Get an iron panel test..."]
  }
}
```

### `POST /ocr` — OCR only (debug OCR quality)
### `POST /nlp` — OCR + NLP only (no LLM, faster)

---

## 🧪 Running Tests

```bash
# All tests
pytest tests/ -v

# NLP tests only — no GPU needed, CI friendly
pytest tests/test_nlp.py -v

# OCR preprocessing tests
pytest tests/test_ocr.py -v
```

---

## 💻 Hardware

| Component | Minimum | Tested On |
|---|---|---|
| RAM | 8 GB | 16 GB |
| GPU VRAM | None (CPU mode) | 6 GB — NVIDIA RTX 3060 |
| Storage | 5 GB | 2 TB SSD |
| OS | Windows / Linux / macOS | Windows 11 |

> Tested on **Lenovo Legion 5i Pro** — Intel Core i7, RTX 3060, 16GB RAM

---

## 🔒 Privacy

- ✅ All processing happens **locally on your machine**
- ✅ No data sent to any external API or server
- ✅ Llama 3.2 runs **fully offline** via Ollama
- ✅ Uploaded files deleted from temp storage after processing
- ✅ No analytics, no tracking, no logging

---

## 🛣️ Roadmap

- [x] Smart adaptive OCR preprocessing
- [x] Sliding window NLP parser with OCR error correction
- [x] Reference range database — 30+ tests, gender-specific ranges
- [x] Llama 3.2 plain-English summariser — fully local
- [x] Multi-language — English, Hindi, Gujarati
- [x] Streamlit web UI — dark theme, colour-coded results
- [x] FastAPI REST API with Swagger documentation
- [x] Patient-friendly PDF report generation
- [x] GitHub Actions CI/CD pipeline
- [ ] Fine-tuned medical OCR model for Indian lab report fonts
- [ ] HuggingFace Spaces public demo
- [ ] Support for handwritten lab values

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

[EasyOCR](https://github.com/JaidedAI/EasyOCR) · [Ollama](https://ollama.com) · [Meta Llama 3.2](https://llama.meta.com) · [scispaCy](https://allenai.github.io/scispacy/) · [Streamlit](https://streamlit.io) · [FastAPI](https://fastapi.tiangolo.com) · [ReportLab](https://www.reportlab.com)

---

<div align="center">

Built by **[Kirtan Patel](https://github.com/KirtanPatel2811)**

B.Tech Computer Science & Engineering · CSPIT, CHARUSAT

*Previously collaborated with ISRO on AI/ML research for crop evapotranspiration modelling*

<br>

**⭐ Star this repo if it helped you!**

</div>
