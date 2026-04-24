# 🩺 MediScan — AI Medical Report Summariser

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Llama](https://img.shields.io/badge/Llama_3.2-Local_LLM-7C3AED?style=flat-square)
![EasyOCR](https://img.shields.io/badge/EasyOCR-GPU_Accelerated-00C49A?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![CI](https://github.com/YOUR_USERNAME/mediscan/actions/workflows/ci.yml/badge.svg)

**Upload any scanned lab report → get a plain-English AI summary with normal/abnormal flags**

*Runs 100% locally · No API keys · Patient data never leaves your machine*

</div>

---

## 📸 Demo

| Upload & Analyse | Findings | All Results |
|:---:|:---:|:---:|
| ![Upload](data/samples/demo_upload.png) | ![Summary](data/samples/demo_summary.png) | ![Results](data/samples/demo_results.png) |

---

## 🧠 What It Does

MediScan takes a scanned or digital lab report (CBC, LFT, KFT, Thyroid, Lipid Profile, Blood Sugar) and:

1. **Extracts text** using GPU-accelerated OCR (EasyOCR)
2. **Identifies tests** with fuzzy NLP matching — handles OCR typos like `haemoplabin` → `Haemoglobin`
3. **Flags values** as Normal / Low / High / Critical using a reference range database of 30+ tests
4. **Generates plain-English summaries** using Llama 3.2 (3B) running locally via Ollama
5. **Displays results** in a clean web UI with colour-coded badges and export options

---

## 🏗️ Architecture

```
Scanned Report (JPG/PNG/PDF)
        │
        ▼
┌──────────────────┐
│   Phase 1: OCR   │  EasyOCR + OpenCV preprocessing
│                  │  Smart adaptive pipeline:
│  preprocess.py   │  • Clean reports → light CLAHE enhancement
│  extractor.py    │  • Noisy scans  → denoise + deskew + binarize
│  pdf_loader.py   │
└────────┬─────────┘
         │  raw OCR text
         ▼
┌──────────────────┐
│  Phase 2: NLP    │  Sliding window parser + fuzzy matching
│                  │  • OCR error correction (ssoo→5500)
│  parser.py       │  • Test name → reference range lookup
│  reference_      │  • Normal/High/Low/Critical flagging
│  ranges.py       │  • Patient info extraction
│  ner.py          │
└────────┬─────────┘
         │  structured JSON
         ▼
┌──────────────────┐
│  Phase 3: LLM    │  Llama 3.2 (3B) via Ollama
│                  │  • Prompt-engineered for medical context
│  summariser.py   │  • Plain-English patient explanations
│  flagging.py     │  • Actionable recommendations
└────────┬─────────┘
         │  summary JSON
         ▼
┌──────────────────┐
│  Phase 4: App    │  Streamlit web interface
│                  │  • Dark medical UI
│  streamlit_      │  • Colour-coded result table
│  app.py          │  • Urgent banner for critical values
│                  │  • JSON export
└──────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10
- [Conda](https://docs.conda.io/en/latest/miniconda.html)
- [Ollama](https://ollama.com/download) (for local LLM)
- NVIDIA GPU recommended (runs on CPU too, slower)

### 1. Clone & Setup Environment

```bash
git clone https://github.com/YOUR_USERNAME/mediscan.git
cd mediscan

conda create -n mediscan python=3.10 -y
conda activate mediscan
conda install -c conda-forge poppler -y

pip install -r requirements.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
```

### 2. Install Llama 3.2

```bash
ollama pull llama3.2
```

### 3. Run the App

```bash
streamlit run src/app/streamlit_app.py
```

Open `http://localhost:8501` and upload a lab report.

---

## 🔬 Supported Test Types

| Category | Tests |
|---|---|
| **CBC** | Haemoglobin, RBC Count, PCV, MCV, MCH, MCHC, RDW, Total WBC, Platelets |
| **CBC Differential** | Neutrophils, Lymphocytes, Eosinophils, Monocytes, Basophils |
| **Blood Sugar** | Fasting Blood Sugar, Post-Prandial, HbA1c |
| **Liver (LFT)** | SGOT, SGPT, Total Bilirubin, Alkaline Phosphatase |
| **Kidney (KFT)** | Serum Creatinine, Blood Urea, Uric Acid |
| **Lipid Profile** | Total Cholesterol, HDL, LDL, Triglycerides |
| **Thyroid** | TSH, T3, T4 |

---

## 📁 Project Structure

```
mediscan/
├── src/
│   ├── ocr/
│   │   ├── preprocess.py       # Smart adaptive image preprocessing
│   │   ├── extractor.py        # EasyOCR GPU-accelerated extraction
│   │   └── pdf_loader.py       # PDF → image → OCR pipeline
│   ├── nlp/
│   │   ├── parser.py           # Sliding window NLP parser
│   │   ├── reference_ranges.py # 30+ test reference range database
│   │   └── ner.py              # Full NLP pipeline + patient info
│   ├── llm/
│   │   └── summariser.py       # Llama 3.2 plain-English summariser
│   └── app/
│       └── streamlit_app.py    # Web UI
├── data/
│   ├── samples/                # Demo reports
│   └── reference_ranges.json
├── notebooks/
│   ├── 01_ocr_exploration.ipynb
│   ├── 02_nlp_extraction.ipynb
│   └── 03_llm_summarisation.ipynb
├── tests/
│   ├── test_ocr.py
│   ├── test_nlp.py
│   └── test_api.py
├── .github/workflows/ci.yml
├── requirements.txt
└── README.md
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 💻 Hardware Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB |
| GPU VRAM | None (CPU mode) | 6 GB (RTX 3060) |
| Storage | 5 GB | 10 GB |

> **Note:** Tested on Lenovo Legion 5i Pro (RTX 3060, i7, 16GB RAM, Windows 11)

---

## 🔒 Privacy

MediScan is designed for **complete privacy**:
- All OCR, NLP, and LLM processing runs locally on your machine
- No data is sent to any external API or server
- No patient data is logged or stored beyond your session
- The Llama 3.2 model runs entirely offline via Ollama

---

## 🛣️ Roadmap

- [x] Phase 1 — OCR pipeline (EasyOCR + adaptive preprocessing)
- [x] Phase 2 — NLP extraction (sliding window parser + reference ranges)
- [x] Phase 3 — LLM summariser (Llama 3.2 via Ollama)
- [x] Phase 4 — Streamlit web app
- [x] Phase 5 — CI/CD + deployment
- [ ] Multi-language support (Hindi, Gujarati)
- [ ] Fine-tuned medical OCR model
- [ ] PDF generation of patient summary
- [ ] REST API endpoint

---

## 🤝 Acknowledgements

- [EasyOCR](https://github.com/JaidedAI/EasyOCR) — OCR engine
- [Ollama](https://ollama.com) — local LLM serving
- [Meta Llama 3.2](https://llama.meta.com) — language model
- [scispaCy](https://allenai.github.io/scispacy/) — medical NLP
- [Streamlit](https://streamlit.io) — web framework

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built by <a href="https://github.com/YOUR_USERNAME">Kirtan Santoki</a> · B.Tech CSE, CSPIT CHARUSAT
</div>
