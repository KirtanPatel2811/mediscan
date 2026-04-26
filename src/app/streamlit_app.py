"""
src/app/streamlit_app.py
------------------------
MediScan — AI Medical Report Summariser
Streamlit web application for Phase 4.

Run with:
    streamlit run src/app/streamlit_app.py
"""

import sys
import json
import time
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# ── Page config (must be first Streamlit call) ────────────────────────────────

st.set_page_config(
    page_title="MediScan — AI Medical Report Analyser",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

/* ── Root & Reset ── */
:root {
    --bg          : #0F1117;
    --surface     : #1A1D27;
    --surface2    : #222535;
    --border      : #2E3148;
    --accent      : #4FC3F7;
    --accent2     : #7C83FD;
    --success     : #4CAF82;
    --warning     : #F5A623;
    --danger      : #F05A5A;
    --critical    : #FF3B30;
    --text        : #E8EAF6;
    --text-muted  : #8B90B8;
    --font-display: 'DM Serif Display', serif;
    --font-body   : 'DM Sans', sans-serif;
    --font-mono   : 'DM Mono', monospace;
}

html, body, [class*="css"] {
    font-family: var(--font-body) !important;
    background: var(--bg) !important;
    color: var(--text) !important;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem 4rem !important; max-width: 1200px !important; }

/* ── Hero header ── */
.hero {
    text-align: center;
    padding: 3rem 0 2rem;
    position: relative;
}
.hero::before {
    content: '';
    position: absolute;
    top: 0; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 200px;
    background: radial-gradient(ellipse, rgba(79,195,247,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 11px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    border: 1px solid rgba(79,195,247,0.3);
    padding: 4px 14px;
    border-radius: 99px;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-family: var(--font-display) !important;
    font-size: 3.2rem !important;
    font-weight: 400 !important;
    color: var(--text) !important;
    line-height: 1.15 !important;
    margin: 0 0 0.6rem !important;
    letter-spacing: -0.01em;
}
.hero-title span { color: var(--accent); }
.hero-sub {
    font-size: 1.05rem;
    color: var(--text-muted);
    max-width: 520px;
    margin: 0 auto 2rem;
    line-height: 1.6;
    font-weight: 300;
}

/* ── Upload zone ── */
.upload-section {
    background: var(--surface);
    border: 1.5px dashed var(--border);
    border-radius: 16px;
    padding: 2.5rem;
    text-align: center;
    transition: border-color 0.2s;
    margin-bottom: 1.5rem;
}
.upload-section:hover { border-color: var(--accent); }

/* ── Stat cards ── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 1.5rem 0;
}
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 20px;
    text-align: center;
}
.stat-num {
    font-family: var(--font-display);
    font-size: 2rem;
    line-height: 1.1;
    margin-bottom: 4px;
}
.stat-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-muted);
    font-family: var(--font-mono);
}
.stat-normal  { color: var(--success); }
.stat-low     { color: var(--warning); }
.stat-high    { color: var(--danger); }
.stat-critical{ color: var(--critical); }

/* ── Patient card ── */
.patient-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 1.5rem;
    display: flex;
    gap: 32px;
    align-items: center;
}
.patient-avatar {
    width: 52px; height: 52px;
    background: linear-gradient(135deg, var(--accent2), var(--accent));
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; flex-shrink: 0;
}
.patient-name {
    font-family: var(--font-display);
    font-size: 1.3rem;
    margin-bottom: 4px;
}
.patient-meta {
    font-size: 13px;
    color: var(--text-muted);
    font-family: var(--font-mono);
}
.patient-meta span { color: var(--text); margin-right: 16px; }

/* ── Test result rows ── */
.test-row {
    display: flex;
    align-items: center;
    padding: 12px 16px;
    border-radius: 10px;
    margin-bottom: 6px;
    background: var(--surface);
    border: 1px solid var(--border);
    transition: border-color 0.15s;
}
.test-row:hover { border-color: var(--border); }
.test-flag {
    width: 80px;
    font-size: 10px;
    font-family: var(--font-mono);
    font-weight: 500;
    letter-spacing: 0.08em;
    padding: 3px 8px;
    border-radius: 6px;
    text-align: center;
    flex-shrink: 0;
    margin-right: 14px;
}
.flag-normal   { background: rgba(76,175,130,0.12); color: #4CAF82; }
.flag-low      { background: rgba(245,166,35,0.12);  color: #F5A623; }
.flag-high     { background: rgba(240,90,90,0.12);   color: #F05A5A; }
.flag-critical { background: rgba(255,59,48,0.18);   color: #FF3B30; }

.test-name {
    flex: 1;
    font-size: 14px;
    font-weight: 500;
}
.test-value {
    font-family: var(--font-mono);
    font-size: 14px;
    color: var(--accent);
    margin-right: 16px;
}
.test-ref {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-muted);
    min-width: 130px;
    text-align: right;
}

/* ── Progress bar ── */
.progress-wrap {
    background: var(--surface2);
    border-radius: 99px;
    height: 4px;
    overflow: hidden;
    margin: 8px 0;
}
.progress-fill {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, var(--accent2), var(--accent));
    transition: width 0.4s ease;
}

/* ── Summary section ── */
.summary-box {
    background: linear-gradient(135deg, rgba(79,195,247,0.06), rgba(124,131,253,0.06));
    border: 1px solid rgba(79,195,247,0.2);
    border-radius: 14px;
    padding: 24px 28px;
    margin: 1.5rem 0;
    line-height: 1.75;
    font-size: 15px;
}
.summary-box .label {
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 10px;
}

/* ── Finding cards ── */
.finding-card {
    background: var(--surface);
    border-left: 3px solid var(--danger);
    border-radius: 0 12px 12px 0;
    padding: 16px 20px;
    margin-bottom: 10px;
}
.finding-card.critical { border-left-color: var(--critical); }
.finding-card.low      { border-left-color: var(--warning); }
.finding-card.normal   { border-left-color: var(--success); }
.finding-title {
    font-weight: 600;
    font-size: 14px;
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.finding-value {
    font-family: var(--font-mono);
    font-size: 12px;
    color: var(--text-muted);
    margin-bottom: 8px;
}
.finding-text {
    font-size: 13px;
    color: var(--text-muted);
    line-height: 1.6;
    margin-bottom: 8px;
}
.finding-action {
    font-size: 12px;
    color: var(--accent);
    padding: 6px 12px;
    background: rgba(79,195,247,0.07);
    border-radius: 6px;
    display: inline-block;
}

/* ── Urgent banner ── */
.urgent-banner {
    background: rgba(255,59,48,0.1);
    border: 1px solid rgba(255,59,48,0.35);
    border-radius: 12px;
    padding: 16px 20px;
    margin: 1rem 0;
    display: flex;
    align-items: flex-start;
    gap: 12px;
}
.urgent-icon { font-size: 20px; flex-shrink: 0; margin-top: 1px; }
.urgent-text { font-size: 14px; line-height: 1.6; }

/* ── Recommendation pills ── */
.rec-item {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 12px 16px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 8px;
    font-size: 13px;
    line-height: 1.5;
}
.rec-num {
    width: 22px; height: 22px;
    background: linear-gradient(135deg, var(--accent2), var(--accent));
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 11px;
    font-weight: 600;
    flex-shrink: 0;
    margin-top: 1px;
}

/* ── Category header ── */
.cat-header {
    font-family: var(--font-mono);
    font-size: 10px;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    padding: 6px 0;
    margin: 16px 0 8px;
    border-bottom: 1px solid var(--border);
}

/* ── Section title ── */
.section-title {
    font-family: var(--font-display);
    font-size: 1.4rem;
    margin: 2rem 0 1rem;
    color: var(--text);
}

/* ── Disclaimer ── */
.disclaimer {
    text-align: center;
    font-size: 12px;
    color: var(--text-muted);
    margin-top: 3rem;
    padding: 16px;
    border-top: 1px solid var(--border);
    font-family: var(--font-mono);
}

/* ── Streamlit overrides ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent2), var(--accent)) !important;
    color: #0F1117 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: var(--font-body) !important;
    padding: 0.6rem 2rem !important;
    font-size: 15px !important;
    width: 100%;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

.stFileUploader > div {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 14px !important;
}
.stFileUploader label { color: var(--text-muted) !important; }

div[data-testid="stTabs"] button {
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
}
.stAlert { border-radius: 10px !important; }

.stSpinner > div { border-top-color: var(--accent) !important; }

/* ── Download button ── */
.stDownloadButton > button {
    background: var(--surface2) !important;
    color: var(--accent) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-family: var(--font-mono) !important;
    font-size: 12px !important;
    width: 100%;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Helper renderers ──────────────────────────────────────────────────────────


def flag_class(flag: str) -> str:
    if "CRITICAL" in flag:
        return "flag-critical"
    if flag == "HIGH":
        return "flag-high"
    if flag == "LOW":
        return "flag-low"
    return "flag-normal"


def flag_emoji(flag: str) -> str:
    if "CRITICAL" in flag:
        return "🚨"
    if flag == "HIGH":
        return "▲"
    if flag == "LOW":
        return "▼"
    return "✓"


def finding_border(flag: str) -> str:
    if "CRITICAL" in flag:
        return "critical"
    if flag == "LOW":
        return "low"
    return ""


def render_stat_cards(stats: dict) -> None:
    st.markdown(
        f"""
    <div class="stats-row">
        <div class="stat-card">
            <div class="stat-num" style="color:var(--text)">{stats['total']}</div>
            <div class="stat-label">Total Tests</div>
        </div>
        <div class="stat-card">
            <div class="stat-num stat-normal">{stats['normal']}</div>
            <div class="stat-label">Normal</div>
        </div>
        <div class="stat-card">
            <div class="stat-num stat-low">{stats['low'] + stats['high']}</div>
            <div class="stat-label">Abnormal</div>
        </div>
        <div class="stat-card">
            <div class="stat-num stat-critical">{stats['critical']}</div>
            <div class="stat-label">Critical</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_patient_card(patient: dict) -> None:
    gender_icon = (
        "👨"
        if patient["gender"] == "male"
        else "👩" if patient["gender"] == "female" else "🧑"
    )
    st.markdown(
        f"""
    <div class="patient-card">
        <div class="patient-avatar">{gender_icon}</div>
        <div>
            <div class="patient-name">{patient['name']}</div>
            <div class="patient-meta">
                <span>{patient['gender'].title()}</span>
                <span>Age: {patient['age']}</span>
                <span>Date: {patient['date']}</span>
                <span>Lab: {patient['lab_name']}</span>
            </div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_test_row(test: dict) -> None:
    fc = flag_class(test["flag"])
    fe = flag_emoji(test["flag"])
    ref = (
        f"{test['ref_min']} – {test['ref_max']} {test['unit']}"
        if test["ref_min"] is not None
        else "—"
    )
    st.markdown(
        f"""
    <div class="test-row">
        <span class="test-flag {fc}">{fe} {test['flag']}</span>
        <span class="test-name">{test['name']}</span>
        <span class="test-value">{test['value']} {test['unit']}</span>
        <span class="test-ref">ref: {ref}</span>
    </div>
    """,
        unsafe_allow_html=True,
    )


def render_findings(findings: list) -> None:
    for f in findings:
        border = finding_border(f.get("flag", ""))
        fe = flag_emoji(f.get("flag", ""))
        st.markdown(
            f"""
        <div class="finding-card {border}">
            <div class="finding-title">{fe} {f.get('test', '')}</div>
            <div class="finding-value">{f.get('value', '')} &nbsp;·&nbsp; {f.get('flag', '')}</div>
            <div class="finding-text">{f.get('plain_explanation', '')}</div>
            {"<span class='finding-action'>👉 " + f.get('action','') + "</span>" if f.get('action') else ""}
        </div>
        """,
            unsafe_allow_html=True,
        )


def render_recommendations(recs: list) -> None:
    for i, rec in enumerate(recs, 1):
        st.markdown(
            f"""
        <div class="rec-item">
            <div class="rec-num">{i}</div>
            <div>{rec}</div>
        </div>
        """,
            unsafe_allow_html=True,
        )


# ── Pipeline runner ───────────────────────────────────────────────────────────


def run_pipeline(file_path, file_ext, progress_bar, status_text, language="english"):
    """Run the full OCR → NLP → LLM pipeline with progress updates."""

    from src.ocr.extractor import preprocess_and_extract
    from src.nlp.ner import run_nlp_pipeline
    from src.llm.summariser import summarise, save_summary

    # Step 1: OCR
    status_text.markdown("🔍 **Step 1/3** — Running OCR on your report...")
    progress_bar.progress(10)

    if file_ext in [".pdf"]:
        from src.ocr.pdf_loader import extract_text_from_pdf, merge_page_results

        page_results = extract_text_from_pdf(file_path, gpu=True)
        ocr_text = merge_page_results(page_results)
        ocr_conf = sum(r.confidence for r in page_results) / max(len(page_results), 1)
    else:
        ocr_result = preprocess_and_extract(file_path, gpu=True, save_processed=True)
        ocr_text = ocr_result.full_text
        ocr_conf = ocr_result.confidence

    progress_bar.progress(40)

    # Step 2: NLP
    status_text.markdown("🧠 **Step 2/3** — Extracting and analysing test results...")
    report = run_nlp_pipeline(ocr_text)
    progress_bar.progress(65)

    # Step 3: LLM
    status_text.markdown(
        "✍️ **Step 3/3** — Generating plain-English summary with Llama 3.2..."
    )
    summary = summarise(report, model=model, language=language)
    progress_bar.progress(95)

    save_summary(summary)
    progress_bar.progress(100)
    status_text.markdown("✅ **Done!** Report analysed successfully.")

    return report, summary, ocr_conf


# ── Main app ──────────────────────────────────────────────────────────────────


def main():

    # ── Hero ──────────────────────────────────────────────────────────────────
    st.markdown(
        """
    <div class="hero">
        <div class="hero-badge">🩺 AI-Powered · Runs Locally · Private</div>
        <h1 class="hero-title">Medi<span>Scan</span></h1>
        <p class="hero-sub">Upload any lab report — scanned or digital — and get a plain-English
        explanation of every result in seconds.</p>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # ── Upload ─────────────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_file = st.file_uploader(
            "Upload your lab report",
            type=["png", "jpg", "jpeg", "pdf", "tiff", "bmp"],
            label_visibility="collapsed",
            help="Supports scanned images (JPG, PNG, TIFF) and digital PDFs",
        )

        if uploaded_file:
            st.markdown(
                f"""
            <div style="text-align:center; font-family:var(--font-mono);
                        font-size:12px; color:var(--accent); margin: 8px 0 16px;">
                📄 {uploaded_file.name} · {uploaded_file.size/1024:.1f} KB
            </div>
            """,
                unsafe_allow_html=True,
            )

            language = st.selectbox(
                "Summary language",
                options=["english", "hindi", "gujarati"],
                format_func=lambda x: {
                    "english": "🇬🇧 English",
                    "hindi": "🇮🇳 Hindi",
                    "gujarati": "🏳 Gujarati",
                }[x],
                label_visibility="collapsed",
            )

            analyse_btn = st.button("Analyse Report →", use_container_width=True)
        else:
            st.markdown(
                """
            <div style="text-align:center;font-size:13px;color:var(--text-muted);
                        font-family:var(--font-mono);padding:8px 0 16px;letter-spacing:0.05em">
                JPG · PNG · TIFF · PDF · BMP supported
            </div>
            """,
                unsafe_allow_html=True,
            )
            analyse_btn = False

    # ── Run pipeline ──────────────────────────────────────────────────────────
    if uploaded_file and analyse_btn:

        file_ext = Path(uploaded_file.name).suffix.lower()

        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = Path(tmp.name)

        st.markdown("<br>", unsafe_allow_html=True)
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            report, summary, ocr_conf = run_pipeline(
                tmp_path, file_ext, progress_bar, status_text, language=language
            )
            st.session_state["report"] = report
            st.session_state["summary"] = summary
            st.session_state["ocr_conf"] = ocr_conf
        except Exception as e:
            st.error(f"Pipeline failed: {e}")
            st.info(
                "Make sure Ollama is running (`ollama serve`) and `llama3.2` is pulled."
            )
            return
        finally:
            tmp_path.unlink(missing_ok=True)

    # ── Display results ───────────────────────────────────────────────────────
    if "report" in st.session_state and "summary" in st.session_state:

        report = st.session_state["report"]
        summary = st.session_state["summary"]
        patient = report["patient"]
        stats = report["summary_stats"]

        st.markdown(
            "<hr style='border-color:var(--border);margin:2rem 0'>",
            unsafe_allow_html=True,
        )

        # Patient card
        render_patient_card(patient)

        # Stat cards
        render_stat_cards(stats)

        # Urgent banner
        if summary.urgent_flag and summary.urgent_message:
            st.markdown(
                f"""
            <div class="urgent-banner">
                <div class="urgent-icon">🚨</div>
                <div class="urgent-text"><strong>Urgent:</strong> {summary.urgent_message}</div>
            </div>
            """,
                unsafe_allow_html=True,
            )

        # ── Tabs ──────────────────────────────────────────────────────────────
        tab1, tab2, tab3 = st.tabs(["📋 Summary", "🔬 All Results", "📥 Export"])

        # ── Tab 1: Plain English Summary ─────────────────────────────────────
        with tab1:
            st.markdown(
                '<div class="section-title">Overview</div>', unsafe_allow_html=True
            )
            st.markdown(
                f"""
            <div class="summary-box">
                <div class="label">AI Summary</div>
                {summary.patient_summary}
            </div>
            """,
                unsafe_allow_html=True,
            )

            if summary.abnormal_findings:
                st.markdown(
                    '<div class="section-title">Findings That Need Attention</div>',
                    unsafe_allow_html=True,
                )
                render_findings(summary.abnormal_findings)

            if summary.normal_summary:
                st.markdown(
                    f"""
                <div style="background:rgba(76,175,130,0.07);border:1px solid rgba(76,175,130,0.2);
                            border-radius:12px;padding:16px 20px;margin:1.5rem 0;font-size:14px;
                            line-height:1.7">
                    <span style="font-family:var(--font-mono);font-size:10px;
                                 letter-spacing:0.15em;text-transform:uppercase;
                                 color:#4CAF82;display:block;margin-bottom:8px">
                        ✓ What's Looking Good
                    </span>
                    {summary.normal_summary}
                </div>
                """,
                    unsafe_allow_html=True,
                )

            if summary.recommendations:
                st.markdown(
                    '<div class="section-title">Recommended Next Steps</div>',
                    unsafe_allow_html=True,
                )
                render_recommendations(summary.recommendations)

        # ── Tab 2: All Results ────────────────────────────────────────────────
        with tab2:
            ocr_conf = st.session_state.get("ocr_conf", 0)
            st.markdown(
                f"""
            <div style="font-family:var(--font-mono);font-size:11px;
                        color:var(--text-muted);margin-bottom:16px">
                OCR Confidence: {ocr_conf:.1%} &nbsp;·&nbsp;
                {stats['total']} tests extracted &nbsp;·&nbsp;
                {stats['normal']} normal &nbsp;·&nbsp;
                {stats['low'] + stats['high'] + stats['critical']} abnormal
            </div>
            """,
                unsafe_allow_html=True,
            )

            # Group by category
            from collections import defaultdict

            by_cat = defaultdict(list)
            for t in report["tests"]:
                by_cat[t["category"]].append(t)

            for cat, tests in by_cat.items():
                st.markdown(
                    f'<div class="cat-header">{cat}</div>', unsafe_allow_html=True
                )
                for test in tests:
                    render_test_row(test)

        # ── Tab 3: Export ─────────────────────────────────────────────────────
        with tab3:
            st.markdown(
                '<div class="section-title">Download Your Report</div>',
                unsafe_allow_html=True,
            )

            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown(
                    """
                <div style="background:var(--surface);border:1px solid var(--border);
                            border-radius:12px;padding:20px;margin-bottom:12px">
                    <div style="font-family:var(--font-mono);font-size:10px;
                                color:var(--accent);letter-spacing:0.1em;
                                text-transform:uppercase;margin-bottom:8px">
                        Structured JSON
                    </div>
                    <div style="font-size:13px;color:var(--text-muted);line-height:1.6">
                        Complete structured data — all test values, flags, reference ranges,
                        and patient info. Use this to integrate with other tools.
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )
                st.download_button(
                    label="⬇ Download report_structured.json",
                    data=json.dumps(report, indent=2),
                    file_name="report_structured.json",
                    mime="application/json",
                )

            with col_b:
                st.markdown(
                    """
                <div style="background:var(--surface);border:1px solid var(--border);
                            border-radius:12px;padding:20px;margin-bottom:12px">
                    <div style="font-family:var(--font-mono);font-size:10px;
                                color:var(--accent2);letter-spacing:0.1em;
                                text-transform:uppercase;margin-bottom:8px">
                        AI Summary JSON
                    </div>
                    <div style="font-size:13px;color:var(--text-muted);line-height:1.6">
                        Plain-English summary, findings, recommendations, and urgent flags.
                        Share this with a doctor or family member.
                    </div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

                from dataclasses import asdict

                st.download_button(
                    label="⬇ Download report_summary.json",
                    data=json.dumps(asdict(summary), indent=2),
                    file_name="report_summary.json",
                    mime="application/json",
                )

                # PDF download


st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    """
<div style="background:var(--surface);border:1px solid var(--border);
            border-radius:12px;padding:20px;margin-bottom:12px">
    <div style="font-family:var(--font-mono);font-size:10px;
                color:#FF6B6B;letter-spacing:0.1em;
                text-transform:uppercase;margin-bottom:8px">
        Patient PDF Report
    </div>
    <div style="font-size:13px;color:var(--text-muted);line-height:1.6">
        Clean printable PDF with test results, AI summary,
        and recommendations. Share with your doctor.
    </div>
</div>
""",
    unsafe_allow_html=True,
)

if st.button("Generate & Download PDF", use_container_width=True):
    from src.llm.pdf_generator import generate_pdf

    with st.spinner("Generating PDF..."):
        pdf_path = generate_pdf(report, summary)
    with open(pdf_path, "rb") as f:
        st.download_button(
            label="⬇ Download mediscan_report.pdf",
            data=f.read(),
            file_name="mediscan_report.pdf",
            mime="application/pdf",
        )

    # ── Footer ─────────────────────────────────────────────────────────────────
    st.markdown(
        """
    <div class="disclaimer">
        ⚕ MediScan is for informational purposes only and does not constitute medical advice.<br>
        All processing happens locally on your device — your data never leaves your machine.<br>
        Always consult a qualified healthcare professional for medical decisions.
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
