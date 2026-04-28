# src/app.py

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import math

from config import APP_TITLE, APP_SUBTITLE, GEMINI_API_KEY, OPENAI_API_KEY
from resume_parser import parse_resume
from embeddings import weighted_resume_score, extract_jd_keywords
from ai_summary import generate_summary

# ──────────────────────────────────────────────────────────────────────────────
# Page config  (MUST be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Premium CSS — dark glassmorphism theme
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
    color: #e2e8f0;
}

/* ── Hero header ── */
.hero-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 20px 60px rgba(102, 126, 234, 0.35);
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(circle at 30% 50%, rgba(255,255,255,0.08) 0%, transparent 60%);
}
.hero-title {
    font-size: 2.8rem; font-weight: 800;
    color: #fff; margin: 0; letter-spacing: -0.02em;
    text-shadow: 0 2px 20px rgba(0,0,0,0.3);
}
.hero-sub {
    font-size: 1.05rem; color: rgba(255,255,255,0.85);
    margin: 0.5rem 0 0; font-weight: 400;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: #818cf8; margin-bottom: 0.4rem;
}

/* ── Glass card ── */
.glass-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 16px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1.2rem;
    backdrop-filter: blur(12px);
    transition: box-shadow .25s ease, transform .25s ease;
}
.glass-card:hover {
    box-shadow: 0 12px 40px rgba(102,126,234,0.20);
    transform: translateY(-2px);
}

/* ── Best-match badge ── */
.badge-best {
    display: inline-block;
    background: linear-gradient(90deg, #f6d365, #fda085);
    color: #1a1a2e; font-size: 0.72rem; font-weight: 800;
    letter-spacing: 0.08em; text-transform: uppercase;
    border-radius: 50px; padding: 3px 12px; margin-left: 10px;
    vertical-align: middle;
}
.badge-ai {
    display: inline-block;
    background: rgba(129,140,248,0.18);
    border: 1px solid rgba(129,140,248,0.4);
    color: #818cf8; font-size: 0.68rem; font-weight: 600;
    border-radius: 50px; padding: 2px 10px; margin-left: 8px;
}

/* ── Resume name ── */
.resume-name {
    font-size: 1.25rem; font-weight: 700; color: #e2e8f0;
}

/* ── Score ring display ── */
.score-display {
    text-align: center;
}
.score-number {
    font-size: 3rem; font-weight: 800; line-height: 1;
}
.score-label-sm { font-size: 0.8rem; color: #94a3b8; margin-top: 0.2rem; }

/* ── Metric mini-card ── */
.mini-metric {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.mini-metric-val { font-size: 1.4rem; font-weight: 700; }
.mini-metric-lbl { font-size: 0.72rem; color: #94a3b8; }

/* ── Pill tags ── */
.pill-green {
    display: inline-block;
    background: rgba(52,211,153,0.15); border: 1px solid rgba(52,211,153,0.35);
    color: #34d399; border-radius: 50px;
    padding: 2px 10px; font-size: 0.72rem; font-weight: 600;
    margin: 2px 3px;
}
.pill-red {
    display: inline-block;
    background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.3);
    color: #f87171; border-radius: 50px;
    padding: 2px 10px; font-size: 0.72rem; font-weight: 600;
    margin: 2px 3px;
}

/* ── Progress bar override ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #667eea, #f093fb) !important;
    border-radius: 99px;
}
.stProgress > div > div > div {
    background: rgba(255,255,255,0.07) !important;
    border-radius: 99px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: rgba(15,15,26,0.95) !important;
    border-right: 1px solid rgba(255,255,255,0.07);
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 600 !important;
    font-size: 1rem !important; padding: 0.6rem 2.4rem !important;
    transition: opacity .2s ease, transform .2s ease !important;
    box-shadow: 0 8px 25px rgba(102,126,234,0.40) !important;
}
.stButton > button:hover {
    opacity: 0.9 !important; transform: translateY(-1px) !important;
}

/* ── Inputs ── */
.stTextArea textarea, .stSelectbox select {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: #e2e8f0 !important; border-radius: 10px !important;
}

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.07) !important; }

/* ── Download button ── */
.stDownloadButton > button {
    background: rgba(52,211,153,0.15) !important;
    border: 1px solid rgba(52,211,153,0.4) !important;
    color: #34d399 !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────────────────────────────────────

def score_color(score: float) -> str:
    if score >= 0.75: return "#34d399"
    if score >= 0.55: return "#fbbf24"
    if score >= 0.35: return "#f87171"
    return "#94a3b8"


def score_label(score: float) -> str:
    if score >= 0.75: return "Strong Match"
    if score >= 0.55: return "Good Candidate"
    if score >= 0.35: return "Partial Match"
    return "Weak Match"


def render_hero():
    st.markdown(f"""
    <div class="hero-header">
        <div class="hero-title">🎯 {APP_TITLE}</div>
        <div class="hero-sub">{APP_SUBTITLE}</div>
    </div>
    """, unsafe_allow_html=True)


def render_score_breakdown(score_data: dict):
    dims = [
        ("Semantic",   score_data["semantic"],   "SBERT cosine similarity"),
        ("Keywords",   score_data["keyword"],    "Dynamic JD skill match"),
        ("Experience", score_data["experience"], "Years-of-exp fit"),
        ("Education",  score_data["education"],  "Degree + section score"),
    ]
    cols = st.columns(4)
    for col, (label, val, tip) in zip(cols, dims):
        col.markdown(f"""
        <div class="mini-metric">
            <div class="mini-metric-val" style="color:{score_color(val)}">{val*100:.0f}%</div>
            <div class="mini-metric-lbl">{label}</div>
        </div>
        """, unsafe_allow_html=True)
        col.progress(val)


def render_keyword_pills(matched: list, missing: list):
    if matched:
        pills = "".join(f'<span class="pill-green">✓ {k}</span>' for k in matched[:10])
        st.markdown(f'<div style="margin:4px 0">{pills}</div>', unsafe_allow_html=True)
    if missing:
        pills = "".join(f'<span class="pill-red">✗ {k}</span>' for k in missing[:8])
        st.markdown(f'<div style="margin:4px 0">{pills}</div>', unsafe_allow_html=True)


def render_resume_card(rank: int, name: str, score_data: dict, summary: str,
                        provider: str, resume_meta: dict, is_best: bool):
    total = score_data["total"]
    color = score_color(total)
    label = score_label(total)
    best_badge = '<span class="badge-best">⭐ Best Match</span>' if is_best else ""
    ai_badge   = f'<span class="badge-ai">✦ {provider}</span>'

    st.markdown(f"""
    <div class="glass-card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
            <div>
                <span style="color:#818cf8;font-weight:700;font-size:0.9rem">#{rank}</span>
                <span class="resume-name" style="margin-left:8px">{name}</span>
                {best_badge}
            </div>
            <div style="display:flex; align-items:center; gap:1rem;">
                <div class="score-display">
                    <div class="score-number" style="color:{color}">{total*100:.1f}</div>
                    <div class="score-label-sm">{label}</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📊 Score Breakdown + AI Summary", expanded=(rank == 1)):
        # Score breakdown
        st.markdown('<div class="section-label">Score Dimensions</div>', unsafe_allow_html=True)
        render_score_breakdown(score_data)

        st.markdown('<div style="margin:1rem 0 0.5rem"><div class="section-label">Skill Match</div></div>',
                    unsafe_allow_html=True)
        matched = score_data.get("matched_keywords", [])
        missing = score_data.get("missing_keywords", [])
        if matched or missing:
            render_keyword_pills(matched, missing)
        else:
            st.caption("No keyword data available.")

        # Resume meta info
        meta_col1, meta_col2, meta_col3 = st.columns(3)
        yrs = resume_meta.get("years_experience", 0)
        meta_col1.metric("Experience", f"{int(yrs)} yr{'s' if yrs != 1 else ''}" if yrs else "Not stated")
        secs = resume_meta.get("sections", {})
        present = [k.capitalize() for k, v in secs.items() if v]
        meta_col2.metric("Sections Found", len(present))
        meta_col3.metric("Completeness", f"{resume_meta.get('completeness_score',0)*100:.0f}%")

        # AI Summary
        st.markdown(f'<div style="margin:1.2rem 0 0.4rem"><div class="section-label">AI Recruiter Summary {ai_badge}</div></div>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:rgba(102,126,234,0.08); border:1px solid rgba(102,126,234,0.2);
                    border-radius:12px; padding:1rem 1.2rem; line-height:1.7; font-size:0.92rem;">
            {summary.replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    job_level = st.selectbox(
        "Job Level",
        options=["junior", "mid", "senior"],
        index=0,
        help="Adjusts experience and scoring weights for the selected level.",
    )

    st.markdown("---")
    st.markdown("### 🔑 AI Status")

    if GEMINI_API_KEY:
        st.success("Gemini AI ✓ Active")
    elif OPENAI_API_KEY:
        st.warning("OpenAI AI ✓ Active (Gemini preferred)")
    else:
        st.info("No API key — using smart rule-based summaries.\n\nAdd `GEMINI_API_KEY` to `.env` for richer AI summaries (free).")

    st.markdown("---")
    st.markdown("### 📌 How to Use")
    st.markdown("""
1. Upload one or more **PDF resumes**
2. Paste the **job description**
3. Select the **job level**
4. Click **Rank Resumes**
""")
    st.markdown("---")
    st.caption("SmartResume Ranker · ML + GenAI")


# ──────────────────────────────────────────────────────────────────────────────
# Main UI
# ──────────────────────────────────────────────────────────────────────────────
render_hero()

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-label">Upload Resumes</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Drop PDF resumes here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if uploaded_files:
        st.success(f"{len(uploaded_files)} resume{'s' if len(uploaded_files) > 1 else ''} uploaded")

with col_right:
    st.markdown('<div class="section-label">Job Description</div>', unsafe_allow_html=True)
    job_desc_text = st.text_area(
        "Paste job description",
        height=180,
        placeholder="Paste the full job description here…",
        label_visibility="collapsed",
    )

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

run_col, _ = st.columns([1, 3])
with run_col:
    rank_btn = st.button("🚀 Rank Resumes", use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# Processing
# ──────────────────────────────────────────────────────────────────────────────
if rank_btn:
    if not uploaded_files:
        st.warning("⚠️ Please upload at least one resume PDF.")
        st.stop()
    if not job_desc_text.strip():
        st.warning("⚠️ Please paste a job description.")
        st.stop()

    st.markdown("---")

    # Extract JD keywords once
    with st.spinner("Extracting job description keywords…"):
        jd_keywords = extract_jd_keywords(job_desc_text)

    if jd_keywords:
        st.markdown('<div class="section-label">Detected JD Keywords</div>', unsafe_allow_html=True)
        pills = "".join(f'<span class="pill-green">{k}</span>' for k in jd_keywords[:15])
        st.markdown(f'<div style="margin-bottom:1.5rem">{pills}</div>', unsafe_allow_html=True)

    # Process each resume
    results = []
    progress_bar = st.progress(0, text="Processing resumes…")

    for idx, file in enumerate(uploaded_files):
        progress_bar.progress((idx) / len(uploaded_files), text=f"Processing {file.name}…")

        resume_data = parse_resume(file)

        if not resume_data["text"].strip():
            results.append({
                "name": file.name,
                "score_data": {"total": 0, "semantic": 0, "keyword": 0,
                               "experience": 0, "education": 0,
                               "matched_keywords": [], "missing_keywords": []},
                "summary": "⚠️ No extractable text found in this PDF.",
                "provider": "—",
                "meta": resume_data,
            })
            continue

        score_data = weighted_resume_score(
            resume_data, job_desc_text,
            job_level=job_level,
            jd_keywords=jd_keywords,
        )

        # Attach experience years to score_data for rule-based fallback
        score_data["years_experience"] = resume_data["years_experience"]

        summary, provider = generate_summary(
            resume_data["text"], job_desc_text, score_data
        )

        results.append({
            "name":       file.name,
            "score_data": score_data,
            "summary":    summary,
            "provider":   provider,
            "meta":       resume_data,
        })

    progress_bar.progress(1.0, text="Done!")
    progress_bar.empty()

    # Sort by total score descending
    results.sort(key=lambda r: r["score_data"]["total"], reverse=True)

    # ── Results header ──────────────────────────────────────────────────────
    st.markdown("## 📊 Ranked Results")

    # Overview comparison chart
    chart_data = pd.DataFrame({
        "Resume":    [r["name"] for r in results],
        "Score (%)": [round(r["score_data"]["total"] * 100, 1) for r in results],
    }).set_index("Resume")
    st.bar_chart(chart_data, height=220, color="#667eea")

    st.markdown("---")

    # Individual cards
    for rank, result in enumerate(results, start=1):
        render_resume_card(
            rank      = rank,
            name      = result["name"],
            score_data= result["score_data"],
            summary   = result["summary"],
            provider  = result["provider"],
            resume_meta = result["meta"],
            is_best   = (rank == 1 and result["score_data"]["total"] > 0),
        )

    # ── Export CSV ──────────────────────────────────────────────────────────
    st.markdown("---")
    export_rows = []
    for r in results:
        sd = r["score_data"]
        export_rows.append({
            "Rank":              results.index(r) + 1,
            "Resume":            r["name"],
            "Total Score":       f"{sd['total']*100:.1f}%",
            "Semantic":          f"{sd['semantic']*100:.1f}%",
            "Keyword Match":     f"{sd['keyword']*100:.1f}%",
            "Experience Fit":    f"{sd['experience']*100:.1f}%",
            "Education":         f"{sd['education']*100:.1f}%",
            "Years Experience":  r["meta"]["years_experience"],
            "Matched Skills":    ", ".join(sd.get("matched_keywords", [])),
            "Missing Skills":    ", ".join(sd.get("missing_keywords", [])),
            "AI Summary":        r["summary"],
        })

    df_export = pd.DataFrame(export_rows)
    csv_bytes = df_export.to_csv(index=False).encode("utf-8")

    dl_col, _ = st.columns([1, 3])
    with dl_col:
        st.download_button(
            label="⬇️ Export Results as CSV",
            data=csv_bytes,
            file_name="resume_ranking_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
