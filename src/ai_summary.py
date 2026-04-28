# src/ai_summary.py
"""
AI Summary module with three-tier fallback:
  1. Google Gemini 1.5 Flash  (free — preferred)
  2. OpenAI GPT-3.5-turbo     (paid — if OPENAI_API_KEY set)
  3. Rule-based summary        (no API key needed — always works)
"""

import re
from config import GEMINI_API_KEY, OPENAI_API_KEY, MAX_RESUME_CHARS


# ─── Tier 1: Google Gemini ─────────────────────────────────────────────────────

def _summarise_gemini(resume_text: str, job_desc_text: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = f"""You are an expert technical recruiter. Analyse this resume against the job description below and provide a concise, structured evaluation.

JOB DESCRIPTION:
{job_desc_text[:1500]}

RESUME:
{resume_text[:MAX_RESUME_CHARS]}

Respond in exactly this format:
**Strengths:** (2-3 bullet points of candidate's strongest relevant qualities)
**Gaps:** (1-2 bullet points of missing skills or concerns)
**Recruiter Verdict:** (1 sentence hire/consider/pass recommendation with reason)
"""
    response = model.generate_content(prompt)
    return response.text.strip()


# ─── Tier 2: OpenAI ────────────────────────────────────────────────────────────

def _summarise_openai(resume_text: str, job_desc_text: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert technical recruiter. "
                    "Analyse the resume against the job description and give a structured evaluation with "
                    "Strengths, Gaps, and a one-sentence Recruiter Verdict."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"JOB DESCRIPTION:\n{job_desc_text[:1500]}\n\n"
                    f"RESUME:\n{resume_text[:MAX_RESUME_CHARS]}"
                ),
            },
        ],
        max_tokens=350,
        temperature=0.4,
    )
    return response.choices[0].message.content.strip()


# ─── Tier 3: Rule-based fallback ──────────────────────────────────────────────

def _summarise_rulebased(resume_text: str, score_data: dict) -> str:
    total     = score_data.get("total", 0)
    matched   = score_data.get("matched_keywords", [])
    missing   = score_data.get("missing_keywords", [])
    years_exp = score_data.get("years_experience", 0)

    # Strength bullets
    strengths = []
    if matched:
        top = ", ".join(matched[:5])
        strengths.append(f"Matches key skills: {top}.")
    if years_exp > 0:
        strengths.append(f"Demonstrates {int(years_exp)} year(s) of professional experience.")
    if score_data.get("education", 0) >= 0.7:
        strengths.append("Holds a relevant academic qualification.")
    if not strengths:
        strengths.append("Resume text was parsed successfully.")

    # Gap bullets
    gaps = []
    if missing:
        top_miss = ", ".join(missing[:4])
        gaps.append(f"Missing or unmentioned skills: {top_miss}.")
    if years_exp == 0:
        gaps.append("Years of experience not clearly stated in resume.")

    # Verdict
    if total >= 0.75:
        verdict = "Strong candidate — recommend for interview."
    elif total >= 0.55:
        verdict = "Promising candidate — consider with further screening."
    elif total >= 0.35:
        verdict = "Partial match — may need skill development before hire."
    else:
        verdict = "Weak match for this role — pass for now."

    strengths_txt = "\n".join(f"  • {s}" for s in strengths)
    gaps_txt      = "\n".join(f"  • {g}" for g in gaps) if gaps else "  • No major gaps identified."

    return (
        f"**Strengths:**\n{strengths_txt}\n\n"
        f"**Gaps:**\n{gaps_txt}\n\n"
        f"**Recruiter Verdict:** {verdict}"
    )


# ─── Public API ────────────────────────────────────────────────────────────────

def generate_summary(
    resume_text: str,
    job_desc_text: str,
    score_data: dict,
) -> tuple[str, str]:
    """
    Generate a recruiter-style summary for a resume.

    Returns
    -------
    (summary_text, provider_label)
    provider_label is one of: "Gemini", "OpenAI", "Auto (no API key)"
    """
    # Try Gemini first
    if GEMINI_API_KEY:
        try:
            return _summarise_gemini(resume_text, job_desc_text), "Gemini"
        except Exception as e:
            print(f"[AI] Gemini failed: {e}")

    # Try OpenAI second
    if OPENAI_API_KEY:
        try:
            return _summarise_openai(resume_text, job_desc_text), "OpenAI"
        except Exception as e:
            print(f"[AI] OpenAI failed: {e}")

    # Rule-based fallback — always works
    return _summarise_rulebased(resume_text, score_data), "Auto (no API key)"
