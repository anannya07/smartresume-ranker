# src/app.py

import streamlit as st
import os
from dotenv import load_dotenv
from pdf_parser import extract_text_from_pdf
from embeddings import weighted_resume_score, compute_similarity

# -------------------------
# Load OpenAI key from .env
# -------------------------
load_dotenv()
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Optional check
if client.api_key is None:
    st.error("OpenAI API key not found. Please set it in .env file")
    st.stop()
else:
    st.write("✅ OpenAI key loaded successfully")  # Debug line

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Resume Ranker", layout="wide")
st.title("📄 Resume Ranker with ML & GenAI")

# Upload multiple resumes
uploaded_files = st.file_uploader(
    "Upload Resume PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

# Input Job Description
job_desc_text = st.text_area("Paste Job Description Here", height=200)

# Select Job Level
job_level = st.selectbox("Job Level", ["junior", "mid", "senior"], index=0)

# Button: Rank Resumes
if st.button("Rank Resumes") and uploaded_files and job_desc_text:
    results = []

    for file in uploaded_files:
        resume_text = extract_text_from_pdf(file)

        # Skip empty resumes
        if not resume_text.strip():
            results.append((file.name, 0, "No extractable text"))
            continue

        # Compute weighted score
        score = weighted_resume_score(resume_text, job_desc_text, job_level=job_level)

        # -------------------------
        # GenAI summary using gpt-3.5-turbo
        # -------------------------
        summary_text = "GenAI summary unavailable"
        try:
            truncated_text = resume_text[:2000]  # Truncate to avoid token limits

            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Summarize this resume concisely for hiring purposes."},
                    {"role": "user", "content": truncated_text}
                ]
            )
            summary_text = response.choices[0].message.content

        except Exception as e:
            st.error(f"⚠️ GenAI request failed for {file.name}: {e}")

        results.append((file.name, score, summary_text))

    # Sort results by score descending
    results.sort(key=lambda x: x[1], reverse=True)

    # -------------------------
    # Display ranked resumes
    # -------------------------
    st.subheader("📊 Ranked Resumes")
    for name, score, summary in results:
        st.markdown(f"**{name}** — Weighted Score: {score:.2f}")
        st.markdown(f"Summary: {summary}")
        st.markdown("---")
