from embeddings import weighted_resume_score
from pdf_parser import extract_text_from_pdf
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# List of resumes (PDFs)
resumes = ["Resume2.pdf", "Resume3.pdf"]

# Job Description for testing
job_desc_text = """
Role: Junior to Mid-Level Full Stack Developer

Key Requirements:

Proficiency in React, Node.js, and SQL.

Experience with Git/GitHub and Agile workflows.

Strong problem-solving skills and ability to work in a team.

Understanding of RESTful APIs and cloud deployment (AWS/Heroku).
"""

print("\n=== Resume Ranking ===\n")

for resume_file in resumes:
    resume_path = os.path.join(BASE_DIR, "data", "resumes", resume_file)
    with open(resume_path, "rb") as f:
        resume_text = extract_text_from_pdf(f)

    if len(resume_text.strip()) == 0:
        print(f"{resume_file}: No extractable text found, skipped.")
        continue

    score = weighted_resume_score(resume_text, job_desc_text, job_level="junior")
    print(f"{resume_file}: Weighted Score = {score:.2f}")

