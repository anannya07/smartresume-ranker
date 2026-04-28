# src/resume_parser.py

import re
import pdfplumber
from config import SECTION_HEADERS, EDUCATION_TIERS


def extract_text_from_pdf(pdf_file) -> str:
    """Extract raw text from a PDF file object or path."""
    text = ""
    try:
        with pdfplumber.open(pdf_file) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"[PDF Parser] Extraction error: {e}")
        return ""
    return text.strip()


def detect_sections(text: str) -> dict:
    """
    Detect which standard resume sections are present.
    Returns a dict: { section_name -> bool }
    """
    text_lower = text.lower()
    found = {}
    for section, keywords in SECTION_HEADERS.items():
        found[section] = any(kw in text_lower for kw in keywords)
    return found


def extract_years_of_experience(text: str) -> float:
    """
    Try to extract an estimated years-of-experience figure from resume text.
    Returns a float (0.0 if not found).
    """
    patterns = [
        r"(\d+)\+?\s*years?\s+of\s+(?:professional\s+)?experience",
        r"(\d+)\+?\s*years?\s+(?:in|of|working)",
        r"experience\s+of\s+(\d+)\+?\s*years?",
        r"(\d+)\+?\s*(?:yr|yrs)\.?\s+of\s+experience",
    ]
    for pattern in patterns:
        match = re.search(pattern, text.lower())
        if match:
            return float(match.group(1))
    return 0.0


def extract_education_level(text: str) -> float:
    """
    Returns a 0-1 score representing the highest detected education level.
    """
    text_lower = text.lower()
    best_score = 0.0
    for degree, score in EDUCATION_TIERS.items():
        if degree in text_lower and score > best_score:
            best_score = score
    return best_score


def section_completeness_score(sections: dict) -> float:
    """
    Returns a 0-1 score based on how many key sections are present.
    """
    key_sections = ["experience", "education", "skills"]
    bonus_sections = ["projects", "certifications"]
    base = sum(1 for s in key_sections if sections.get(s, False)) / len(key_sections)
    bonus = sum(0.05 for s in bonus_sections if sections.get(s, False))
    return min(1.0, base + bonus)


def parse_resume(pdf_file) -> dict:
    """
    Full resume parse — returns a structured dict with all extracted info.
    """
    text = extract_text_from_pdf(pdf_file)
    sections = detect_sections(text)
    years_exp = extract_years_of_experience(text)
    edu_score = extract_education_level(text)
    completeness = section_completeness_score(sections)

    return {
        "text": text,
        "sections": sections,
        "years_experience": years_exp,
        "education_score": edu_score,
        "completeness_score": completeness,
    }
