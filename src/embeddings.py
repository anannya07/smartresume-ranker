# src/embeddings.py

import re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

from config import WEIGHTS, JOB_LEVELS, SKILL_CATEGORIES, TOP_N_KEYWORDS

# ─── Load SBERT model once (cached) ───────────────────────────────────────────
_model = SentenceTransformer("all-MiniLM-L6-v2")


def get_embedding(text: str) -> np.ndarray:
    return _model.encode(text)


def compute_semantic_similarity(resume_text: str, job_desc_text: str) -> float:
    """Cosine similarity between SBERT embeddings of resume and JD."""
    r_vec = get_embedding(resume_text)
    j_vec = get_embedding(job_desc_text)
    return float(cosine_similarity([r_vec], [j_vec])[0][0])


# ─── Dynamic keyword extraction from JD ───────────────────────────────────────

def _build_skill_pool() -> set:
    """Flatten all known skill categories into one set."""
    pool = set()
    for skills in SKILL_CATEGORIES.values():
        pool.update(skills)
    return pool


_SKILL_POOL = _build_skill_pool()


def extract_jd_keywords(job_desc_text: str, top_n: int = TOP_N_KEYWORDS) -> list:
    """
    Extract the most relevant technical keywords from a JD using TF-IDF,
    then filter against our known skill pool + any remaining top tokens.
    """
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=200,
        )
        vectorizer.fit([job_desc_text])
        feature_names = vectorizer.get_feature_names_out()
        scores = vectorizer.transform([job_desc_text]).toarray()[0]
        ranked = sorted(zip(feature_names, scores), key=lambda x: x[1], reverse=True)

        # Prefer skills from our known pool, but also include high-TF-IDF tokens
        known   = [kw for kw, _ in ranked if kw.lower() in _SKILL_POOL][:top_n]
        unknown = [kw for kw, _ in ranked if kw.lower() not in _SKILL_POOL][:max(0, top_n - len(known))]
        return list(dict.fromkeys(known + unknown))          # preserve order, no dups
    except Exception:
        return []


def compute_keyword_score(resume_text: str, keywords: list) -> tuple[float, list, list]:
    """
    Returns (normalised_score, matched_keywords, missing_keywords).
    """
    if not keywords:
        return 0.0, [], []
    resume_lower = resume_text.lower()
    matched = [kw for kw in keywords if kw.lower() in resume_lower]
    missing = [kw for kw in keywords if kw.lower() not in resume_lower]
    score = len(matched) / len(keywords)
    return score, matched, missing


# ─── Experience scoring ────────────────────────────────────────────────────────

def compute_experience_score(years_exp: float, job_level: str) -> float:
    """
    Returns a 0-1 score representing how well years-of-experience fits the level.
    """
    cfg = JOB_LEVELS.get(job_level, JOB_LEVELS["mid"])
    min_y = cfg.get("min_years", 0)
    max_y = cfg.get("max_years", 99)

    if years_exp == 0:
        return 0.3   # unknown experience — neutral-low score

    if min_y <= years_exp <= max_y:
        return 1.0   # perfect fit

    if years_exp < min_y:
        # Under-qualified — scale down smoothly
        return max(0.0, years_exp / max(min_y, 1))

    # Over-qualified for junior
    if job_level == "junior":
        return max(0.4, 1.0 - 0.1 * (years_exp - max_y))

    return min(1.0, 0.85 + 0.03 * (years_exp - max_y))   # senior bonus


# ─── Master scoring function ───────────────────────────────────────────────────

def weighted_resume_score(
    resume_data: dict,
    job_desc_text: str,
    job_level: str = "junior",
    jd_keywords: list | None = None,
) -> dict:
    """
    Computes a multi-dimensional weighted score for a single resume.

    Parameters
    ----------
    resume_data   : dict returned by resume_parser.parse_resume()
    job_desc_text : raw job description text
    job_level     : "junior" | "mid" | "senior"
    jd_keywords   : pre-extracted JD keywords (pass once, reuse for all resumes)

    Returns
    -------
    dict with keys: total, semantic, keyword, experience, education,
                    matched_keywords, missing_keywords
    """
    resume_text = resume_data["text"]

    # Lazy keyword extraction (caller should pre-compute and cache)
    if jd_keywords is None:
        jd_keywords = extract_jd_keywords(job_desc_text)

    # 1. Semantic similarity
    sem = compute_semantic_similarity(resume_text, job_desc_text)

    # 2. Dynamic keyword matching
    kw_score, matched, missing = compute_keyword_score(resume_text, jd_keywords)

    # 3. Experience score
    exp_score = compute_experience_score(resume_data["years_experience"], job_level)

    # 4. Education + section completeness combined
    edu = (resume_data["education_score"] * 0.6 + resume_data["completeness_score"] * 0.4)

    # 5. Weighted total
    w = WEIGHTS
    total = (
        w["semantic"]   * sem       +
        w["keyword"]    * kw_score  +
        w["experience"] * exp_score +
        w["education"]  * edu
    )
    total = float(np.clip(total, 0.0, 1.0))

    return {
        "total":            round(total, 4),
        "semantic":         round(sem, 4),
        "keyword":          round(kw_score, 4),
        "experience":       round(exp_score, 4),
        "education":        round(edu, 4),
        "matched_keywords": matched,
        "missing_keywords": missing,
    }


# ─── Backward-compat shim ─────────────────────────────────────────────────────
def compute_similarity(resume_text: str, job_desc_text: str) -> float:
    return compute_semantic_similarity(resume_text, job_desc_text)
