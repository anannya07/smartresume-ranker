# src/config.py

import os
from dotenv import load_dotenv

load_dotenv()

# ─── API Keys ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")

# ─── Scoring Weights ───────────────────────────────────────────────────────────
WEIGHTS = {
    "semantic":   0.50,
    "keyword":    0.25,
    "experience": 0.15,
    "education":  0.10,
}

# ─── Job Level Configuration ───────────────────────────────────────────────────
JOB_LEVELS = {
    "junior": {
        "max_years": 3,
        "preferred_degrees": ["bachelor"],
        "senior_penalty": 0.15,   # penalise over-qualified
        "exp_boost": 0.05,        # small boost for having any experience
    },
    "mid": {
        "min_years": 2,
        "max_years": 6,
        "preferred_degrees": ["bachelor", "master"],
        "senior_penalty": 0.0,
        "exp_boost": 0.10,
    },
    "senior": {
        "min_years": 5,
        "preferred_degrees": ["master", "phd", "bachelor"],
        "senior_penalty": 0.0,
        "exp_boost": 0.15,
    },
}

# ─── Broad Technology Skill Categories ────────────────────────────────────────
# Used to supplement dynamic TF-IDF extraction from JDs
SKILL_CATEGORIES = {
    "frontend":   ["react", "vue", "angular", "html", "css", "javascript", "typescript", "nextjs", "svelte"],
    "backend":    ["node.js", "django", "flask", "fastapi", "express", "spring", "laravel", "ruby on rails"],
    "database":   ["sql", "mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle", "dynamodb"],
    "cloud":      ["aws", "azure", "gcp", "heroku", "docker", "kubernetes", "terraform", "ci/cd"],
    "ml":         ["python", "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy", "keras", "nlp"],
    "devops":     ["git", "github", "gitlab", "jenkins", "ansible", "linux", "bash", "agile", "scrum"],
    "mobile":     ["android", "ios", "flutter", "react native", "kotlin", "swift"],
    "data":       ["tableau", "power bi", "spark", "hadoop", "airflow", "dbt", "looker"],
}

EDUCATION_TIERS = {
    "phd":       1.0,
    "doctorate": 1.0,
    "master":    0.85,
    "mba":       0.80,
    "bachelor":  0.70,
    "associate": 0.50,
    "diploma":   0.40,
    "bootcamp":  0.30,
}

# ─── Resume Section Keywords ───────────────────────────────────────────────────
SECTION_HEADERS = {
    "experience":  ["experience", "work experience", "employment", "professional experience", "career history"],
    "education":   ["education", "academic background", "qualifications", "degrees"],
    "skills":      ["skills", "technical skills", "competencies", "technologies", "tools"],
    "projects":    ["projects", "personal projects", "portfolio", "notable projects"],
    "certifications": ["certifications", "certificates", "licenses", "awards"],
}

# ─── App UI Settings ───────────────────────────────────────────────────────────
APP_TITLE         = "SmartResume Ranker"
APP_SUBTITLE      = "ML + GenAI powered resume screening"
MAX_RESUME_CHARS  = 3000   # chars sent to AI model
TOP_N_KEYWORDS    = 20     # keywords extracted from JD via TF-IDF
