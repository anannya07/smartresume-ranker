from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Load pre-trained Sentence-BERT model
model = SentenceTransformer('all-MiniLM-L6-v2')  # small, fast, good for semantic similarity

def get_embedding(text):
    """
    Converts text to a vector embedding using Sentence-BERT
    """
    return model.encode(text)

def compute_similarity(resume_text, job_desc_text):
    """
    Returns cosine similarity between resume and job description
    """
    resume_vec = get_embedding(resume_text)
    job_vec = get_embedding(job_desc_text)
    similarity = cosine_similarity([resume_vec], [job_vec])[0][0]
    return similarity

def weighted_resume_score(resume_text, job_desc_text, job_level="junior"):
    """
    Combines semantic similarity with keyword matching and experience adjustment
    """
    # 1️⃣ Semantic similarity
    sem_score = compute_similarity(resume_text, job_desc_text)

    # 2️⃣ Keyword matching (skills from job description)
    skills = ["react", "node.js", "sql", "git", "github", "agile", "aws", "heroku"]
    resume_lower = resume_text.lower()
    skill_matches = sum(1 for skill in skills if skill in resume_lower)
    skill_score = skill_matches / len(skills)  # normalized 0-1

    # 3️⃣ Cloud experience bonus
    cloud_terms = ["aws", "heroku"]
    cloud_bonus = sum(1 for term in cloud_terms if term in resume_lower) / len(cloud_terms)

    # 4️⃣ Experience adjustment
    exp_penalty = 0
    if job_level.lower() == "junior":
        senior_terms = ["senior", "5+ years", "lead", "manager"]
        if any(term in resume_lower for term in senior_terms):
            exp_penalty = 0.2  # reduce 20%

    # Combine scores
    weighted_score = (0.6 * sem_score) + (0.3 * skill_score) + (0.1 * cloud_bonus) - exp_penalty
    weighted_score = max(0, min(1, weighted_score))  # clamp between 0 and 1
    return weighted_score
