"""
scorer.py
----------
Core ATS scoring logic:
  1. Semantic similarity between resume and job description (Sentence-BERT embeddings)
  2. Keyword coverage: which JD skills appear in the resume, and which are missing —
     using the custom-trained skill-NER model (see ner_model.py, train_ner.py)
  3. A combined overall match score
"""

import re
from functools import lru_cache

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from ner_model import extract_skill_entities


@lru_cache(maxsize=1)
def _load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_keywords(text: str, top_n: int = 40) -> list[str]:
    """
    Extract skill keywords from text using the custom NER pipeline
    (statistical model + EntityRuler — see ner_model.py). This catches
    both exact ontology matches and skill mentions in novel phrasing that
    the trained model has learned to generalize to.
    """
    text_clean = _clean_text(text)
    skills = extract_skill_entities(text_clean)
    return skills[:top_n] if len(skills) > top_n else skills


def compute_semantic_similarity(resume_text: str, jd_text: str) -> float:
    """Cosine similarity between resume and JD embeddings, as a 0-100 score."""
    model = _load_embedding_model()
    embeddings = model.encode([resume_text, jd_text])
    sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
    return round(float(sim) * 100, 1)


def compare_keywords(resume_text: str, jd_text: str):
    """
    Returns (matched, missing) keyword lists — JD skills found in the
    resume vs. JD skills absent from it.

    A JD skill counts as "matched" if either:
      - the NER pipeline also detected it as a skill entity in the resume, or
      - it appears as a literal substring in the resume text
    (the substring check is a safety net for skills the NER model hasn't
    learned to generalize to yet — see train_ner.py to improve coverage)
    """
    jd_keywords = extract_keywords(jd_text, top_n=40)
    resume_skills = set(extract_keywords(resume_text, top_n=100))
    resume_lower = _clean_text(resume_text).lower()

    matched = [
        kw for kw in jd_keywords
        if kw in resume_skills or kw in resume_lower
    ]
    missing = [kw for kw in jd_keywords if kw not in matched]

    return matched, missing


def score_resume(resume_text: str, jd_text: str) -> dict:
    """Run the full scoring pipeline and return a results dictionary."""
    semantic_score = compute_semantic_similarity(resume_text, jd_text)
    matched, missing = compare_keywords(resume_text, jd_text)

    total_kw = len(matched) + len(missing)
    keyword_coverage = round((len(matched) / total_kw) * 100, 1) if total_kw else 0.0

    # Weighted overall score: semantic similarity captures context/meaning,
    # keyword coverage captures literal ATS-style keyword matching
    overall_score = round(0.5 * semantic_score + 0.5 * keyword_coverage, 1)

    return {
        "overall_score": overall_score,
        "semantic_score": semantic_score,
        "keyword_coverage": keyword_coverage,
        "matched_keywords": matched,
        "missing_keywords": missing,
    }


def score_multiple_resumes(resumes: list[tuple[str, str]], jd_text: str) -> list[dict]:
    """
    Batch-score multiple resumes against a single job description.

    Args:
        resumes: list of (filename, resume_text) tuples
        jd_text: the job description text, shared across all resumes

    Returns:
        list of result dicts (each including 'filename'), sorted by
        overall_score descending — best match first.
    """
    results = []
    for filename, resume_text in resumes:
        result = score_resume(resume_text, jd_text)
        result["filename"] = filename
        results.append(result)

    results.sort(key=lambda r: r["overall_score"], reverse=True)
    return results
