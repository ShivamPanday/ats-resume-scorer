"""
skills_data.py
----------------
A categorized skill ontology used two ways:
  1. Directly as spaCy EntityRuler patterns (exact/high-precision matches)
  2. As weak-supervision labels to auto-generate training data for a
     statistical NER model (which then generalizes beyond exact string
     matches — e.g. catching "skilled in building ML pipelines" even
     though "ML pipelines" isn't a literal entry below)

Each entry maps a skill string to a category. Categories aren't used for
scoring right now, but are kept for future use (e.g. weighting technical
skills differently from soft skills).
"""

SKILLS = {
    # Programming languages
    "python": "language", "java": "language", "javascript": "language",
    "typescript": "language", "c++": "language", "c#": "language",
    "sql": "language", "r": "language", "go": "language", "rust": "language",

    # ML / AI / Data Science
    "machine learning": "ml", "deep learning": "ml",
    "natural language processing": "ml", "nlp": "ml",
    "computer vision": "ml", "generative ai": "ml", "agentic ai": "ml",
    "model context protocol": "ml", "mcp": "ml", "llm": "ml",
    "large language models": "ml", "rag": "ml",
    "retrieval augmented generation": "ml", "reinforcement learning": "ml",
    "neural networks": "ml", "transformers": "ml", "prompt engineering": "ml",
    "data analysis": "ml", "data visualization": "ml", "data modeling": "ml",
    "statistical analysis": "ml", "statistical modeling": "ml",
    "feature engineering": "ml", "model deployment": "ml", "mlops": "ml",
    "time series forecasting": "ml", "recommendation systems": "ml",

    # Frameworks / libraries
    "tensorflow": "framework", "pytorch": "framework",
    "scikit-learn": "framework", "keras": "framework",
    "pandas": "framework", "numpy": "framework", "opencv": "framework",
    "langchain": "framework", "huggingface": "framework",
    "flask": "framework", "django": "framework", "fastapi": "framework",
    "streamlit": "framework", "react": "framework", "node.js": "framework",

    # Data / infra
    "mongodb": "database", "mysql": "database", "postgresql": "database",
    "nosql": "database", "spark": "database", "hadoop": "database",
    "airflow": "database", "data engineering": "database", "etl": "database",
    "power bi": "tool", "tableau": "tool", "excel": "tool",

    # Cloud / DevOps
    "aws": "cloud", "azure": "cloud", "gcp": "cloud", "docker": "cloud",
    "kubernetes": "cloud", "git": "cloud", "github": "cloud",
    "ci/cd": "cloud", "rest api": "cloud", "api": "cloud",

    # Soft skills
    "communication": "soft", "problem-solving": "soft",
    "problem solving": "soft", "teamwork": "soft", "leadership": "soft",
    "collaboration": "soft", "time management": "soft",
    "critical thinking": "soft", "adaptability": "soft",
}


def get_skill_list() -> list[str]:
    """Return all known skill strings, longest-first (helps pattern matching
    prefer multi-word skills like 'machine learning' over a bare 'learning')."""
    return sorted(SKILLS.keys(), key=len, reverse=True)


def get_entity_ruler_patterns() -> list[dict]:
    """Build spaCy EntityRuler pattern dicts from the skill ontology."""
    patterns = []
    for skill in SKILLS:
        # Multi-word skills need token-by-token patterns; spaCy's EntityRuler
        # supports simple phrase patterns via 'pattern': skill text directly
        # when using nlp.make_doc for phrase matching (handled in ner_model.py)
        patterns.append({"label": "SKILL", "pattern": skill})
    return patterns
