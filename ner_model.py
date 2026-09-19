"""
ner_model.py
-------------
Loads the custom-trained skill-NER model if available (see train_ner.py),
and adds an EntityRuler on top for high-precision exact-match coverage of
known skill terms the statistical model might miss. Falls back to plain
en_core_web_sm + EntityRuler only if the custom model hasn't been trained
yet, so the app still works out of the box before you run train_ner.py.
"""

from functools import lru_cache
from pathlib import Path

import spacy

from skills_data import get_entity_ruler_patterns

CUSTOM_MODEL_DIR = Path("models/skill_ner")


@lru_cache(maxsize=1)
def load_skill_nlp():
    """
    Load the best available skill-extraction pipeline:
      - Custom-trained SKILL-NER model, if it exists (models/skill_ner/)
      - Otherwise, base en_core_web_sm
    Either way, an EntityRuler is added/ensured for exact-match precision
    on known ontology terms, placed BEFORE the statistical 'ner' component
    so its high-confidence matches take priority.
    """
    if CUSTOM_MODEL_DIR.exists():
        nlp = spacy.load(CUSTOM_MODEL_DIR)
        source = "custom-trained"
    else:
        nlp = spacy.load("en_core_web_sm")
        source = "base (run train_ner.py for better accuracy)"

    if "entity_ruler" not in nlp.pipe_names:
        if "ner" in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", before="ner")
        else:
            ruler = nlp.add_pipe("entity_ruler")
        ruler.add_patterns(get_entity_ruler_patterns())

    print(f"[ner_model] Loaded skill-extraction pipeline: {source}")
    return nlp


def is_custom_model_available() -> bool:
    """Quick check (no model loading) for whether the custom-trained
    model exists on disk — used by the UI to show a status indicator."""
    return CUSTOM_MODEL_DIR.exists()


def extract_skill_entities(text: str) -> list[str]:
    """Extract unique, lowercased skill entity strings from text."""
    nlp = load_skill_nlp()
    doc = nlp(text)
    skills = {ent.text.lower().strip() for ent in doc.ents if ent.label_ == "SKILL"}
    return sorted(skills)
