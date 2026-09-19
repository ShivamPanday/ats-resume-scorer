"""
generate_training_data.py
---------------------------
Auto-labels the seed corpus (training_corpus.py) using the skill ontology
(skills_data.py) to produce weakly-supervised NER training examples in
spaCy's training format: (text, {"entities": [(start, end, "SKILL"), ...]})

This is "weak supervision" — labels come from string matching, not human
annotation. It's a practical, zero-cost way to bootstrap a custom NER
model. For higher accuracy, these auto-labels could later be manually
corrected, or more sentences added to the corpus.
"""

import re

from skills_data import get_skill_list
from training_corpus import CORPUS


def _find_skill_spans(text: str, skills: list[str]) -> list[tuple[int, int, str]]:
    """
    Find non-overlapping character spans in `text` matching any skill,
    preferring longer skill matches first (so "machine learning" wins over
    a bare "learning" match, if both were in the ontology).
    """
    spans = []
    occupied = [False] * len(text)
    text_lower = text.lower()

    for skill in skills:  # already sorted longest-first by get_skill_list()
        for match in re.finditer(re.escape(skill), text_lower):
            start, end = match.start(), match.end()

            # Skip if this overlaps a span we've already claimed
            if any(occupied[start:end]):
                continue

            # Require word boundaries so "r" doesn't match inside "learning"
            before_ok = start == 0 or not text[start - 1].isalnum()
            after_ok = end == len(text) or not text[end].isalnum()
            if not (before_ok and after_ok):
                continue

            spans.append((start, end, "SKILL"))
            for i in range(start, end):
                occupied[i] = True

    return sorted(spans, key=lambda s: s[0])


def generate_training_data() -> list[tuple[str, dict]]:
    """Return a list of (text, {"entities": [...]}) examples for spaCy training."""
    skills = get_skill_list()
    examples = []

    for sentence in CORPUS:
        spans = _find_skill_spans(sentence, skills)
        if spans:  # only keep sentences where at least one skill was found
            examples.append((sentence, {"entities": spans}))

    return examples


if __name__ == "__main__":
    # Quick sanity check when run directly
    data = generate_training_data()
    print(f"Generated {len(data)} labeled training examples from {len(CORPUS)} sentences.\n")
    for text, ann in data[:5]:
        print(text)
        for start, end, label in ann["entities"]:
            print(f"   -> {label}: '{text[start:end]}'")
        print()
