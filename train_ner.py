"""
train_ner.py
-------------
Fine-tunes spaCy's statistical NER component to recognize a custom "SKILL"
entity label, using weakly-supervised training data generated from the
skill ontology (see generate_training_data.py).

Starting from en_core_web_sm (rather than a blank model) means the model
already has general language understanding (tok2vec representations),
so it needs relatively few examples to start generalizing skill mentions
in context — not just exact string matches.

Usage:
    python train_ner.py
"""

import random
from pathlib import Path

import spacy
from spacy.training import Example
from spacy.util import minibatch

from generate_training_data import generate_training_data

OUTPUT_DIR = Path("models/skill_ner")
N_ITER = 30


def main():
    print("Loading base model (en_core_web_sm)...")
    nlp = spacy.load("en_core_web_sm")

    if "ner" not in nlp.pipe_names:
        ner = nlp.add_pipe("ner")
    else:
        ner = nlp.get_pipe("ner")

    ner.add_label("SKILL")

    train_data = generate_training_data()
    print(f"Training on {len(train_data)} auto-labeled examples for {N_ITER} iterations...\n")

    # Only train the NER component — freeze everything else (tagger,
    # parser, tok2vec weights for other tasks) so we don't degrade the
    # model's general language abilities while teaching it a new label
    pipe_exceptions = ["ner", "trf_wordpiece", "trf_tok2vec"]
    other_pipes = [p for p in nlp.pipe_names if p not in pipe_exceptions]

    with nlp.disable_pipes(*other_pipes):
        optimizer = nlp.resume_training()

        for iteration in range(N_ITER):
            random.shuffle(train_data)
            losses = {}
            batches = minibatch(train_data, size=8)

            for batch in batches:
                examples = []
                for text, annotations in batch:
                    doc = nlp.make_doc(text)
                    examples.append(Example.from_dict(doc, annotations))
                nlp.update(examples, drop=0.3, losses=losses, sgd=optimizer)

            if (iteration + 1) % 5 == 0 or iteration == 0:
                print(f"Iteration {iteration + 1}/{N_ITER} — loss: {losses.get('ner', 0):.3f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nlp.to_disk(OUTPUT_DIR)
    print(f"\nCustom SKILL-NER model saved to '{OUTPUT_DIR}/'")

    # Quick sanity check on a held-out-style sentence not in the training corpus
    print("\nSanity check on a new sentence:")
    test_text = (
        "Looking for someone experienced in transformer-based architectures, "
        "vector databases, and cloud-native deployment on Kubernetes."
    )
    doc = nlp(test_text)
    for ent in doc.ents:
        if ent.label_ == "SKILL":
            print(f"   -> SKILL: '{ent.text}'")


if __name__ == "__main__":
    main()
