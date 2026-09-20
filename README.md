# 📄 ATS Resume Scorer

An NLP-based tool that scores how well a resume matches a job description —
combining semantic similarity (Sentence-BERT embeddings) with skill
coverage from a **custom-trained NER model**, then highlights exactly
which skills from the job description are missing from the resume.
Supports scoring a single resume in detail, or **batch-scoring multiple
resumes** against one job description with a ranked comparison table.

**Live demo:** [ATS Resume Scorer App](https://ats-resume-scorer-shivampanday.streamlit.app/)

**Video walkthroughs:**
- [ATS Score Calculator and Resume Prediction using NLP](https://www.youtube.com/watch?v=EfwQTRSCS3k)
- [CV and Resume Parsing with Custom NER Training (spaCy)](https://www.youtube.com/watch?v=HJy11kOlgvk)

---

## 🧠 What this project does

1. **Parses** resumes from PDF, DOCX, or TXT into plain text
2. **Extracts skills** using a **custom-trained spaCy NER model** — not
   generic noun-chunk parsing. The model is trained via weak supervision:
   a skill ontology (`skills_data.py`) auto-labels a seed corpus
   (`training_corpus.py`), and `train_ner.py` fine-tunes spaCy's
   statistical NER component on those labels. This lets it generalize to
   skill mentions in *novel phrasing*, not just exact string matches — plus
   an `EntityRuler` layer catches exact ontology terms with full precision
   as a safety net
3. **Computes semantic similarity** between the full resume and job
   description using Sentence-BERT embeddings — this captures *meaning*,
   not just exact word matches
4. **Computes skill coverage** — what % of JD skills appear in the resume
5. Combines both into an **overall match score** per resume
6. **Single mode**: detailed matched/missing skill breakdown for one resume
7. **Batch mode**: upload several resumes against one JD — see a quick
   ranked summary (medal-style ranking by score) at the top, followed by
   the full detailed breakdown for every resume, in ranked order, all
   inline in the browser

## 🏗️ Tech Stack

- **spaCy** — custom-trained NER for skill extraction, plus EntityRuler
- **sentence-transformers** (`all-MiniLM-L6-v2`) — semantic embeddings, runs
  fully local/free, no API key needed
- **pdfplumber**, **python-docx** — resume file parsing
- **scikit-learn** — cosine similarity
- **Streamlit** — web app / deployment

## 📁 Project Structure

```
ats-resume-scorer/
├── app.py                      ← Streamlit UI (single + batch modes)
├── resume_parser.py            ← extracts text from PDF/DOCX/TXT
├── scorer.py                   ← scoring logic (semantic + skill coverage)
├── ner_model.py                ← loads custom NER model + EntityRuler
├── skills_data.py               ← skill ontology (categorized skill list)
├── training_corpus.py          ← seed sentences for weak-supervision training
├── generate_training_data.py   ← auto-labels the corpus using the ontology
├── train_ner.py                ← trains the custom SKILL-NER model
├── requirements.txt
└── README.md
```

## ⚙️ Setup

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # Mac/Linux
   python -m pip install -r requirements.txt
   ```
   This single command installs everything, **including** the spaCy English
   model — it's listed directly in `requirements.txt` as a wheel URL, so
   there's no separate `spacy download` step needed. (If it ever fails for
   your setup, run `python -m spacy download en_core_web_sm` manually as a
   fallback.)

2. **Train the custom skill-NER model (recommended, one-time):**
   ```bash
   python train_ner.py
   ```
   Takes about a minute. This fine-tunes spaCy's NER on the auto-labeled
   corpus and saves the result to `models/skill_ner/`. You'll see a loss
   value printed every 5 iterations (should generally trend down) and a
   sanity-check test at the end showing skills detected in a new sentence.

   **This step is optional but recommended** — if you skip it, the app
   still works, falling back to the base spaCy model + EntityRuler
   (exact-match only, no generalization to novel phrasing).

   To improve accuracy further, add more sentences to `training_corpus.py`
   covering skills/phrasing relevant to your target roles, then re-run
   this script.

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```
   Opens at `http://localhost:8501`. Choose **Single Resume** mode to
   score one resume in detail, or **Batch** mode to upload several resumes
   at once and get a ranked comparison table.

## 🚀 Deploying for free (Streamlit Community Cloud)

1. Run `python train_ner.py` locally first, so `models/skill_ner/` exists.
2. Push this folder to a public GitHub repo — **including** the
   `models/skill_ner/` folder (it's small, a few MB; fine to commit
   directly). Without it, the deployed app silently falls back to the less-
   accurate base model.
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, click **New app**, select this repo, set main file to `app.py`,
   and deploy. Since the spaCy model wheel is already listed in
   `requirements.txt`, Streamlit Cloud installs it automatically like any
   other dependency — no extra config needed.

## ✍️ Resume bullet (once deployed)

> Built an NLP-based ATS resume scorer with a custom-trained spaCy NER
> model for skill extraction and Sentence-BERT semantic similarity,
> supporting both single and batch resume scoring with real-time
> skill-gap analysis against job descriptions.

