"""
app.py
------
Streamlit app: score resumes against a job description.

Two modes:
  - Single: upload one resume, see detailed matched/missing keywords
  - Batch: upload multiple resumes against one JD, get a ranked
    comparison table (useful if you're comparing your resume across
    several tailored versions, or a recruiter comparing candidates)

Run locally:
    streamlit run app.py
"""

import streamlit as st

from resume_parser import extract_text
from scorer import score_resume, score_multiple_resumes
from ner_model import is_custom_model_available

st.set_page_config(page_title="ATS Resume Scorer", page_icon="📄", layout="centered")


def render_single_result(results: dict):
    score = results["overall_score"]
    if score >= 75:
        st.success(f"### Overall Match Score: {score}%  ✅")
    elif score >= 50:
        st.warning(f"### Overall Match Score: {score}%  ⚠️")
    else:
        st.error(f"### Overall Match Score: {score}%  ❌")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Semantic Similarity", f"{results['semantic_score']}%")
    with col2:
        st.metric("Keyword Coverage", f"{results['keyword_coverage']}%")

    st.divider()

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("✅ Matched Skills")
        if results["matched_keywords"]:
            for kw in results["matched_keywords"]:
                st.write(f"- {kw}")
        else:
            st.write("_None found_")

    with col4:
        st.subheader("❌ Missing Skills")
        if results["missing_keywords"]:
            for kw in results["missing_keywords"]:
                st.write(f"- {kw}")
        else:
            st.write("_None — great coverage!_")

    st.divider()
    st.info(
        "💡 Tip: Don't just stuff missing keywords in verbatim if they "
        "don't reflect real experience. Instead, check if you genuinely "
        "have relevant experience worded differently, and align your "
        "phrasing with the job description where honest to do so."
    )


def single_mode():
    uploaded_file = st.file_uploader(
        "Upload your resume", type=["pdf", "docx", "txt"]
    )
    jd_text = st.text_area(
        "Paste the job description here",
        height=220,
        placeholder="Paste the full job description text...",
    )

    if st.button("Score My Resume", type="primary", use_container_width=True):
        if not uploaded_file:
            st.warning("Please upload a resume file first.")
            return
        if not jd_text.strip():
            st.warning("Please paste a job description.")
            return

        with st.spinner("Analyzing resume against job description..."):
            try:
                resume_text = extract_text(uploaded_file.getvalue(), uploaded_file.name)
            except ValueError as e:
                st.error(str(e))
                return

            if not resume_text.strip():
                st.error(
                    "Couldn't extract any text from that file. If it's a "
                    "scanned/image-based PDF, try converting it to text first."
                )
                return

            results = score_resume(resume_text, jd_text)

        st.divider()
        render_single_result(results)


def batch_mode():
    uploaded_files = st.file_uploader(
        "Upload multiple resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    jd_text = st.text_area(
        "Paste the job description here (compared against every resume)",
        height=220,
        placeholder="Paste the full job description text...",
    )

    if st.button("Score All Resumes", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one resume file.")
            return
        if not jd_text.strip():
            st.warning("Please paste a job description.")
            return

        resumes = []
        with st.spinner(f"Extracting text from {len(uploaded_files)} resume(s)..."):
            for f in uploaded_files:
                try:
                    text = extract_text(f.getvalue(), f.name)
                except ValueError as e:
                    st.error(f"{f.name}: {e}")
                    continue
                if text.strip():
                    resumes.append((f.name, text))
                else:
                    st.warning(f"{f.name}: no text could be extracted — skipped.")

        if not resumes:
            st.error("No resumes could be processed.")
            return

        with st.spinner(f"Scoring {len(resumes)} resume(s) against the job description..."):
            results = score_multiple_resumes(resumes, jd_text)

        # --- 1. Ranked summary, all resumes at a glance ---
        st.divider()
        st.subheader(f"📊 Ranked Results ({len(results)} resumes)")

        for i, r in enumerate(results):
            score = r["overall_score"]
            medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"#{i + 1}"
            rank_col, name_col, score_col = st.columns([1, 4, 2])
            with rank_col:
                st.write(f"**{medal}**")
            with name_col:
                st.write(f"**{r['filename']}**")
            with score_col:
                if score >= 75:
                    st.success(f"{score}%")
                elif score >= 50:
                    st.warning(f"{score}%")
                else:
                    st.error(f"{score}%")

        # --- 2. Full detail for each resume, in ranked order, always visible ---
        st.divider()
        st.header("🔍 Detailed Results")

        for i, r in enumerate(results):
            st.divider()
            st.subheader(f"Resume #{i + 1}: {r['filename']}")
            render_single_result(r)


def main():
    st.title("📄 ATS Resume Scorer")
    st.write(
        "See how well a resume matches a job description — an overall "
        "score, semantic similarity, and exactly which skills are missing."
    )

    if is_custom_model_available():
        st.caption("✅ Using your custom-trained skill-NER model")
    else:
        st.caption(
            "⚠️ Using the base spaCy model (exact-match only). "
            "Run `python train_ner.py` for better skill detection."
        )

    mode = st.radio(
        "Mode",
        ["Single Resume", "Batch (Multiple Resumes)"],
        horizontal=True,
    )

    st.divider()

    if mode == "Single Resume":
        single_mode()
    else:
        batch_mode()


if __name__ == "__main__":
    main()
