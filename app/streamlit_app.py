"""
app/streamlit_app.py

Main Streamlit dashboard for the AI Resume Screener.

Layout:
- Left: paste/upload job description
- Right: bulk upload resumes (PDF/DOCX)
- Below: ranked results table, Plotly bar chart, expandable skill
  breakdown per candidate, CSV export

Run from project root with:  streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# Allow imports from src/ when running this file directly via `streamlit run`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.parser import parse_document
from src.preprocess import clean_text
from src.embeddings import embed_text, embed_batch
from src.vector_index import ResumeVectorIndex
from src.skills_data import extract_skills_from_text

st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("AI Resume Screener")
st.caption("Upload a job description and resumes to get semantic match scores -- powered by sentence embeddings, not just keyword matching.")

# --- Layout: JD input on the left, resume upload on the right ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Job Description")
    jd_input_method = st.radio("Input method", ["Paste text", "Upload file"], horizontal=True)

    jd_text = ""
    if jd_input_method == "Paste text":
        jd_text = st.text_area("Paste the job description here", height=250)
    else:
        jd_file = st.file_uploader("Upload JD (PDF or DOCX)", type=["pdf", "docx"])
        if jd_file is not None:
            parsed_jd = parse_document(jd_file.read(), jd_file.name)
            if parsed_jd.is_usable:
                jd_text = parsed_jd.raw_text
                st.success(f"Loaded {parsed_jd.char_count} characters from {jd_file.name}")
            else:
                st.error(f"Could not read file: {parsed_jd.error_message}")

with col2:
    st.subheader("Resumes")
    resume_files = st.file_uploader(
        "Upload up to 20 resumes (PDF or DOCX)",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )
    if resume_files:
        if len(resume_files) > 20:
            st.warning(f"You uploaded {len(resume_files)} files -- only the first 20 will be processed.")
            resume_files = resume_files[:20]
        st.info(f"{len(resume_files)} resume(s) ready to screen.")

# --- Run screening ---
run_clicked = st.button("Screen Resumes", type="primary", disabled=not (jd_text.strip() and resume_files))

if run_clicked:
    with st.spinner("Parsing resumes..."):
        filenames, cleaned_texts, skip_messages = [], [], []
        for f in resume_files:
            parsed = parse_document(f.getvalue(), f.name)
            if parsed.is_usable:
                filenames.append(parsed.filename)
                cleaned_texts.append(clean_text(parsed.raw_text))
            else:
                skip_messages.append(f"{parsed.filename}: {parsed.status.value}")

    for msg in skip_messages:
        st.warning(f"Skipped unreadable file -- {msg}")

    if not filenames:
        st.error("None of the uploaded resumes could be read. Please check the files and try again.")
    else:
        with st.spinner("Generating embeddings and scoring candidates..."):
            jd_clean = clean_text(jd_text)
            jd_embedding = embed_text(jd_clean)
            jd_skills = set(extract_skills_from_text(jd_clean))

            resume_embeddings = embed_batch(cleaned_texts)

            index = ResumeVectorIndex(embedding_dim=resume_embeddings.shape[1])
            index.build(filenames, resume_embeddings)
            ranked = index.search(jd_embedding)

            text_by_filename = dict(zip(filenames, cleaned_texts))

            rows = []
            for filename, semantic_score in ranked:
                resume_skills = set(extract_skills_from_text(text_by_filename[filename]))
                matched = sorted(jd_skills & resume_skills)
                missing = sorted(jd_skills - resume_skills)
                keyword_score = (len(matched) / len(jd_skills) * 100) if jd_skills else semantic_score
                final_score = round(semantic_score * 0.7 + keyword_score * 0.3, 2)

                rows.append({
                    "Filename": filename,
                    "Match %": final_score,
                    "Semantic %": semantic_score,
                    "Keyword %": round(keyword_score, 2),
                    "Matched Skills": ", ".join(matched) if matched else "(none)",
                    "Missing Skills": ", ".join(missing) if missing else "(none)",
                })

            df = pd.DataFrame(rows).sort_values("Match %", ascending=False).reset_index(drop=True)
            df.index += 1  # 1-based rank for display

        st.session_state["results_df"] = df

# --- Display results, if available ---
if "results_df" in st.session_state:
    df = st.session_state["results_df"]

    st.divider()
    st.subheader("Ranked Results")

    display_df = df[["Filename", "Match %", "Semantic %", "Keyword %"]]
    st.dataframe(display_df, use_container_width=True)

    st.subheader("Candidate Ranking Chart")
    fig = px.bar(
        df.sort_values("Match %", ascending=True),
        x="Match %",
        y="Filename",
        orientation="h",
        color="Match %",
        color_continuous_scale="Blues",
        text="Match %",
    )
    fig.update_layout(height=max(300, 40 * len(df)), yaxis_title="", xaxis_title="Match %")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Candidate Breakdown")
    for _, row in df.iterrows():
        with st.expander(f"{row['Filename']} -- {row['Match %']}% match"):
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Semantic Score", f"{row['Semantic %']}%")
            with c2:
                st.metric("Keyword Score", f"{row['Keyword %']}%")

            st.markdown(f"**Matched skills:** {row['Matched Skills']}")
            missing = row["Missing Skills"]
            if missing != "(none)":
                st.markdown(f"**Missing skills:** :red[{missing}]")
            else:
                st.markdown("**Missing skills:** (none)")

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Results as CSV",
        data=csv,
        file_name="resume_screening_results.csv",
        mime="text/csv",
    )