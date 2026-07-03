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
from src.scoring import MatchResult
from src.rag_assistant import (
    build_context_block,
    generate_advice,
    check_groundedness,
    OllamaConnectionError,
    AdviceGenerationError,
)

st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("AI Resume Screener")

tab_screener, tab_advisor = st.tabs(["Resume Screener", "AI Career Advisor"])

with tab_screener:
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
            # Cached for the AI Career Advisor tab, so it can build a
            # ContextBlock without re-parsing/re-uploading resumes.
            st.session_state["resume_texts"] = text_by_filename
            st.session_state["jd_clean"] = jd_clean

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

with tab_advisor:
    st.caption(
        "Generate a grounded gap analysis, interview questions, and resume "
        "rewrite suggestions for a screened candidate -- powered by a local "
        "LLM (Ollama) with a groundedness check that flags any skill "
        "mentioned that isn't backed by the actual match evidence."
    )

    if "results_df" not in st.session_state:
        st.info("Screen some resumes first in the **Resume Screener** tab -- advice generation needs a match result to ground itself in.")
    else:
        df = st.session_state["results_df"]
        resume_texts = st.session_state["resume_texts"]
        jd_clean = st.session_state["jd_clean"]

        for _, row in df.iterrows():
            filename = row["Filename"]
            advice_key = f"advice_{filename}"

            with st.expander(f"{filename} -- {row['Match %']}% match"):
                if st.button("Generate Advice", key=f"btn_{filename}"):
                    matched = [] if row["Matched Skills"] == "(none)" else row["Matched Skills"].split(", ")
                    missing = [] if row["Missing Skills"] == "(none)" else row["Missing Skills"].split(", ")

                    match_result = MatchResult(
                        filename=filename,
                        semantic_score=row["Semantic %"],
                        keyword_score=row["Keyword %"],
                        final_score=row["Match %"],
                        matched_skills=matched,
                        missing_skills=missing,
                    )
                    context = build_context_block(match_result, jd_clean, resume_texts[filename])

                    with st.spinner("Generating advice via local LLM -- this may take a bit..."):
                        try:
                            advice = generate_advice(context)
                            groundedness = check_groundedness(context, advice)
                            st.session_state[advice_key] = {"advice": advice, "groundedness": groundedness}
                        except OllamaConnectionError as exc:
                            st.error(f"Could not reach Ollama: {exc}")
                        except AdviceGenerationError as exc:
                            st.error(f"The model's response couldn't be parsed as valid advice: {exc}")

                if advice_key in st.session_state:
                    cached = st.session_state[advice_key]
                    advice = cached["advice"]
                    groundedness = cached["groundedness"]

                    if groundedness.is_grounded:
                        st.success("Groundedness check passed -- every skill mentioned traces back to the retrieved match evidence.")
                    else:
                        st.warning(
                            "Groundedness check flagged possible unverified skill(s): "
                            f"{', '.join(groundedness.unverified_skills)}. "
                            "Treat those specific mentions with caution -- they weren't confirmed present in the matched/missing skill evidence."
                        )

                    st.markdown("#### Gap Analysis")
                    gap = advice["gap_analysis"]
                    st.write(gap["summary"])
                    if gap["missing_skill_gaps"]:
                        for g in gap["missing_skill_gaps"]:
                            st.markdown(f"- **{g['skill']}** -- {g['why_it_matters']} _{g['how_to_address']}_")
                    else:
                        st.write("No skill gaps identified.")

                    st.markdown("#### Interview Questions")
                    for q in advice["interview_questions"]:
                        st.markdown(f"- **{q['question']}** _(probes: {q['related_skill']})_ -- {q['purpose']}")

                    st.markdown("#### Resume Suggestions")
                    for s in advice["resume_suggestions"]:
                        st.markdown(f"- **{s['area']}**: {s['suggestion']} _{s['rationale']}_")