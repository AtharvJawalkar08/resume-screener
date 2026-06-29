---
title: AI Resume Screener
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.58.0
app_file: app.py
pinned: false
---
# AI Resume Screener

> Upload a job description and multiple resumes — get each one ranked by semantic match score with a clear explanation of *why*.

<!-- Replace this line with your demo GIF once recorded -->
<!-- ![Demo](demo.gif) -->

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)](https://fastapi.tiangolo.com/)
[![sentence-transformers](https://img.shields.io/badge/sentence--transformers-MiniLM--L6--v2-orange)](https://www.sbert.net/)

## The problem

Keyword-matching resume scanners miss good candidates who describe their experience differently than the job posting does. A resume that says *"built scalable APIs"* should match a JD asking for *"REST API development"* — but a literal keyword scanner won't see the connection. This tool uses sentence embeddings to compare resumes and job descriptions on **meaning**, not just shared words, while still surfacing concrete matched/missing skills so the score is explainable, not a black box.

## How it works

1. **Parse** — extracts raw text from uploaded PDF/DOCX resumes and job descriptions
2. **Clean** — normalizes whitespace and formatting noise with spaCy
3. **Embed** — converts JD and resume text into dense vectors using `all-MiniLM-L6-v2` (sentence-transformers)
4. **Index & search** — stores resume embeddings in a FAISS vector index, queries it with the JD embedding for fast cosine-similarity ranking
5. **Explain** — extracts skill keywords from both JD and resume text, reports matched vs. missing skills
6. **Score** — combines semantic similarity (70%) and keyword overlap (30%) into one final match score
7. **Display** — ranked table, Plotly bar chart, expandable per-candidate breakdown, CSV export

## Tech stack

| Layer | Tools |
|---|---|
| Core ML/NLP | `sentence-transformers`, `FAISS`, `spaCy`, `scikit-learn` |
| Backend | `FastAPI`, `PyMuPDF`, `python-docx`, `pydantic` |
| Frontend | `Streamlit`, `Plotly`, `pandas` |
| Deployment | Hugging Face Spaces |

## Architecture

The scoring engine (`src/`) is fully decoupled from the interface layer (`app/`). Both the Streamlit dashboard and the FastAPI REST API call the same underlying parsing, embedding, and scoring logic — so the core engine has exactly one implementation, tested once, used by two different clients.

```
src/
  models.py       — shared data schemas
  parser.py       — PDF/DOCX text extraction
  preprocess.py   — text cleaning
  embeddings.py   — sentence-transformer embeddings + cosine similarity
  skills_data.py  — skill vocabulary + keyword extraction
  vector_index.py — FAISS index build/search
  scoring.py      — weighted semantic + keyword scoring

app/
  streamlit_app.py — interactive dashboard
  fastapi_app.py   — REST API (POST /screen)
```

## Running locally

```bash
git clone https://github.com/AtharvJawalkar08/resume-screener.git
cd resume-screener
python -m venv .venv
.venv\Scripts\Activate.ps1      # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
python -m spacy download en_core_web_sm

streamlit run app/streamlit_app.py
```

To run the REST API instead:

```bash
uvicorn app.fastapi_app:app --reload --port 8000
# then visit http://127.0.0.1:8000/docs
```

## What I learned

Building this taught me the practical difference between keyword matching and semantic similarity — and why neither alone is enough for something explainable. Pure embeddings give you a meaningful score but no way to justify it to a hiring manager; pure keyword matching is explainable but blind to paraphrasing. Combining both, weighted, gave a score that's both accurate and defensible.

I also separated the scoring engine from the interface early, which paid off when I added the FastAPI backend — the entire `/screen` endpoint reused the existing scoring code with zero duplication, since both the UI and the API call the same internal functions.

## License

MIT
