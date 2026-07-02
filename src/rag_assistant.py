"""
src/rag_assistant.py

RAG layer for the AI Career Advisor. Takes the existing scoring output
(src/scoring.py's MatchResult) plus the raw JD/resume text, and packages
them into a grounding "context block" that gets handed to a local LLM
(via Ollama) to generate a gap analysis, interview questions, and resume
rewrite suggestions.

Design principle: the LLM only ever sees evidence that already came out
of scoring.py / skills_data.py -- matched skills, missing skills, and the
raw JD/resume text. It is never asked to invent new skills, only to
reason over what's already been retrieved. Phase 3's groundedness check
verifies the LLM's output stayed within this evidence.
"""

from __future__ import annotations

from pydantic import BaseModel

from src.scoring import MatchResult

# Rough char budget for raw text embedded in the prompt. Resumes/JDs in
# this project are short (a page or two of cleaned text), so this is a
# safety net against pathological inputs, not a real constraint in
# practice -- see the chunking note in build_context_block() below.
MAX_RAW_TEXT_CHARS = 6000


class ContextBlock(BaseModel):
    """
    Grounding context passed to the LLM for one resume/JD pair.

    Every field here was already produced by scoring.py / skills_data.py
    -- nothing in this object is LLM-generated. This is the "evidence"
    that the Phase 3 groundedness check will check the LLM's response
    against, so keep it as the single source of truth for what the LLM
    is and isn't allowed to talk about.
    """

    filename: str
    final_score: float
    semantic_score: float
    keyword_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    jd_text: str
    resume_text: str

    def as_prompt_text(self) -> str:
        """
        Render this context block as the plain-text block embedded in the
        LLM prompt. Kept separate from the data model so the prompt
        format can be tuned without touching the underlying structure.
        """
        matched = ", ".join(self.matched_skills) if self.matched_skills else "(none)"
        missing = ", ".join(self.missing_skills) if self.missing_skills else "(none)"

        return f"""CANDIDATE: {self.filename}
MATCH SCORE: {self.final_score}/100 (semantic: {self.semantic_score}/100, keyword: {self.keyword_score}/100)

MATCHED SKILLS (confirmed present in both the JD and the resume):
{matched}

MISSING SKILLS (required by the JD, not found in the resume):
{missing}

JOB DESCRIPTION:
{self.jd_text}

RESUME:
{self.resume_text}"""


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n...[truncated]"


def build_context_block(
    match_result: MatchResult,
    jd_text: str,
    resume_text: str,
) -> ContextBlock:
    """
    Assemble the grounding context for one resume/JD pair.

    match_result should come straight out of scoring.score_resume() --
    this function doesn't recompute anything, it repackages what
    scoring.py and skills_data.py already extracted (matched/missing
    skills, scores) alongside the raw text, so the LLM has enough detail
    to write specific advice rather than generic filler.

    jd_text / resume_text should be the same *cleaned* text that was
    passed into score_resume() for this match_result, so what the LLM
    sees is consistent with what was actually scored.

    Chunking note (relevant if this project scales up):
    At the current scale -- single-page resumes, JDs of a few hundred
    to low-thousands of words -- whole documents fit comfortably inside
    an 8B-class local model's context window, so this function passes
    them through directly with a generous truncation safety net. If this
    were extended to longer documents (multi-page CVs, lengthy JDs), the
    right place to add chunking is here: split jd_text/resume_text into
    sections (e.g. by resume headers like "Experience" / "Skills"),
    embed each chunk with embed_batch() from embeddings.py, and retrieve
    only the chunks most relevant to the missing_skills terms -- rather
    than passing full documents through on every call.
    """
    return ContextBlock(
        filename=match_result.filename,
        final_score=match_result.final_score,
        semantic_score=match_result.semantic_score,
        keyword_score=match_result.keyword_score,
        matched_skills=match_result.matched_skills,
        missing_skills=match_result.missing_skills,
        jd_text=_truncate(jd_text, MAX_RAW_TEXT_CHARS),
        resume_text=_truncate(resume_text, MAX_RAW_TEXT_CHARS),
    )