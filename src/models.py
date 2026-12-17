"""Typed records shared by data loading, retrieval, training, generation and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SystemName = Literal["base-only", "rag-base", "rag-lora"]
AnswerStatus = Literal["answered", "abstained", "rejected"]


class SourceDocument(BaseModel):
    document_id: str
    title: str
    text: str


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    position: int
    text: str


class SearchHit(Chunk):
    score: float
    lexical: float = 0.0


class TrainingExample(BaseModel):
    id: str = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class EvaluationCase(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str]
    required_terms: list[str]
    forbidden_terms: list[str]
    should_abstain: bool


class CalibrationQuestion(BaseModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str]
    should_abstain: bool


class Decision(BaseModel):
    """Outcome of the shared answerability gate for one question."""

    answerable: bool
    top_score: float
    lexical_support: float
    reason: str


class Answer(BaseModel):
    system: SystemName
    question: str
    answer: str
    status: AnswerStatus
    raw_answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    top_score: float | None = None
    lexical_support: float | None = None
    reason: str = ""
    generation_seconds: float = 0.0
