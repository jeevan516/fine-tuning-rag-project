"""Load and validate the three data layers (sources, training, evaluation) and the calibration set."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from pydantic import BaseModel

from .config import Settings
from .documents import load_documents
from .models import CalibrationQuestion, EvaluationCase, TrainingExample
from .text import content_terms, jaccard

CITATION = re.compile(r"\[([^\[\]]*)\]")
# Two questions are "near duplicates" when their stemmed content words overlap this much (Jaccard)
# or their normalised character sequences are this similar.
NEAR_DUP_JACCARD = 0.5
NEAR_DUP_RATIO = 0.8


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_training_examples(path: Path) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for number, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(TrainingExample.model_validate_json(line))
        except ValueError as error:
            raise ValueError(f"invalid training record at {path.name}:{number}: {error}") from error
    if not examples:
        raise ValueError(f"no training examples in {path}")
    return examples


def load_evaluation_cases(path: Path) -> list[EvaluationCase]:
    cases = [EvaluationCase.model_validate(r) for r in json.loads(path.read_text("utf-8"))]
    if not cases:
        raise ValueError(f"no evaluation cases in {path}")
    return cases


def load_calibration(path: Path) -> list[CalibrationQuestion]:
    qs = [CalibrationQuestion.model_validate(r) for r in json.loads(path.read_text("utf-8"))]
    if not qs:
        raise ValueError(f"no calibration questions in {path}")
    return qs


def _normal(question: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", question.lower()))


@dataclass(frozen=True)
class Overlap:
    left: str
    right: str
    jaccard: float
    ratio: float
    kind: str  # "exact" | "near"


def question_overlaps(left: list[tuple[str, str]], right: list[tuple[str, str]]) -> list[Overlap]:
    """Exact and near-duplicate pairs between two lists of (id, question)."""
    found: list[Overlap] = []
    for lid, lq in left:
        for rid, rq in right:
            ln, rn = _normal(lq), _normal(rq)
            jac = jaccard(set(content_terms(lq)), set(content_terms(rq)))
            ratio = SequenceMatcher(None, ln, rn).ratio()
            if ln == rn:
                found.append(Overlap(lid, rid, jac, ratio, "exact"))
            elif jac >= NEAR_DUP_JACCARD or ratio >= NEAR_DUP_RATIO:
                found.append(Overlap(lid, rid, jac, ratio, "near"))
    return found


class DataReport(BaseModel):
    source_ids: list[str]
    training_examples: int
    evaluation_cases: int
    calibration_questions: int
    training_sha256: str
    evaluation_sha256: str
    calibration_sha256: str | None
    near_duplicates: list[dict]
    excluded_training_ids: list[str]
    effective_training_examples: int
    effective_training_sha256: str
    notes: list[str]


@dataclass
class Validated:
    report: DataReport
    examples: list[TrainingExample]
    effective_examples: list[TrainingExample]
    cases: list[EvaluationCase]
    issues: list[str] = field(default_factory=list)


def _unique(values: list[str], label: str) -> None:
    dupes = sorted({v for v in values if values.count(v) > 1})
    if dupes:
        raise ValueError(f"{label} IDs must be unique, repeated: {dupes}")


def effective_training_set(
    examples: list[TrainingExample], cases: list[EvaluationCase]
) -> tuple[list[TrainingExample], list[Overlap]]:
    """Drop training examples whose question is an exact/near duplicate of an evaluation question.

    The supplied file is never edited; the exclusion is deterministic and reported.
    """
    overlaps = question_overlaps(
        [(e.id, e.question) for e in examples], [(c.id, c.question) for c in cases]
    )
    dropped = {o.left for o in overlaps}
    return [e for e in examples if e.id not in dropped], overlaps


def effective_training_digest(examples: list[TrainingExample]) -> str:
    payload = "\n".join(e.model_dump_json() for e in examples)
    return sha256_bytes(payload.encode("utf-8"))


def validate_data(settings: Settings) -> Validated:
    """Raise ValueError on any broken contract; return an auditable report otherwise."""
    documents = load_documents(settings.knowledge_base_dir)
    source_ids = {d.document_id for d in documents}
    training_bytes = settings.training_file.read_bytes()
    examples = load_training_examples(settings.training_file)
    cases = load_evaluation_cases(settings.evaluation_file)
    _unique([e.id for e in examples], "training example")
    _unique([c.id for c in cases], "evaluation case")

    fallback_phrase = "approved material is insufficient"
    for e in examples:
        missing = set(e.reference_ids) - source_ids
        if missing:
            raise ValueError(
                f"training example {e.id} references unknown sources {sorted(missing)}"
            )
        labelled = set(re.findall(r"^\[([^\]]+)\]", e.context, flags=re.M))
        if not set(e.reference_ids) <= labelled:
            raise ValueError(f"training example {e.id}: context must label every reference id")
        cited = {c.strip() for c in CITATION.findall(e.answer)}
        if not cited <= set(e.reference_ids):
            raise ValueError(f"training example {e.id} cites a source outside its context")
        if not cited and fallback_phrase not in e.answer.lower():
            raise ValueError(
                f"training example {e.id} has neither a citation nor the abstention text"
            )
    for c in cases:
        missing = set(c.expected_sources) - source_ids
        if missing:
            raise ValueError(f"evaluation case {c.id} references unknown sources {sorted(missing)}")
        if c.should_abstain and (c.expected_sources or c.required_terms):
            raise ValueError(f"evaluation case {c.id} is unsupported but lists sources/terms")
        if not c.should_abstain and not (c.expected_sources and c.required_terms):
            raise ValueError(f"evaluation case {c.id} is supported but lacks sources/terms")

    # Evaluation must stay separate: no shared id, exact or near-duplicate question.
    shared_ids = {e.id for e in examples} & {c.id for c in cases}
    if shared_ids:
        raise ValueError(f"ids shared between training and evaluation: {sorted(shared_ids)}")
    effective, overlaps = effective_training_set(examples, cases)
    exact = [o for o in overlaps if o.kind == "exact"]
    if exact:
        raise ValueError(f"evaluation questions copied into training: {exact}")

    notes = []
    calibration_sha = None
    if settings.calibration_file.exists():
        calibration_bytes = settings.calibration_file.read_bytes()
        calibration_sha = sha256_bytes(calibration_bytes)
        cal = load_calibration(settings.calibration_file)
        _unique([q.id for q in cal], "calibration question")
        for q in cal:
            missing = set(q.expected_sources) - source_ids
            if missing:
                raise ValueError(f"calibration {q.id} references unknown sources {sorted(missing)}")
        against = question_overlaps(
            [(q.id, q.question) for q in cal],
            [(c.id, c.question) for c in cases] + [(e.id, e.question) for e in examples],
        )
        if against:
            raise ValueError(f"calibration questions overlap evaluation/training: {against}")
        n_cal = len(cal)
    else:
        n_cal = 0
        notes.append("calibration file missing")
    dropped = sorted({o.left for o in overlaps})
    if dropped:
        notes.append(
            "Training examples removed from the effective training set because their question "
            f"is a near duplicate of an evaluation question: {dropped}. The supplied file is "
            "unchanged."
        )
    report = DataReport(
        source_ids=sorted(source_ids),
        training_examples=len(examples),
        evaluation_cases=len(cases),
        calibration_questions=n_cal,
        training_sha256=sha256_bytes(training_bytes),
        evaluation_sha256=sha256_bytes(settings.evaluation_file.read_bytes()),
        calibration_sha256=calibration_sha,
        near_duplicates=[o.__dict__ for o in overlaps],
        excluded_training_ids=dropped,
        effective_training_examples=len(effective),
        effective_training_sha256=effective_training_digest(effective),
        notes=notes,
    )
    return Validated(report, examples, effective, cases)
