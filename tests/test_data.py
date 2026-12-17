import json

import pytest

from src.data import (
    effective_training_set,
    load_evaluation_cases,
    load_training_examples,
    question_overlaps,
    validate_data,
)


def test_supplied_data_is_valid(settings):
    result = validate_data(settings)
    report = result.report
    assert report.training_examples == 16 and report.evaluation_cases == 14
    assert "response-style" in report.source_ids
    assert report.calibration_questions >= 20
    # the one near duplicate found in the supplied data is excluded, the file is untouched
    assert report.excluded_training_ids == ["train-subscription-02"]
    assert report.effective_training_examples == 15


def test_training_file_untouched_by_validation(settings):
    before = settings.training_file.read_bytes()
    validate_data(settings)
    assert settings.training_file.read_bytes() == before


def _rewrite_training(settings, mutate):
    rows = [json.loads(x) for x in settings.training_file.read_text("utf-8").splitlines() if x]
    mutate(rows)
    settings.training_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")


def test_unknown_source_is_rejected(settings):
    _rewrite_training(settings, lambda rows: rows[0].update(reference_ids=["nope"]))
    with pytest.raises(ValueError, match="unknown sources"):
        validate_data(settings)


def test_missing_field_is_rejected(settings):
    _rewrite_training(settings, lambda rows: rows[0].pop("answer"))
    with pytest.raises(ValueError, match="invalid training record"):
        validate_data(settings)


def test_citation_outside_context_is_rejected(settings):
    _rewrite_training(settings, lambda rows: rows[0].update(answer="Yes. [shipping]"))
    with pytest.raises(ValueError, match="cites a source outside"):
        validate_data(settings)


def test_duplicate_training_ids_are_rejected(settings):
    _rewrite_training(settings, lambda rows: rows[1].update(id=rows[0]["id"]))
    with pytest.raises(ValueError, match="must be unique"):
        validate_data(settings)


def test_duplicate_evaluation_ids_are_rejected(settings):
    cases = json.loads(settings.evaluation_file.read_text("utf-8"))
    cases[1]["id"] = cases[0]["id"]
    settings.evaluation_file.write_text(json.dumps(cases), "utf-8")
    with pytest.raises(ValueError, match="must be unique"):
        validate_data(settings)


def test_exact_leak_of_evaluation_question_into_training_fails(settings):
    case = load_evaluation_cases(settings.evaluation_file)[0]
    _rewrite_training(settings, lambda rows: rows[0].update(question=case.question.upper()))
    with pytest.raises(ValueError, match="copied into training"):
        validate_data(settings)


def test_near_duplicate_detection_and_exclusion(settings):
    examples = load_training_examples(settings.training_file)
    cases = load_evaluation_cases(settings.evaluation_file)
    kept, overlaps = effective_training_set(examples, cases)
    assert [o.left for o in overlaps] == ["train-subscription-02"]
    assert overlaps[0].kind == "near" and len(kept) == len(examples) - 1


def test_unrelated_questions_do_not_overlap():
    assert (
        question_overlaps([("a", "Where is the canteen?")], [("b", "How long is a refund window?")])
        == []
    )


def test_calibration_must_not_copy_evaluation(settings):
    case = load_evaluation_cases(settings.evaluation_file)[0]
    cal = json.loads(settings.calibration_file.read_text("utf-8"))
    cal[0]["question"] = case.question
    settings.calibration_file.write_text(json.dumps(cal), "utf-8")
    with pytest.raises(ValueError, match="overlap"):
        validate_data(settings)


def test_unsupported_case_must_not_list_sources(settings):
    cases = json.loads(settings.evaluation_file.read_text("utf-8"))
    next(c for c in cases if c["should_abstain"])["expected_sources"] = ["refunds"]
    settings.evaluation_file.write_text(json.dumps(cases), "utf-8")
    with pytest.raises(ValueError, match="unsupported but lists"):
        validate_data(settings)
