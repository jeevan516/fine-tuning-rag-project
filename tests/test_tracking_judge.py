import httpx

from src import judge as judge_module
from src.judge import GroqJudge, skipped
from src.tracking import Tracker, log_benchmark


def test_tracker_is_a_noop_without_uri_and_when_unreachable():
    assert Tracker(uri="").enabled is False
    assert Tracker(uri="http://127.0.0.1:9").enabled is False
    assert log_benchmark({}, tracker=Tracker(uri="")) == []


def test_tracker_logs_through_a_mock_server():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200, text="OK")
        if "get-by-name" in request.url.path:
            return httpx.Response(200, json={"experiment": {"experiment_id": "7"}})
        if request.url.path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": "r1"}}})
        return httpx.Response(200, json={})

    tracker = Tracker(uri="http://mlflow.test", transport=httpx.MockTransport(handler))
    assert tracker.enabled
    assert tracker.log_run("x", {"a": 1}, {"m": 0.5}, series={"loss": [1.0, 0.5]}) == "r1"
    assert any(path.endswith("log-batch") for path in calls)


def test_judge_skips_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert GroqJudge.from_env() is None
    assert skipped()["status"] == "skipped"


def test_judge_records_errors_instead_of_failing(monkeypatch):
    class Case:
        id, question, should_abstain = "c1", "q?", False

    def boom(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(judge_module.httpx, "post", boom)
    systems = {"rag-lora": {"rows": [{"raw_answer": "An answer. [refunds]"}]}}
    out = GroqJudge("k").run([Case()], ["[refunds] text"], systems)
    score = out["scores"]["rag-lora"]
    assert score["n"] == 0 and score["errors"] == 1 and score["grounded_mean"] is None
