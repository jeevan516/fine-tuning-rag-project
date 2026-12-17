"""Record the data for the static demo into demo-data/ (git-ignored).

* benchmark.json: the Benchmark view payload (same builder as the live API, from the stored trace);
* asks.json: every benchmark case as a recorded ask, plus extra questions recorded LIVE from a running app;
* bootstrap.json: what /api/bootstrap would say, with every recorded question as a chip.

Run the app first for the live extras:  uv run python -m src serve   then
    uv run python scripts/export_demo_snapshot.py --live http://127.0.0.1:8828
Without --live only the benchmark cases are exported.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import webdata  # noqa: E402
from src.config import Settings  # noqa: E402

EXTRA = [
    "How long does express shipping take?",
    "Can a customer share a one-time login code with support over chat?",
    "How do I cancel my subscription before the next billing date?",
    "Where is the staff parking garage?",
]
PORTFOLIO = "https://jeevan516.github.io/jeevan-Dutta/"


def norm(q: str) -> str:
    return " ".join(q.lower().split())


def record_live(base: str, question: str) -> dict:
    with httpx.Client(base_url=base, timeout=600) as c:
        ev = c.post("/api/evidence", json={"question": question})
        ev.raise_for_status()
        evidence = ev.json()
        answers = {}
        for system in webdata.SYSTEMS:
            for _ in range(20):  # one generation at a time: wait politely when busy
                r = c.post("/api/answer", json={"question": question, "system": system})
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                r.raise_for_status()
                break
            answers[system] = r.json()
    return {
        "question": evidence["question"],
        "source": "live",
        "evidence": {
            "hits": evidence["hits"],
            "gate": evidence["gate"],
            "seconds": evidence["seconds"],
            "expected_sources": None,
        },
        "answers": answers,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "demo-data"))
    ap.add_argument("--live", help="base URL of a running app for the extra questions")
    a = ap.parse_args()
    settings = Settings.from_env()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = webdata.benchmark(settings)
    gate = json.loads(settings.decision_file.read_text("utf-8"))
    labels = {
        "rag-base": f"{settings.base_model} with unchanged base model",
        "rag-lora": f"{settings.base_model} with LoRA adapter",
    }
    asks, chips = {}, []
    for case in bench["cases"]:
        asks[norm(case["question"])] = webdata.recorded_ask(case, gate, labels)
        chips.append({"question": case["question"], "note": "benchmark case"})
    if a.live:
        for q in EXTRA:
            print("recording live:", q)
            asks[norm(q)] = record_live(a.live, q)
            chips.append({"question": q, "note": "recorded live"})
    boot = webdata.bootstrap(settings, live=False, idle_seconds=0, max_chars=300)
    boot |= {
        "examples": chips,
        "demo_note": "Real answers recorded from the running app (14 benchmark cases and a few live asks). No model and no server run on this page.",
        "portfolio": PORTFOLIO,
    }
    (out / "bootstrap.json").write_text(json.dumps(boot, ensure_ascii=False, indent=1), "utf-8")
    (out / "benchmark.json").write_text(json.dumps(bench, ensure_ascii=False), "utf-8")
    (out / "asks.json").write_text(json.dumps(asks, ensure_ascii=False, indent=1), "utf-8")
    (out / "meta.json").write_text(
        json.dumps(
            {"snapshot_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "asks": len(asks)}
        ),
        "utf-8",
    )
    print(
        f"exported {len(asks)} asks ({sum(1 for v in asks.values() if v['source'] == 'live')} live) -> {out}"
    )


if __name__ == "__main__":
    main()
