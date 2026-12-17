# Fine-Tuning + RAG: Northstar support assistant

A hybrid assistant for the fictional Northstar support team: **retrieval** supplies current, citable policy
evidence and a locally trained **LoRA adapter** shapes how a small model uses that evidence. The project
measures whether the adapter is worth its cost against a plain RAG baseline on the same held-out cases.

The own implementation lives in [`src/`](src/); [`solution/`](solution/README.md) is the untouched course reference.
The assignment text is in [project-description.md](project-description.md).

## Architecture

```mermaid
flowchart LR
    KB["data/knowledge_base/*.md"] --> CH["paragraph chunks<br/>id, title, position, text"]
    CH --> EMB["MiniLM embeddings<br/>(pinned revision)"] --> QD[("Qdrant local<br/>cosine")]
    Q["question"] --> QD
    QD --> GATE{"answerability gate<br/>cosine AND lexical support<br/>(frozen on calibration set)"}
    CAL["data/calibration/questions.json"] -. "choose + freeze thresholds" .-> GATE
    GATE -- "insufficient" --> ABS["abstained<br/>(no model call)"]
    GATE -- "sufficient: same evidence + prompt" --> RB["rag-base<br/>SmolLM2-135M"]
    GATE -- "sufficient: same evidence + prompt" --> RL["rag-lora<br/>SmolLM2-135M + adapter"]
    TR["data/training/*.jsonl<br/>(near-duplicates of eval removed)"] --> LORA["PEFT LoRA training<br/>loss on answer tokens"] --> RL
    RB --> CIT{"citations all retrieved?"}
    RL --> CIT
    CIT -- yes --> ANS["answered"]
    CIT -- no --> REJ["rejected"]
    ANS --> EV["shared benchmark<br/>+ evaluation_report.md"]
    REJ --> EV
    ABS --> EV
```

Statuses: `answered` (valid retrieved citations), `abstained` (gate or model fallback), `rejected` (uncited or
fabricated citation). Greedy decoding, same prompt and evidence for both systems; only the adapter differs.

## Commands

```bash
uv sync
cp .env.example .env                    # optional: GROQ_API_KEY (judge), MLFLOW_TRACKING_URI

uv run python -m src inspect-data       # validate sources / training / evaluation / calibration, leakage audit
uv run python -m src index              # build Qdrant index, show chunks and supported vs unsupported retrieval
uv run python -m src calibrate          # show gate calibration; --freeze writes reports/gate_decision.json; --check re-verifies
uv run python -m src train              # real LoRA training on CPU -> artifacts/support-lora-adapter (git-ignored)
uv run python -m src ask "Can an annual subscription receive a partial refund after 45 days?"
uv run python -m src evaluate           # shared benchmark -> reports/evaluation_report.md + evaluation_trace.json
uv run python -m src evaluate --judge   # adds the separate Groq LLM-judge metric (skipped without a key)
uv run python -m src evaluate --from-trace   # rebuild the report from the stored trace without running models
uv run python -m src track              # log the trace to MLflow experiment fine-tuning-rag (no-op if unreachable)

uv run python -m src serve              # Twin Desk web app on http://127.0.0.1:8828 (models load on the first live question)

uv run pytest                           # offline, deterministic (fake embedder / scripted generator, clearly labelled)
uv run ruff check .
```

The first run downloads the pinned models from the Hugging Face Hub; no API key is needed for the main path.
Training took about 16 minutes on a busy laptop CPU (no GPU).

## What was built

- **Data contracts**: required fields, cited ids exist, unique ids, evaluation separate from training with exact
  and near-duplicate question checks. One supplied training example (`train-subscription-02`) is a near duplicate of
  `eval-annual-refund` and is excluded from the effective training set; the supplied file is not edited.
- **Retrieval**: paragraph chunks, `all-MiniLM-L6-v2`, Qdrant local mode, top-k 3.
- **Answerability gate**: cosine similarity alone cannot separate near-domain unsupported questions, so the gate also
  needs lexical evidence support (idf-weighted overlap of the question's content words with a retrieved chunk).
  Both thresholds (0.37, 0.10) were chosen on 26 new calibration questions, never on evaluation cases, and frozen.
- **Training**: PEFT LoRA (q_proj, v_proj, r 8, alpha 16) on SmolLM2-135M-Instruct, 460,800 of 134,975,808 parameters,
  loss masked to answer tokens, full provenance record; generation refuses an adapter whose base model, revision or
  training data differ.
- **Evaluation**: retrieval once, then base-only, rag-base and rag-lora with a deterministic rubric, raw-vs-served
  coverage, and an optional separate LLM judge.

## Results (14 held-out cases, copied from [reports/evaluation_report.md](reports/evaluation_report.md))

Retrieval (shared): recall@3 1.000, MRR 1.000. The gate stopped 2 of 4 unsupported questions and passed 10 of 10 supported.

| System | Coverage | Raw coverage | Faithfulness | Style | Decision acc. | Answered / abstained / rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base-only | 0.000 | 0.000 | 0.000 | 0.833 | 0.714 | 14 / 0 / 0 |
| rag-base | 0.000 | 0.600 | 0.143 | 0.143 | 0.143 | 0 / 2 / 12 |
| rag-lora | 0.100 | 0.650 | 0.357 | 0.429 | 0.357 | 4 / 2 / 8 |

## Conclusions

- **Recommendation: revise.** The adapter wins one supported case and loses none, and more of its answers carry a valid
  citation (8 rejections instead of 12). Raw content barely moves (coverage 0.600 to 0.650), so the gain is mostly
  citation behaviour, not better answers. Training loss falling from 1.53 to 0.59 was not used in the decision.
- Retrieval is not the bottleneck (recall and MRR 1.0). Answerability is: `eval-bank-chargeback` and
  `eval-shipping-compensation` pass the frozen gate (no threshold chosen on calibration stopped such questions without
  also stopping paraphrased supported ones), and both systems are asked to answer from the nearest weak match. The
  adapter cannot fix that.
- The 135M model with 15 training examples is a weak generator; some served adapter answers are cited but off-target.
  The suggested next experiment (larger held-out set, several seeds, retrieval-shaped training contexts) is in the report.

## Twin Desk (web app, container, public demo)

One support question, the same retrieved evidence, two answers side by side: baseline RAG (`rag-base`) and the LoRA hybrid
(`rag-lora`), each with status (answered / abstained / rejected), cited ids, the model's own text shown as *withheld*
when the citation check rejects it, and latency. Views: **Ask** (live), **Benchmark** (aggregate table, per-case filters,
threshold scatter, training loss, recommendation) and **How it works** (pipeline and honest limits). Design notes:
[DESIGN.md](DESIGN.md).

- **Run locally:** `uv run python -m src serve` then open http://127.0.0.1:8828. Models load lazily on the first live ask
  (up to about two minutes of torch import and loading on CPU) and unload after `TWIN_IDLE_SECONDS` (default 600) idle.
  rag-base and rag-lora share one loaded model (adapter switched off for the baseline), so memory is one 135M model.
  One generation at a time; a second request gets HTTP 429 with `Retry-After`.
- **Container:** `docker compose up -d` (image `localhost:5000/twin-desk:latest`, port 127.0.0.1:8828, read-only root,
  no-new-privileges, all capabilities dropped, pids limit, 1 GB; measured 93 MiB idle, about 550 MiB peak after a live ask). Both models and the trained adapter are baked into the
  image at build time (`docker build` copies `artifacts/support-lora-adapter`, so train first); the container needs no
  network and no volume. `portainer-stack.yaml` is the same stack for Portainer.
- **Public demo:** a static build that replays recorded real answers (no model, no backend):
  `uv run python scripts/export_demo_snapshot.py --live http://127.0.0.1:8828` then `uv run python scripts/build_demo.py`
  (output in the git-ignored `demo-dist/`, published through the live-demos repository).
- **Screenshots:** `shots/` (made with `node scripts/shoot.mjs`).

## Course setup

Python 3.13 (see `.python-version`) and uv 0.13.5 or newer. Never commit `.env`; `artifacts/` and `storage/` are git-ignored.
The assignment checklist is in [project-description.md](project-description.md).
