# Twin Desk (fine-tuning + RAG): project notes

_Last updated: 17 Dec 2026_

## Project
**Is a LoRA adapter worth its cost on top of RAG?** A hybrid support assistant for the fictional Northstar team
(neuefische course project): retrieval supplies cited policy evidence, a small local model (SmolLM2-135M-Instruct)
writes the answer, and a trained LoRA adapter shapes how it uses the evidence. Baseline RAG and the hybrid are
compared on the same 14 held-out cases, same evidence, same prompt, greedy decoding.

- **Web app "Twin Desk":** FastAPI + static JS on 127.0.0.1:8828, same question answered side by side by `rag-base` and `rag-lora`, Benchmark and How it works views. Private repo; public replay demo: https://jeevan516.github.io/live-demos/hybrid-desk/
- **Stack:** Python 3.13, uv, Sentence Transformers `all-MiniLM-L6-v2` (revision pinned), Qdrant local mode, PEFT LoRA on CPU, optional Groq judge (`openai/gpt-oss-20b`), optional MLflow, Docker/Portainer stack `twin-desk`.

## Approach
1. **Data contracts and leakage audit:** one supplied training example (`train-subscription-02`) is a near duplicate of an eval case (Jaccard 0.62) and is excluded in code, leaving 15 effective training examples; the supplied file is unchanged.
2. **Retrieval:** paragraph chunks, MiniLM, Qdrant, top-3.
3. **Answerability gate, calibrated first:** cosine alone cannot separate near-domain unsupported questions, so the gate needs cosine and lexical support. Thresholds (dense 0.37, lexical 0.10) were chosen on 26 separate calibration questions and frozen in `reports/gate_decision.json` with a hash; evaluation cases never chose anything.
4. **LoRA training:** q_proj, v_proj, r 8, alpha 16, loss on answer tokens only; 460,800 of 134,975,808 parameters (0.34%), mean loss 1.530 to 0.590, 957 s on CPU. Generation refuses an adapter whose base model, revision or training data differ.
5. **Shared benchmark:** retrieval once, then base-only, rag-base, rag-lora with a deterministic rubric, raw versus served coverage, paired per-case comparison and a decision rule written before the run.
6. **Twin Desk app, container and static demo.**

## Results
| Check | Result |
|---|---|
| Retrieval (14 held-out cases) | recall@3 1.000, MRR 1.000 (retrieval is not the bottleneck) |
| Gate | stopped 2 of 4 unsupported questions, passed 10 of 10 supported; calibration accuracy 0.846 |
| rag-base answered / abstained / rejected | 0 / 2 / 12 |
| rag-lora answered / abstained / rejected | 4 / 2 / 8 |
| Raw coverage | 0.600 to 0.650 |
| Faithfulness | 0.143 to 0.357 |
| Decision accuracy | 0.143 to 0.357 |
| Paired wins / losses / ties (10 supported) | 1 / 0 / 9 |
| Recommendation | **REVISE**: the gain is mostly citation format, raw content barely moves |
| Tests | 81 offline tests |

Honest caveats: 14 cases, one seed, one adapter; one case moves a mean by about 0.1. Both systems answer the two near-domain unsupported questions (`eval-bank-chargeback`, `eval-shipping-compensation`) because the shared gate cannot stop them. Training loss was not used in the decision.

## Decisions
- **Same evidence and prompt for both systems**; only the adapter differs (one shared loaded model, adapter switched off for the baseline).
- **Rule fixed before the run:** keep needs at least 3 more wins than losses and +0.15 served coverage; here 1 win gives REVISE.
- **Public demo replays recorded real answers**, no model and no backend.
- **Docker:** models and adapter baked into the image, read-only root, `network_mode: bridge` (Docker Desktop is out of address pools).

## Future engineering
- Larger held-out set (60 supported, 30 unsupported, written by someone who has not seen the training file), 3 to 5 seeds, two training variants (supplied one-sentence contexts versus retrieval-shaped contexts), bootstrap intervals on paired differences.
- Replace the lexical gate signal with a small cross-encoder or NLI answerability check, since the gate caps decision accuracy for every system.
- Try a larger base model; compare with fine-tuning only for style and keep facts in retrieval.

## How to run
```bash
uv sync
uv run python -m src calibrate --check
uv run python -m src train
uv run python -m src evaluate
uv run python -m src serve          # Twin Desk on :8828
uv run pytest && uv run ruff check .
```

## Update log
- 17 Dec 2026: wrapped up: notes, slide deck, portfolio card, hub and Portainer stack entries.
- 16 Dec 2026: Twin Desk app, container (93 MiB idle, about 550 MiB peak after a live ask), static demo on live-demos, screenshots.
- 15 to 16 Dec 2026: data audit, index, gate calibration and freeze, LoRA training, shared benchmark, evaluation report (REVISE).
