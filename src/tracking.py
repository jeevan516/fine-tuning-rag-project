"""Optional MLflow logging over the REST API. A no-op unless MLFLOW_TRACKING_URI answers /health.

Any error switches tracking off for the rest of the process; the JSON trace stays the source of truth.
"""

from __future__ import annotations

import os
import re
import time

import httpx

API = "/api/2.0/mlflow"
EXPERIMENT = "fine-tuning-rag"


def _key(k: str) -> str:
    return re.sub(r"[^\w\-. /]", "_", str(k).replace("@", "_at_"))


def _ms() -> int:
    return int(time.time() * 1000)


class Tracker:
    def __init__(
        self, experiment: str = EXPERIMENT, uri: str | None = None, transport=None
    ) -> None:
        self.uri = (
            (os.getenv("MLFLOW_TRACKING_URI", "") if uri is None else uri).strip().rstrip("/")
        )
        self.enabled = False
        self.exp_id: str | None = None
        if not self.uri.startswith(("http://", "https://")):
            return
        try:
            self.client = httpx.Client(base_url=self.uri, timeout=60.0, transport=transport)
            self.client.get("/health").raise_for_status()
            r = self.client.get(
                API + "/experiments/get-by-name", params={"experiment_name": experiment}
            )
            if r.status_code == 200:
                self.exp_id = r.json()["experiment"]["experiment_id"]
            else:
                self.exp_id = self._post("/experiments/create", {"name": experiment})[
                    "experiment_id"
                ]
            self.enabled = True
            print(f"mlflow: logging to experiment '{experiment}' at {self.uri}")
        except Exception as error:
            print(f"mlflow: tracking off ({type(error).__name__})")

    def _post(self, path: str, body: dict) -> dict:
        r = self.client.post(API + path, json=body)
        r.raise_for_status()
        return r.json()

    def _safe(self, fn, *args):
        if not self.enabled:
            return None
        try:
            return fn(*args)
        except Exception as error:
            self.enabled = False
            print(f"mlflow: tracking off after an error ({type(error).__name__})")
            return None

    def log_run(
        self,
        name: str,
        params: dict,
        metrics: dict,
        tags: dict | None = None,
        series: dict[str, list[float]] | None = None,
    ) -> str | None:
        def go() -> str:
            info = self._post(
                "/runs/create",
                {
                    "experiment_id": self.exp_id,
                    "run_name": name,
                    "start_time": _ms(),
                    "tags": [{"key": _key(k), "value": str(v)} for k, v in (tags or {}).items()],
                },
            )["run"]["info"]
            run_id = info["run_id"]
            batch = [
                {"key": _key(k), "value": float(v), "timestamp": _ms(), "step": 0}
                for k, v in metrics.items()
                if isinstance(v, int | float) and not isinstance(v, bool)
            ]
            for key, values in (series or {}).items():
                batch += [
                    {"key": _key(key), "value": float(v), "timestamp": _ms(), "step": i}
                    for i, v in enumerate(values)
                ]
            self._post(
                "/runs/log-batch",
                {
                    "run_id": run_id,
                    "metrics": batch,
                    "params": [{"key": _key(k), "value": str(v)[:500]} for k, v in params.items()],
                    "tags": [],
                },
            )
            self._post("/runs/update", {"run_id": run_id, "status": "FINISHED", "end_time": _ms()})
            return run_id

        return self._safe(go)


def log_benchmark(trace: dict, tracker: Tracker | None = None) -> list[str]:
    """One run per system plus one for training. Returns run ids ([] when tracking is off)."""
    tracker = tracker or Tracker()
    if not tracker.enabled:
        return []
    cfg = trace["config"]
    shared = {
        "embedding_model": cfg["embedding"]["model"],
        "top_k": cfg["top_k"],
        "dense_min": cfg["gate"]["dense_min"],
        "lexical_min": cfg["gate"]["lexical_min"],
        "base_model": cfg["base_model"],
    }
    tags = {"stage": "evaluation", "evaluation_sha256": cfg["data"]["evaluation_sha256"]}
    runs = []
    for name, data in trace["systems"].items():
        agg = data["aggregate"]
        metrics = {
            "retrieval_recall_at_k": trace["retrieval"]["recall_at_k"],
            "retrieval_mrr": trace["retrieval"]["mrr"],
            **{
                k: agg[k]
                for k in (
                    "coverage",
                    "raw_coverage",
                    "faithfulness",
                    "style",
                    "raw_style",
                    "decision_accuracy",
                    "mean_latency_seconds",
                )
            },
        }
        runs.append(
            tracker.log_run(f"evaluation: {name}", shared | {"system": name}, metrics, tags)
        )
    training = trace.get("training")
    if training:
        runs.append(
            tracker.log_run(
                "lora training",
                {
                    "rank": training["lora_rank"],
                    "alpha": training["lora_alpha"],
                    "epochs": training["epochs"],
                    "learning_rate": training["learning_rate"],
                    "seed": training["random_seed"],
                },
                {
                    "trainable_parameters": training["trainable_parameters"],
                    "training_seconds": training["training_seconds"],
                    "final_epoch_loss": training["epoch_losses"][-1],
                },
                {"stage": "training"},
                series={"step_loss": training["step_losses"]},
            )
        )
    return [r for r in runs if r]
