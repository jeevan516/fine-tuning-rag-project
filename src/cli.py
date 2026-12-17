"""Command line: python -m src <inspect-data|index|calibrate|train|ask|evaluate>."""

from __future__ import annotations

import json

import click

from .config import Settings


@click.group()
def main() -> None:
    """Northstar hybrid assistant (RAG + LoRA)."""


def _gate_retriever(settings: Settings, with_gate: bool = True):
    from .gate import Gate
    from .retrieval import Retriever

    gate = Gate.from_decision_file(settings.decision_file) if with_gate else None
    return Retriever(settings, gate=gate)


@main.command("inspect-data")
def inspect_data() -> None:
    """Validate sources, training, evaluation and calibration data and print the audit."""
    from .data import validate_data

    settings = Settings.from_env()
    result = validate_data(settings)
    click.echo(result.report.model_dump_json(indent=2))


@main.command()
@click.option("--question", "questions", multiple=True, help="Question(s) to retrieve for.")
def index(questions: tuple[str, ...]) -> None:
    """Build the Qdrant index, show sample chunks and retrieval for supported/unsupported questions."""
    settings = Settings.from_env()
    retriever = _gate_retriever(settings)
    click.echo(f"{len(retriever.chunks)} chunks, {retriever.store.count()} vectors in Qdrant")
    for chunk in retriever.chunks[:3]:
        click.echo(json.dumps(chunk.model_dump(), ensure_ascii=False))
    for q in questions or (
        "A workshop ticket buyer asks for a refund 5 hours before it starts.",
        "Where is the staff canteen?",
    ):
        hits, decision = retriever.retrieve(q)
        click.echo(
            f"\nQ: {q}\n   gate: {decision.reason} (cosine {decision.top_score:.3f}, "
            f"lexical {decision.lexical_support:.3f})"
        )
        for h in hits:
            click.echo(
                f"   {h.score:.3f} lex {h.lexical:.2f} [{h.document_id}#{h.position}] {h.text[:70]}"
            )


@main.command()
@click.option(
    "--freeze", is_flag=True, help="Write reports/gate_decision.json (the only way to change it)."
)
@click.option("--check", is_flag=True, help="Re-score the frozen thresholds; fail on drift.")
def calibrate(freeze: bool, check: bool) -> None:
    """Choose (or verify) the answerability thresholds on data/calibration/questions.json only."""
    from . import calibration

    settings = Settings.from_env()
    retriever = _gate_retriever(settings, with_gate=False)
    if check:
        click.echo(json.dumps(calibration.check_frozen(retriever, settings)))
        return
    record = calibration.calibrate(retriever, settings, freeze=freeze)
    text = calibration.to_markdown(record)
    click.echo(text)
    if freeze:
        (settings.reports_dir / "calibration.md").write_text(text, encoding="utf-8")
        click.echo(f"frozen -> {settings.decision_file}")


@main.command()
def train() -> None:
    """Train the LoRA adapter (CPU is fine) and write artifacts/<adapter>/training_summary.json."""
    from .generation import LocalModelGenerator
    from .training import train_adapter

    settings = Settings.from_env()
    summary = train_adapter(settings)
    click.echo(
        f"trained {summary.trainable_parameters:,} of {summary.total_parameters:,} parameters "
        f"({summary.trainable_percentage}%) on {summary.training_examples_used} examples, "
        f"device {summary.device}, {summary.training_seconds}s, peak RSS {summary.peak_rss_mb} MB"
    )
    click.echo(f"loss {summary.epoch_losses[0]:.3f} -> {summary.epoch_losses[-1]:.3f}")
    click.echo(f"adapter: {summary.adapter_path}")
    # Reload check: the adapter must load for inference under the provenance rules.
    generator = LocalModelGenerator(settings, use_adapter=True)
    click.echo(f"reload ok: {generator.label}")


@main.command()
@click.argument("question")
@click.option(
    "--system",
    "system",
    type=click.Choice(["base-only", "rag-base", "rag-lora", "both"]),
    default="both",
    show_default=True,
    help="'both' runs rag-base and rag-lora on the same retrieved evidence.",
)
def ask(question: str, system: str) -> None:
    """Answer one question; prints evidence, gate decision, status and citations."""
    from .generation import LocalModelGenerator
    from .pipeline import answer_with_evidence

    settings = Settings.from_env()
    retriever = _gate_retriever(settings)
    hits, decision = retriever.retrieve(question)
    click.echo(f"Q: {question}")
    click.echo(
        f"gate: {'PASS' if decision.answerable else 'ABSTAIN'} - {decision.reason} "
        f"(cosine {decision.top_score:.3f}, lexical {decision.lexical_support:.3f})"
    )
    for h in hits:
        click.echo(f"  evidence {h.score:.3f} [{h.document_id}#{h.position}] {h.text[:80]}")
    names = ["rag-base", "rag-lora"] if system == "both" else [system]
    for name in names:
        generator = LocalModelGenerator(settings, use_adapter=name == "rag-lora")
        answer = answer_with_evidence(
            name,
            question,
            [] if name == "base-only" else hits,
            None if name == "base-only" else decision,
            generator,
        )
        click.echo(f"\n[{name}] status={answer.status} ({answer.reason})")
        click.echo(f"  answer: {answer.answer}")
        if answer.raw_answer and answer.raw_answer != answer.answer:
            click.echo(f"  raw: {answer.raw_answer}")
        click.echo(f"  citations: {answer.citations}  generation: {answer.generation_seconds:.1f}s")


@main.command()
@click.option("--judge/--no-judge", default=False, help="Add the separate Groq LLM-judge metric.")
@click.option(
    "--from-trace", is_flag=True, help="Rebuild the report from reports/evaluation_trace.json."
)
@click.option("--skip-base-only", is_flag=True, help="Skip the base-model-only reference system.")
def evaluate(judge: bool, from_trace: bool, skip_base_only: bool) -> None:
    """Run the shared benchmark (real models) and write reports/evaluation_report.md + trace."""
    from . import report as report_module

    settings = Settings.from_env()
    trace_path = settings.reports_dir / "evaluation_trace.json"
    if from_trace:
        from .data import validate_data

        trace = json.loads(trace_path.read_text("utf-8"))
        weights = settings.adapter_path / "adapter_model.safetensors"
        if "adapter_bytes" not in trace.get("training", {}) and weights.exists():
            trace["training"]["adapter_bytes"] = weights.stat().st_size
            trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", "utf-8")
    else:
        from .data import validate_data
        from .evaluation import build_config, run_benchmark
        from .generation import LocalModelGenerator
        from .judge import GroqJudge, skipped
        from .provenance import validate_adapter
        from .tracking import log_benchmark

        validated = validate_data(settings)
        training = validate_adapter(settings)  # refuses a stale adapter before anything runs
        gate_record = json.loads(settings.decision_file.read_text("utf-8"))
        retriever = _gate_retriever(settings)
        judge_obj = GroqJudge.from_env() if judge else None
        base_generator: list = []

        def base():
            if not base_generator:
                base_generator.append(LocalModelGenerator(settings, use_adapter=False))
            return base_generator[0]

        factories = {} if skip_base_only else {"base-only": base}
        factories["rag-base"] = base  # same unchanged model object as base-only
        factories["rag-lora"] = lambda: LocalModelGenerator(settings, use_adapter=True)
        trace = run_benchmark(retriever, factories, validated.cases, judge=judge_obj)
        if judge and judge_obj is None:
            trace["judge"] = skipped()
        trace["config"] = build_config(settings, validated, training.model_dump(), gate_record)
        trace["training"] = training.model_dump() | {
            "adapter_bytes": (settings.adapter_path / "adapter_model.safetensors").stat().st_size
        }
        trace["calibration"] = gate_record
        trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", "utf-8")
        click.echo(f"trace -> {trace_path}")
        runs = log_benchmark(trace)
        click.echo(f"mlflow runs logged: {len(runs)}")
    if from_trace and judge:
        from .documents import chunk_documents, load_documents
        from .judge import GroqJudge, skipped

        judge_obj = GroqJudge.from_env()
        if judge_obj is None:
            trace["judge"] = skipped()
        else:
            by_id = {
                c.chunk_id: c for c in chunk_documents(load_documents(settings.knowledge_base_dir))
            }
            contexts = [
                "\n".join(
                    f"[{h['document_id']}] {by_id[h['chunk_id']].text}" for h in r["retrieved"]
                )
                for r in trace["retrieval"]["rows"]
            ]
            cases = validate_data(settings).cases
            trace["judge"] = judge_obj.run(cases, contexts, trace["systems"])
        trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", "utf-8")
    text = report_module.build_report(trace)
    (settings.reports_dir / "evaluation_report.md").write_text(text, encoding="utf-8")
    click.echo(f"report -> {settings.reports_dir / 'evaluation_report.md'}")


@main.command()
def track() -> None:
    """Log the stored trace to MLflow (experiment fine-tuning-rag); a no-op when unreachable."""
    from .tracking import Tracker, log_benchmark

    settings = Settings.from_env()
    trace = json.loads((settings.reports_dir / "evaluation_trace.json").read_text("utf-8"))
    runs = log_benchmark(trace, Tracker())
    click.echo(f"mlflow runs logged: {len(runs)}")


@main.command()
@click.option("--host", default=None, help="Bind address (default 127.0.0.1, or $HOST).")
@click.option("--port", type=int, default=None, help="Port (default 8828, or $PORT).")
def serve(host: str | None, port: int | None) -> None:
    """Run Twin Desk, the web app (models load on the first live question)."""
    import os

    if host:
        os.environ["HOST"] = host
    if port:
        os.environ["PORT"] = str(port)
    from .server import run

    run()
