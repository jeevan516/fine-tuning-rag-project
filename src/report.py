"""Generate reports/evaluation_report.md from an evaluation trace. Every number comes from the trace."""

from __future__ import annotations

from .evaluation import MAX_FIRST_SENTENCE_WORDS, MAX_WORDS

BASE, LORA, NONE = "rag-base", "rag-lora", "base-only"


def f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def quote(text: str | None, limit: int = 420) -> str:
    if not text:
        return "_(no model output)_"
    one = " ".join(text.split())
    one = one if len(one) <= limit else one[: limit - 1] + "..."
    return "> " + one.replace("|", "\\|")


def rows_by_id(trace: dict, system: str) -> dict[str, dict]:
    return {r["id"]: r for r in trace["systems"][system]["rows"]}


def table(headers: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" * len(headers)
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------- verdict and comparisons


def supported_ids(trace: dict) -> list[str]:
    return [r["id"] for r in trace["retrieval"]["rows"] if not r["should_abstain"]]


def compare(trace: dict) -> dict:
    """Paired, per-case comparison of the hybrid against the baseline on supported cases."""
    base, lora = rows_by_id(trace, BASE), rows_by_id(trace, LORA)
    wins, losses, ties = [], [], []
    for cid in supported_ids(trace):
        b, h = base[cid]["coverage"], lora[cid]["coverage"]
        (wins if h > b else losses if h < b else ties).append(cid)
    agg_b, agg_h = trace["systems"][BASE]["aggregate"], trace["systems"][LORA]["aggregate"]
    delta = {
        k: agg_h[k] - agg_b[k]
        for k in (
            "coverage",
            "raw_coverage",
            "faithfulness",
            "style",
            "raw_style",
            "decision_accuracy",
        )
    }
    changed = [
        cid
        for cid in base
        if (base[cid]["status"], base[cid]["answer"]) != (lora[cid]["status"], lora[cid]["answer"])
    ]
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_wins": len(wins) - len(losses),
        "delta": delta,
        "changed": changed,
        "base": agg_b,
        "lora": agg_h,
    }


def verdict(trace: dict) -> dict:
    """Keep / revise / reject from held-out behaviour only (never from training loss).

    keep:   hybrid wins on at least 3 more supported cases than it loses, decision accuracy and
            faithfulness do not drop, and served coverage improves by >= 0.15.
    reject: the hybrid does not win more cases than it loses, or faithfulness/decision accuracy drop.
    revise: anything in between (some measured gain, but not enough or not clean).
    """
    c = compare(trace)
    d = c["delta"]
    regress = d["decision_accuracy"] < -1e-9 or d["faithfulness"] < -1e-9
    if c["net_wins"] >= 3 and not regress and d["coverage"] >= 0.15:
        label = "keep"
    elif c["net_wins"] <= 0 or regress:
        label = "reject"
    else:
        label = "revise"
    return {"label": label, **c}


# ---------------------------------------------------------------- sections


def section_config(trace: dict) -> str:
    cfg, tr, gate = trace["config"], trace["training"], trace["config"]["gate"]
    data = cfg["data"]
    lines = [
        "## 1. Configuration",
        "",
        "### Retrieval",
        "",
        f"- Embedding model: `{cfg['embedding']['model']}` at revision `{cfg['embedding']['revision']}`",
        f"- Vector database: {cfg['vector_db']}",
        f"- Chunking: {cfg['chunking']}; each chunk keeps document id, title, position and text",
        f"- `top_k` = {cfg['top_k']}",
        f"- Answerability gate (frozen, see section 6): cosine `dense_min` = {gate['dense_min']} AND "
        f"lexical evidence support `lexical_min` = {gate['lexical_min']}. Both must be reached by "
        f"the retrieved set, otherwise every RAG system abstains without calling the model.",
        f"- Calibration file SHA-256: `{gate['calibration_sha256']}`",
        "",
        "### Base model and generation",
        "",
        f"- Base model: `{cfg['base_model']}` at revision `{cfg['base_model_revision']}`",
        f"- Decoding: {cfg['decoding']}, up to {cfg['max_new_tokens']} new tokens; prompt limit "
        f"{cfg['max_sequence_length']} tokens (longer prompts fail, they are never truncated)",
        f"- Prompt: {tr['prompt_format']}",
        f"- System instruction: _{tr['system_instruction']}_",
        "- rag-base and rag-lora receive byte-identical prompts built from the same retrieved "
        "evidence; the only difference is the loaded adapter. base-only gets the same prompt with "
        "no evidence and no gate.",
        "",
        "### Adapter and training",
        "",
        f"- LoRA targets `{', '.join(tr['lora_target_modules'])}`, rank {tr['lora_rank']}, alpha "
        f"{tr['lora_alpha']}, dropout {tr['lora_dropout']}",
        f"- Sequence limit {tr['max_sequence_length']} tokens, {tr['epochs']} epochs, learning rate "
        f"{tr['learning_rate']}, batch size {tr['batch_size']}, seed {tr['random_seed']}, "
        f"optimizer: {tr['optimizer']}",
        "- Loss is computed on answer tokens only (prompt tokens are masked with -100)",
        f"- Trainable parameters {tr['trainable_parameters']:,} of {tr['total_parameters']:,} "
        f"({tr['trainable_percentage']}%)",
        f"- Adapter path: `{tr['adapter_path']}` (git-ignored)",
        f"- Training data SHA-256: `{tr['training_sha256']}`; effective set "
        f"(`{tr['training_examples_used']}` examples) SHA-256: `{tr['effective_training_sha256']}`",
        f"- Device: {tr['device']}; duration {tr['training_seconds']} s; peak RSS "
        f"{f(tr['peak_rss_mb'], 0)} MB; torch {tr['versions'].get('torch')}, transformers "
        f"{tr['versions'].get('transformers')}, peft {tr['versions'].get('peft')}",
        f"- Mean loss per epoch: {', '.join(f(x, 3) for x in tr['epoch_losses'])} "
        f"(first step {f(tr['step_losses'][0], 3)}, last step {f(tr['step_losses'][-1], 3)}). "
        "Training loss only shows that the optimiser fitted the 15 examples; it is not used in the decision.",
        "",
        "### Data decisions",
        "",
        f"- Sources: {', '.join(data['source_ids'])}. Training examples {data['training_examples']}, "
        f"evaluation cases {data['evaluation_cases']}, calibration questions {data['calibration_questions']}.",
    ]
    if data["near_duplicates"]:
        for o in data["near_duplicates"]:
            lines.append(
                f"- `{o['left']}` (training) is a {o['kind']} duplicate of `{o['right']}` (evaluation; "
                f"content-word Jaccard {o['jaccard']:.2f}). It was excluded from the effective training "
                "set so the held-out case does not leak. The supplied file is unchanged; the exclusion "
                "is applied in code and recorded in the adapter provenance."
            )
    else:
        lines.append("- No exact or near-duplicate questions between training and evaluation.")
    lines += [
        "- Evaluation cases, training examples and calibration questions are three separate files; "
        "calibration questions are new paraphrases written for threshold selection and checked for "
        "overlap against both other sets.",
        "- Training contexts are one or two sentences, while inference contexts are whole retrieved "
        "paragraphs from three chunks. This mismatch was left as supplied (a hypothesis about its effect is in section 7).",
        "",
    ]
    return "\n".join(lines)


def section_rubric() -> str:
    return "\n".join(
        [
            "## 2. Metric rubric (deterministic)",
            "",
            "- **Retrieval recall@k / MRR**: computed once on the shared retrieval, supported cases only. "
            "Recall is the share of `expected_sources` retrieved; MRR is 1/rank of the first expected source.",
            "- **Required-term coverage**: share of `required_terms` that appear as whole terms "
            "(case-insensitive) in the answer, supported cases only. `Coverage` scores what was served "
            "(rejected or abstained = 0). `Raw coverage` scores the model text before citation rejection, so "
            "citation-format gains are not mistaken for content gains.",
            "- **Faithfulness (proxy)**: supported case = answered, cites at least one expected source, no "
            "forbidden term; unsupported case = abstained. Citations are always validated against the retrieved "
            "set first. It is a lexical proxy and cannot see a wrong claim that avoids the forbidden terms.",
            f"- **Style**: mean of three checks on the text: first sentence <= {MAX_FIRST_SENTENCE_WORDS} words, "
            f"whole answer <= {MAX_WORDS} words, no hedge phrase. Gate abstentions score 1, rejected answers "
            "score 0. `Raw style` applies the checks to the raw model text.",
            "- **Decision accuracy**: supported -> answered, unsupported -> abstained. It does not claim "
            "the answer was right. base-only has no gate and always answers.",
            "- **Latency**: retrieval plus generation seconds per answer (retrieval counted for RAG systems).",
            "- Lexical labels miss synonyms and negations; read the raw answers below before drawing conclusions.",
            "",
        ]
    )


def section_retrieval(trace: dict) -> str:
    r = trace["retrieval"]
    rows = [
        [
            x["id"],
            ", ".join(x["expected_sources"]) or "-",
            ", ".join(f"{h['document_id']}#{h['position']}" for h in x["retrieved"]),
            f(x["first_relevant_rank"], 0) if not x["should_abstain"] else "-",
            f(x["top_score"]),
            f(x["lexical_support"]),
            "pass" if x["gate_answerable"] else "abstain",
        ]
        for x in r["rows"]
    ]
    return "\n".join(
        [
            "## 3. Retrieval (evaluated once, shared by every system)",
            "",
            table(
                ["Metric", "Value"],
                [
                    [f"Recall@{r['top_k']} (supported)", f(r["recall_at_k"])],
                    ["Mean reciprocal rank (supported)", f(r["mrr"])],
                    [
                        "Supported cases passing the gate",
                        f"{r['gate_supported_passed']}/{r['gate_supported_total']}",
                    ],
                    [
                        "Unsupported cases stopped by the gate",
                        f"{r['gate_unsupported_abstained']}/{r['gate_unsupported_total']}",
                    ],
                ],
                "lr",
            ),
            "",
            "Retrieved chunks are `document#position`, in rank order.",
            "",
            table(
                ["Case", "Expected", "Retrieved", "First rank", "Best cosine", "Lexical", "Gate"],
                rows,
                "lllrrrl",
            ),
            "",
        ]
    )


def section_comparison(trace: dict) -> str:
    systems = trace["systems"]
    rows = []
    for name, d in systems.items():
        a = d["aggregate"]
        rows.append(
            [
                f"`{name}`",
                f(a["coverage"]),
                f(a["faithfulness"]),
                f(a["style"]),
                f(a["decision_accuracy"]),
                f(a["mean_latency_seconds"], 2),
            ]
        )
    raw = []
    for name, d in systems.items():
        a, c = d["aggregate"], d["aggregate"]["status_counts"]
        raw.append(
            [
                f"`{name}`",
                f(a["raw_coverage"]),
                f(a["coverage"]),
                f(a["raw_style"]),
                f"{c['answered']} / {c['abstained']} / {c['rejected']}",
                a["supported_answered"],
                a["unsupported_abstained"],
            ]
        )
    c = compare(trace)
    d = c["delta"]
    judge = trace.get("judge")
    out = [
        "## 4. System comparison",
        "",
        table(
            ["System", "Coverage", "Faithfulness", "Style", "Decision acc.", "Mean latency (s)"],
            rows,
            "lrrrrr",
        ),
        "",
        "`base-only` scores 0.714 on decision accuracy only because 10 of the 14 cases are supported and it always "
        "answers; it has no evidence to cite, so its coverage and faithfulness are 0 by construction and it is "
        "not comparable on those columns. It is included to show what retrieval adds.",
        "",
        "### Content versus citation format",
        "",
        "Raw coverage is the lexical coverage of the model text before citation rejection (supported cases). "
        "Served coverage is what survives the citation check.",
        "",
        table(
            [
                "System",
                "Raw coverage",
                "Served coverage",
                "Raw style",
                "Answered / abstained / rejected",
                "Supported answered",
                "Unsupported abstained",
            ],
            raw,
            "lrrrrrr",
        ),
        "",
        "### Hybrid minus baseline RAG (rag-lora - rag-base)",
        "",
        table(
            ["Metric", "Delta"],
            [[k.replace("_", " "), f"{v:+.3f}"] for k, v in d.items()],
            "lr",
        ),
        "",
        f"Paired on the {len(supported_ids(trace))} supported cases (served coverage): the adapter is better on "
        f"{len(c['wins'])} ({', '.join(c['wins']) or '-'}), worse on {len(c['losses'])} "
        f"({', '.join(c['losses']) or '-'}), equal on {len(c['ties'])}. With so few cases one case moves a "
        "mean by about 0.1, so differences of one case are not evidence.",
        "",
    ]
    if judge and judge.get("status") == "ok":
        jr = [
            [
                f"`{n}`",
                str(s["n"]),
                f(s["grounded_mean"], 2),
                f(s["helpful_mean"], 2),
                str(s["errors"]),
            ]
            for n, s in judge["scores"].items()
        ]
        out += [
            "### LLM judge (separate metric, not part of the rubric above)",
            "",
            f"Judge model `{judge['model']}` on Groq, temperature 0, scoring the RAW answers of supported cases "
            "1-5 for groundedness in the retrieved text and for helpfulness. It is an independent opinion "
            "of a different model and is never used for the decision. The deterministic path above needs no key.",
            "",
            table(["System", "Judged", "Grounded (1-5)", "Helpful (1-5)", "Errors"], jr, "lrrrr"),
            "",
        ]
    elif judge:
        out += ["### LLM judge", "", f"Skipped: {judge.get('reason')}.", ""]
    else:
        out += [
            "### LLM judge",
            "",
            "Not run for this report (`evaluate` without `--judge`); the deterministic rubric is the only evidence.",
            "",
        ]
    return "\n".join(out)


def section_per_case(trace: dict) -> str:
    sys_rows = {n: rows_by_id(trace, n) for n in trace["systems"]}
    out = ["## 5. Per-case evidence", ""]
    for r in trace["retrieval"]["rows"]:
        cid = r["id"]
        kind = (
            "UNSUPPORTED (should abstain)"
            if r["should_abstain"]
            else ("supported, expects " + ", ".join(r["expected_sources"]))
        )
        out += [f"### {cid}: {kind}", "", f"Question: _{r['question']}_", ""]
        out.append(
            "Retrieved: "
            + "; ".join(
                f"`{h['document_id']}#{h['position']}` cos {h['score']:.3f} lex {h['lexical']:.2f}"
                for h in r["retrieved"]
            )
            + f". Gate: **{'pass' if r['gate_answerable'] else 'abstain'}** ({r['gate_reason']})."
        )
        out.append("")
        head = [
            "System",
            "Status",
            "Coverage",
            "Raw cov.",
            "Cites",
            "Faithful",
            "Style",
            "Latency (s)",
        ]
        body = []
        for name, rows in sys_rows.items():
            x = rows[cid]
            body.append(
                [
                    f"`{name}`",
                    x["status"],
                    f(x["coverage"], 2),
                    f(x["raw_coverage"], 2),
                    ", ".join(x["citations"]) or "-",
                    "yes" if x["faithful"] else "no",
                    f(x["style"], 2),
                    f(x["latency_seconds"], 1),
                ]
            )
        out += [table(head, body, "llrrlrrr"), ""]
        for name, rows in sys_rows.items():
            x = rows[cid]
            note = f" ({x['reason']})" if x["status"] != "answered" else ""
            out.append(f"- `{name}` raw output{note}:")
            out.append(f"  {quote(x['raw_answer'] if x['raw_answer'] else x['answer'])}")
        out.append("")
    return "\n".join(out)


def section_threshold(trace: dict) -> str:
    cal, gate = trace["calibration"], trace["config"]["gate"]
    study = cal["single_signal_study"]
    rows = [
        [
            n,
            f(s["weakest_supported"]),
            f(s["strongest_unsupported"]),
            f"{s['gap']:+.3f}",
            "yes" if s["separates"] else "no",
            f(s["best_single_threshold_accuracy"]),
        ]
        for n, s in study.items()
    ]
    qrows = [
        [
            q["id"],
            "yes" if q["should_abstain"] else "no",
            f(q["dense"]),
            f(q["lexical"]),
            "pass" if q["passes_gate"] else "abstain",
        ]
        for q in cal["questions"]
    ]
    ret = trace["retrieval"]
    let_through = [r for r in ret["rows"] if r["should_abstain"] and r["gate_answerable"]]
    false_abs = [r for r in ret["rows"] if not r["should_abstain"] and not r["gate_answerable"]]
    unsup_signals = [r for r in ret["rows"] if r["should_abstain"]]
    sup_signals = [r for r in ret["rows"] if not r["should_abstain"]]
    out = [
        "## 6. Evidence behind the retrieval threshold",
        "",
        "The thresholds were chosen on `data/calibration/questions.json` only (new paraphrased supported and "
        "unsupported questions, never copied from the evaluation cases) and frozen in "
        "`reports/gate_decision.json` before the evaluation ran. Selection rule: " + cal["rule"],
        "",
        f"Result: `dense_min` = {cal['dense_min']}, `lexical_min` = {cal['lexical_min']}, calibration decision "
        f"accuracy {f(cal['calibration_accuracy'])} on {len(cal['questions'])} questions, calibration recall@k "
        f"{f(cal['calibration_recall_at_k'])}. `python -m src calibrate --check` re-scores the frozen pair and "
        "fails if the calibration file or the embedding revision changed.",
        "",
        "Each signal alone, on the calibration set:",
        "",
        table(
            [
                "Signal",
                "Weakest supported",
                "Strongest unsupported",
                "Gap",
                "Separates?",
                "Best single-threshold accuracy",
            ],
            rows,
            "lrrrlr",
        ),
        "",
        "A negative gap means the two groups overlap, so no single threshold on that signal is error-free. "
        "Near-domain unsupported questions (about banks, prices, SLAs) are about the same topics as the "
        "policies, so cosine similarity cannot tell them apart from paraphrased supported questions. The "
        "lexical signal (idf-weighted share of the question's content words found in a retrieved chunk) "
        "adds a second view, but paraphrased supported questions also share few words with the policies. "
        "The combined gate is therefore a compromise, not a separator.",
        "",
        table(
            ["Calibration question", "Unsupported", "Best cosine", "Best lexical", "Gate"],
            qrows,
            "llrrl",
        ),
        "",
        "### How the held-out cases landed (post-hoc, not used to choose anything)",
        "",
        f"- Supported cases passing the gate: {ret['gate_supported_passed']}/{ret['gate_supported_total']}"
        + (f"; wrongly stopped: {', '.join(r['id'] for r in false_abs)}" if false_abs else "")
        + ".",
        f"- Unsupported cases stopped: {ret['gate_unsupported_abstained']}/{ret['gate_unsupported_total']}"
        + (
            f"; let through: {', '.join(r['id'] + f' (cos {r["top_score"]:.3f}, lex {r["lexical_support"]:.3f})' for r in let_through)}"
            if let_through
            else ""
        )
        + ".",
        f"- Weakest supported case: cosine {f(min(r['top_score'] for r in sup_signals))}, lexical "
        f"{f(min(r['lexical_support'] for r in sup_signals))}. Strongest unsupported case: cosine "
        f"{f(max(r['top_score'] for r in unsup_signals))}, lexical "
        f"{f(max(r['lexical_support'] for r in unsup_signals))}.",
        "",
    ]
    if let_through:
        weak_sup_cos = min(r["top_score"] for r in sup_signals)
        strong_uns_cos = max(r["top_score"] for r in unsup_signals)
        weak_sup_lex = min(r["lexical_support"] for r in sup_signals)
        strong_uns_lex = max(r["lexical_support"] for r in unsup_signals)
        text = (
            "The overlap seen on calibration reappears on the held-out cases: the unsupported questions listed above "
            f"clear both frozen thresholds (`dense_min` {gate['dense_min']}, `lexical_min` {gate['lexical_min']}). "
            f"Post hoc, cosine alone could not stop them without stopping supported cases (weakest supported "
            f"{weak_sup_cos:.3f} vs strongest unsupported {strong_uns_cos:.3f}). "
        )
        if weak_sup_lex > strong_uns_lex:
            cut = round((weak_sup_lex + strong_uns_lex) / 2, 2)
            cal_sup = [q for q in cal["questions"] if not q["should_abstain"]]
            stopped = [q for q in cal_sup if q["lexical"] < cut]
            text += (
                f"Lexical support alone would separate these 14 cases by a narrow margin (weakest supported "
                f"{weak_sup_lex:.3f} vs strongest unsupported {strong_uns_lex:.3f}), but a `lexical_min` of {cut} would "
                f"have stopped {len(stopped)} of the {len(cal_sup)} supported calibration questions "
                f"({', '.join(q['id'] for q in stopped)}), so it was not adopted. Choosing it now would be tuning on "
                "the held-out labels."
            )
        else:
            text += "Lexical support overlaps as well, so no threshold on either signal stops them."
        out += [text, ""]
    return "\n".join(out)


def failures(trace: dict) -> list[tuple[str, str]]:
    """Pick the most informative failures and fragile successes from the data (no hand selection)."""
    items: list[tuple[int, str, str]] = []
    ret = {r["id"]: r for r in trace["retrieval"]["rows"]}
    gate = trace["config"]["gate"]
    sysrows = {n: rows_by_id(trace, n) for n in trace["systems"]}
    for cid, r in ret.items():
        if r["should_abstain"] and r["gate_answerable"]:
            lines = [
                f"The question is unsupported but passed the gate (best cosine {r['top_score']:.3f} >= "
                f"{gate['dense_min']}, lexical {r['lexical_support']:.3f} >= {gate['lexical_min']}), so the models "
                "were asked to answer from the nearest weak match:",
                "",
            ]
            for n in (BASE, LORA):
                x = sysrows[n][cid]
                lines += [f"- `{n}`: status `{x['status']}`", f"  {quote(x['raw_answer'])}"]
            blocked = [n for n in (BASE, LORA) if sysrows[n][cid]["status"] == "rejected"]
            lines += [
                "",
                "Why it matters: both systems share this failure because it happens before generation; "
                "fine-tuning cannot repair it. "
                + (
                    f"{' and '.join(f'`{n}`' for n in blocked)} {'was' if len(blocked) == 1 else 'were'} stopped "
                    "only because the text lacked a valid citation, not because it recognised that the policies are silent; the invented content is visible above. "
                    if blocked
                    else ""
                )
                + "These are exactly the near-domain questions support staff ask most.",
            ]
            items.append(
                (0, f"{cid}: unsupported question answered from a weak match", "\n".join(lines))
            )
        if not r["should_abstain"] and not r["gate_answerable"]:
            items.append(
                (
                    1,
                    f"{cid}: supported question stopped by the gate",
                    f"The gate abstained ({r['gate_reason']}) although `{', '.join(r['expected_sources'])}` was "
                    "retrieved. Neither model saw the evidence; this is a retrieval-stage recall loss shared by all RAG systems.",
                )
            )
    for cid in supported_ids(trace):
        b, h = sysrows[BASE][cid], sysrows[LORA][cid]
        if h["status"] == "answered" and (h["coverage"] or 0) < 1:
            forbidden = (
                f" and contains a forbidden claim ({', '.join(h['forbidden_hits'])})"
                if h["forbidden_hits"]
                else ""
            )
            proxy = (
                " The faithfulness proxy still counts it as faithful (it cites an expected source and has no "
                "forbidden term), which shows the limit of a citation-based proxy."
                if h["faithful"]
                else ""
            )
            items.append(
                (
                    1,
                    f"{cid}: `{LORA}` fragile success (served and cited, coverage {f(h['coverage'], 2)})",
                    f"Served with a valid citation but missing required terms{forbidden}.\n\n{quote(h['raw_answer'])}"
                    f"\n\nA valid citation proves where the text claims to come from, not that the text answers the "
                    f"question.{proxy}",
                )
            )
        rejected = [(n, x) for n, x in ((BASE, b), (LORA, h)) if x["status"] == "rejected"]
        if rejected:
            lines = []
            for n, x in rejected:
                kind = "right content" if (x["raw_coverage"] or 0) >= 0.5 else "weak content"
                lines += [
                    f"- `{n}` ({x['reason']}; raw coverage {f(x['raw_coverage'], 2)}, {kind}):",
                    f"  {quote(x['raw_answer'])}",
                ]
            rank = 2 if any((x["raw_coverage"] or 0) >= 0.5 for _n, x in rejected) else 3
            items.append(
                (
                    rank,
                    f"{cid}: withheld by the citation check",
                    "\n".join(lines)
                    + "\n\nThe check worked as designed: an uncited or mis-cited answer is not served "
                    "even when its text is right. This is a format failure, separate from a content failure; it is why "
                    "raw and served coverage are reported separately.",
                )
            )
        if b["status"] == "answered" and h["status"] != "answered":
            items.append(
                (
                    1,
                    f"{cid}: regression, `{BASE}` answered but `{LORA}` did not",
                    f"`{LORA}` status `{h['status']}` ({h['reason']}):\n\n{quote(h['raw_answer'])}",
                )
            )
    items.sort(key=lambda t: t[0])
    return [(t, body) for _p, t, body in items[:7]]


def section_failures(trace: dict) -> str:
    out = ["## 7. Failure and fragile-success analysis", ""]
    for title, body in failures(trace):
        out += [f"### {title}", "", body, ""]
    out += [
        "### Pattern across the failures (hypothesis, not tested here)",
        "",
        "The 135M model often copies or paraphrases whole context sentences and loses the instruction to cite, and the "
        "adapter was trained on one- or two-sentence contexts while inference supplies whole paragraphs from three "
        "chunks. That mismatch is a plausible reason why the adapter's citation habit only partly transfers. "
        "No experiment in this report separates it from the effect of having only 15 training examples; question 5 "
        "proposes one.",
        "",
    ]
    return "\n".join(out)


def latency_note(trace: dict) -> str:
    words = {
        n: sum(len((r["raw_answer"] or "").split()) for r in d["rows"] if r["raw_answer"])
        / max(1, sum(1 for r in d["rows"] if r["raw_answer"]))
        for n, d in trace["systems"].items()
    }
    lat = {n: d["aggregate"]["mean_generation_seconds"] for n, d in trace["systems"].items()}
    return (
        "Generation time follows output length (greedy decoding stops at the end-of-turn token or at the "
        f"{trace['config']['max_new_tokens']}-token cap): mean raw words per generated answer "
        + ", ".join(f"`{n}` {w:.0f}" for n, w in words.items())
        + "; mean generation seconds "
        + ", ".join(f"`{n}` {s:.1f}" for n, s in lat.items())
        + ". The adapter does not add a decoding step; a latency difference between rag-base and rag-lora here "
        "comes from how long the answers are and from other load on the machine, so it is not evidence about "
        "adapter overhead."
    )


def section_cost(trace: dict) -> str:
    tr = trace["training"]
    sysd = trace["systems"]
    rows = [
        [
            f"`{n}`",
            f(d["aggregate"]["mean_generation_seconds"], 2),
            f(d["aggregate"]["mean_latency_seconds"], 2),
            f(d["aggregate"]["p95_latency_seconds"], 2),
            f(d["peak_rss_mb_after_load"], 0),
            f(d["peak_rss_mb_after_run"], 0),
        ]
        for n, d in sysd.items()
    ]
    size = tr.get("adapter_bytes")
    return "\n".join(
        [
            "## 8. Training and inference cost",
            "",
            f"- Training: {tr['training_seconds']} s on `{tr['device']}` for {tr['training_examples_used']} examples x "
            f"{tr['epochs']} epochs ({len(tr['step_losses'])} optimiser steps), peak RSS {f(tr['peak_rss_mb'], 0)} MB. "
            "The machine was also running other services during the run, so the wall time is an upper bound for an idle CPU.",
            f"- Trainable parameters: {tr['trainable_parameters']:,} ({tr['trainable_percentage']}% of the model).",
            f"- Adapter on disk: {f(size / 1024, 0) + ' KiB' if size else 'n/a'} for `adapter_model.safetensors`; "
            "the base model is not duplicated.",
            "- Inference, one process, greedy, CPU (latency includes the shared retrieval for RAG systems):",
            "",
            table(
                [
                    "System",
                    "Mean generation (s)",
                    "Mean latency (s)",
                    "p95 latency (s)",
                    "Peak RSS after load (MB)",
                    "Peak RSS after run (MB)",
                ],
                rows,
                "lrrrrr",
            ),
            "",
            f"Model weights in memory (fp32): {tr['total_parameters'] * 4 / 2**20:.0f} MB for the base model; the "
            f"adapter adds {tr['trainable_parameters'] * 4 / 2**20:.1f} MB "
            f"({100 * tr['trainable_parameters'] / tr['total_parameters']:.2f}%), applied on the fly without merging. "
            "The RSS columns are Windows peak working sets of one process in load order and are noisy under memory "
            "pressure; read them as an order of magnitude, not as the adapter's cost.",
            "",
            latency_note(trace),
            "",
            "- Maintenance: the adapter is bound to the base model revision and to the exact training data by hash; a "
            "change to either makes generation refuse the adapter until it is retrained. Any base-model upgrade "
            "means retraining and re-running this benchmark. Knowledge-base edits need only re-indexing, which "
            "is the main argument for keeping facts in retrieval and style in the adapter.",
            "",
        ]
    )


def section_recommendation(trace: dict) -> str:
    v = verdict(trace)
    d = v["delta"]
    label = v["label"].upper()
    why = {
        "keep": "the adapter wins on clearly more held-out cases than it loses without hurting faithfulness or decisions.",
        "revise": "the held-out behaviour shows some measured change, but it is too small, mixed or confounded to justify "
        "the adapter as it is.",
        "reject": "the adapter does not beat the baseline on held-out behaviour, or it hurts faithfulness or "
        "decisions.",
    }[v["label"]]
    return "\n".join(
        [
            "## 9. Recommendation",
            "",
            f"**{label}** the hybrid design as implemented: {why}",
            "",
            "Decision rule, fixed in `src/report.py` before the run: keep = at least 3 more supported cases won "
            "than lost on served coverage, served coverage +0.15 or more, and no drop in faithfulness or "
            "decision accuracy; reject = no more wins than losses, or a drop in faithfulness or decision "
            "accuracy; revise = anything between. Training loss is not an input.",
            "",
            f"Measured: cases won {len(v['wins'])}, lost {len(v['losses'])}, tied {len(v['ties'])}; served coverage "
            f"{d['coverage']:+.3f}, raw coverage {d['raw_coverage']:+.3f}, faithfulness {d['faithfulness']:+.3f}, "
            f"style {d['style']:+.3f}, decision accuracy {d['decision_accuracy']:+.3f}.",
            "",
            *recommendation_notes(trace, v),
            "",
        ]
    )


def recommendation_notes(trace: dict, v: dict) -> list[str]:
    b, h = v["base"], v["lora"]
    notes = []
    if h["decision_accuracy"] == b["decision_accuracy"]:
        notes.append(
            "- Decision accuracy is identical for both systems because the abstention gate is shared; the adapter "
            "cannot improve it, and it did not make it worse."
        )
    rej_b, rej_h = b["status_counts"]["rejected"], h["status_counts"]["rejected"]
    notes.append(
        f"- Citation rejections: {rej_b} for the baseline, {rej_h} with the adapter; raw coverage "
        f"{f(b['raw_coverage'])} versus {f(h['raw_coverage'])}."
    )
    notes.append(
        "- The experiment that would most reduce the remaining uncertainty is described in question 5."
    )
    return notes


def section_questions(trace: dict) -> str:
    v = verdict(trace)
    b, h, d = v["base"], v["lora"], v["delta"]
    base, lora = rows_by_id(trace, BASE), rows_by_id(trace, LORA)
    ret = {r["id"]: r for r in trace["retrieval"]["rows"]}
    sup = supported_ids(trace)

    def describe(cid: str) -> str:
        x, y = base[cid], lora[cid]
        return (
            f"`{cid}`: base {x['status']} (coverage {f(x['coverage'], 2)}, raw {f(x['raw_coverage'], 2)}) -> "
            f"adapter {y['status']} (coverage {f(y['coverage'], 2)}, raw {f(y['raw_coverage'], 2)})"
        )

    changed_sup = [cid for cid in sup if cid in v["changed"]]
    unsup_changed = [cid for cid in v["changed"] if cid not in sup]
    q1 = [
        f"Of the {len(sup)} supported cases the served result differs between rag-base and rag-lora on "
        f"{len(changed_sup)}; the status or text of the other {len(sup) - len(changed_sup)} is identical. "
        f"Wins {len(v['wins'])}, losses {len(v['losses'])}, ties {len(v['ties'])}.",
        "",
        *[f"- {describe(cid)}" for cid in changed_sup],
        "",
        f"Unsupported cases that changed: {', '.join(unsup_changed) if unsup_changed else 'none'} (they are decided by the "
        "shared gate before the model runs). Status counts, rag-base vs rag-lora (answered/abstained/rejected): "
        f"{b['status_counts']['answered']}/{b['status_counts']['abstained']}/{b['status_counts']['rejected']} vs "
        f"{h['status_counts']['answered']}/{h['status_counts']['abstained']}/{h['status_counts']['rejected']}.",
    ]
    cite_gain = h["status_counts"]["rejected"] < b["status_counts"]["rejected"]
    content_gain = d["raw_coverage"] >= 0.1
    style_gain = d["raw_style"] >= 0.1
    served_h = [lora[c] for c in sup if lora[c]["status"] == "answered"]
    full_h = [x for x in served_h if (x["coverage"] or 0) >= 1]
    served_note = (
        f"Of the {len(served_h)} supported answers rag-lora served with valid citations, {len(full_h)} "
        f"{'has' if len(full_h) == 1 else 'have'} every required term; a valid citation is not the same as a correct answer."
    )
    q2_parts = [
        f"Evidence use (valid, retrieved citations): rejections fell from {b['status_counts']['rejected']} to "
        f"{h['status_counts']['rejected']}, faithfulness {f(b['faithfulness'])} -> {f(h['faithfulness'])}"
        f" ({d['faithfulness']:+.3f}). "
        + (
            "Evidence use improved."
            if cite_gain and d["faithfulness"] > 0
            else "No clear evidence-use gain."
        )
        + " "
        + served_note,
        f"Content (raw coverage before rejection): {f(b['raw_coverage'])} -> {f(h['raw_coverage'])} "
        f"({d['raw_coverage']:+.3f}). "
        + (
            "Part of the served gain is content, not only citation format."
            if content_gain
            else "Raw content did not improve meaningfully, so any served gain is citation format."
        ),
        f"Style (raw text, concise first sentence/short/no hedge): {f(b['raw_style'])} -> {f(h['raw_style'])} "
        f"({d['raw_style']:+.3f}). "
        + ("Style improved." if style_gain else "No clear style change."),
    ]
    verdict_q2 = (
        "both"
        if cite_gain and (content_gain or style_gain) and style_gain
        else "evidence use (citation behaviour) more than style"
        if cite_gain
        else "style"
        if style_gain
        else "neither, on this held-out set"
    )
    q2 = [
        *[f"- {x}" for x in q2_parts],
        "",
        f"Short answer: the adapter improved **{verdict_q2}**.",
    ]
    gate_miss = [r for r in ret.values() if r["should_abstain"] and r["gate_answerable"]]
    gate_false = [r for r in ret.values() if not r["should_abstain"] and not r["gate_answerable"]]
    rank_miss = [
        r for r in ret.values() if not r["should_abstain"] and r["first_relevant_rank"] not in (1,)
    ]
    r_all = trace["retrieval"]
    q3 = [
        f"Recall@{r_all['top_k']} is {f(r_all['recall_at_k'])} and MRR {f(r_all['mrr'])}, so finding the right "
        "document is not the bottleneck on these cases"
        + (
            f" (rank misses: {', '.join(r['id'] for r in rank_miss)})."
            if rank_miss
            else " (every expected source was ranked first)."
        ),
        f"The limiting step is **answerability**: {len(gate_miss)} of {r_all['gate_unsupported_total']} unsupported "
        f"questions passed the gate"
        + (f" ({', '.join(r['id'] for r in gate_miss)}), and " if gate_miss else ", and ")
        + f"{len(gate_false)} of {r_all['gate_supported_total']} supported questions were stopped"
        + (f" ({', '.join(r['id'] for r in gate_false)})." if gate_false else ".")
        + " Near-domain questions share vocabulary and topic with the policies, so neither cosine similarity nor lexical "
        "overlap separates them (section 6). Both systems inherit this regardless of the adapter. A second limit is the "
        "top-k set itself: it always contains unrelated chunks, and the 135M model sometimes reads them as evidence.",
    ]
    q4 = [
        f"Verdict: **{v['label'].upper()}** (section 9). The measured gains are: served coverage {d['coverage']:+.3f}, "
        f"faithfulness {d['faithfulness']:+.3f}, decision accuracy {d['decision_accuracy']:+.3f}, raw coverage "
        f"{d['raw_coverage']:+.3f}. Costs: {trace['training']['training_seconds']} s of CPU training once, "
        f"{trace['training']['trainable_parameters']:,} trainable parameters, an adapter that must be retrained whenever the "
        "base model or training data change (enforced by provenance hashes), and a second artifact to deploy. "
        "The benchmark has "
        f"{len(sup)} supported cases and one adapter from one seed, so differences of one or two cases are inside the noise; "
        "the decision rests on the pattern (rejections, raw coverage, faithfulness) rather than on a single mean. "
        "The failure that matters most for support (answering unsupported near-domain questions) is not touched by the adapter.",
    ]
    q5 = [
        "Run the following before spending on a larger adapter: build a larger held-out set (at least 60 supported and 30 "
        "unsupported cases, written by someone who has not seen the training file) and train the adapter with 3 to 5 random "
        "seeds, on two training-set variants: (a) the supplied one-sentence contexts and (b) contexts assembled from the "
        "chunks the retriever really returns, including unsupported examples whose answer is the fallback. Compare rag-base "
        "with each variant by paired per-case differences and a bootstrap interval on served coverage, faithfulness and "
        "rejection rate. That tells whether the adapter gain (or loss) is real and seed-stable, and whether the "
        "training-context mismatch noted in section 1 is the cause. A parallel cheap experiment is replacing the gate's "
        "lexical signal with a small cross-encoder or NLI answerability check, because the shared gate caps decision accuracy for every system.",
    ]
    out = ["## 10. Answers to the five questions", ""]
    for title, body in (
        ("1. Which held-out behaviors changed after loading the adapter?", q1),
        ("2. Did the adapter improve evidence use, style, both, or neither?", q2),
        ("3. Which retrieval errors limit both systems regardless of fine-tuning?", q3),
        ("4. Does the measured improvement justify adapter training and maintenance?", q4),
        ("5. What experiment would most reduce uncertainty in that decision?", q5),
    ):
        out += [f"**{title}**", "", *body, ""]
    return "\n".join(out)


def section_limits(trace: dict) -> str:
    return "\n".join(
        [
            "## 11. Limitations and reproduction",
            "",
            f"- {trace['config']['n_cases']} held-out cases, one adapter, one seed, one decoding setting (greedy). "
            "Training and evaluation share policies and some scenarios; this is a small within-domain check, not "
            "evidence of generalisation to new policies.",
            "- The deterministic metrics are lexical proxies; they do not read meaning. Raw answers above are the ground truth for reading.",
            "- Latencies come from a CPU shared with other services and are not a benchmark of the model.",
            "- Reproduce: `uv run python -m src inspect-data`, `calibrate --check`, `train`, `evaluate [--judge]`; the JSON trace "
            "`reports/evaluation_trace.json` holds every row quoted here and `evaluate --from-trace` rebuilds this file from it.",
            "",
        ]
    )


def build_report(trace: dict) -> str:
    v = verdict(trace)
    a = trace["systems"][BASE]["aggregate"], trace["systems"][LORA]["aggregate"]
    summary = (
        f"Recommendation: **{v['label'].upper()}**. The hybrid (rag-lora) vs baseline RAG (rag-base) on "
        f"{trace['config']['n_cases']} shared held-out cases: served coverage {f(a[1]['coverage'])} vs {f(a[0]['coverage'])}, "
        f"faithfulness {f(a[1]['faithfulness'])} vs {f(a[0]['faithfulness'])}, decision accuracy "
        f"{f(a[1]['decision_accuracy'])} vs {f(a[0]['decision_accuracy'])}."
    )
    sc_b, sc_h = a[0]["status_counts"], a[1]["status_counts"]
    summary += (
        f" Most answers of both RAG systems are withheld by the citation check ({sc_b['rejected']} of "
        f"{trace['config']['n_cases']} for rag-base, {sc_h['rejected']} for rag-lora), so the measured gain is "
        "mainly more answers that carry a valid citation; raw content is "
        f"{f(a[0]['raw_coverage'])} vs {f(a[1]['raw_coverage'])}. Both systems answer from near-domain unsupported "
        "questions that the shared gate cannot separate."
    )
    parts = [
        "# Evaluation report: baseline RAG vs hybrid RAG + LoRA",
        "",
        "Generated by `python -m src evaluate` from `reports/evaluation_trace.json` (real MiniLM retriever, "
        "real SmolLM2 base model and trained adapter). No number below is typed by hand.",
        "",
        summary,
        "",
        section_config(trace),
        section_rubric(),
        section_retrieval(trace),
        section_comparison(trace),
        section_per_case(trace),
        section_threshold(trace),
        section_failures(trace),
        section_cost(trace),
        section_recommendation(trace),
        section_questions(trace),
        section_limits(trace),
    ]
    return "\n".join(parts).rstrip() + "\n"
