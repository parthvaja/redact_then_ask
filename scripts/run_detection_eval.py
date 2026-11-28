#!/usr/bin/env python3
"""Run detection evaluation on hand-labeled gold data.

Evaluates multiple system configurations and fills the detection
comparison table in reports/RESULTS.md.

Configurations tested:
  - Ours: regex only
  - Ours: NER only
  - Ours: full (no routing)
  - Ours: full (with routing)
  - Presidio (default) — if installed

Output:
  reports/tables/detection_handlabel_*.csv
  reports/tables/detection_handlabel_*.md
  reports/tables/comparison_handlabel.md
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rta.config import get_config
from rta.eval.match import match_overlap
from rta.eval.metrics import per_label_metrics
from rta.eval.report import generate_report
from rta.ingest import load
from rta.resolve import merge
from rta.schema import GoldDoc, Span, read_gold_docs_jsonl
from rta.taxonomy import DIRECT_IDENTIFIERS

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _eval_system(
    gold_docs: list[GoldDoc],
    predict_fn,
    name: str,
) -> dict[str, dict[str, Any]]:
    """Evaluate a predict_fn on gold docs and return per-label metrics."""
    all_tp: list[Span] = []
    all_fp: list[Span] = []
    all_fn: list[Span] = []

    for gdoc in gold_docs:
        pred = predict_fn(gdoc)
        tp, fp, fn = match_overlap(pred, gdoc.spans)
        all_tp.extend(tp)
        all_fp.extend(fp)
        all_fn.extend(fn)

    metrics = per_label_metrics(all_tp, all_fp, all_fn)

    # Compute direct-ID recall
    direct_tp = [s for s in all_tp if s.label in DIRECT_IDENTIFIERS]
    direct_fn = [s for s in all_fn if s.label in DIRECT_IDENTIFIERS]
    total_direct = len(direct_tp) + len(direct_fn)
    direct_recall = len(direct_tp) / total_direct if total_direct > 0 else 0.0
    metrics["_direct_id_recall"] = {"value": direct_recall}

    # Compute leak rate on redacted text
    from rta.eval.metrics import leak_rate as compute_leak_rate
    from rta.redact import apply as redact_apply

    total_leak = 0.0
    for gdoc in gold_docs:
        pred = predict_fn(gdoc)
        doc = load(gdoc.text)
        result = redact_apply(doc, pred, mode="placeholder")
        lr = compute_leak_rate(gdoc.spans, result.text, gdoc.text)
        total_leak += lr
    avg_leak = total_leak / len(gold_docs) if gold_docs else 0.0
    metrics["_leak_rate"] = {"value": avg_leak}

    logger.info(
        "  %s: micro-F1=%.4f  direct-ID-recall=%.4f  leak=%.4f",
        name,
        metrics.get("micro", {}).get("f1", 0.0),
        direct_recall,
        avg_leak,
    )
    return metrics


def _predict_regex_only(gdoc: GoldDoc) -> list[Span]:
    """Regex-only detection."""
    from rta.detect.regex import run as regex_run

    doc = load(gdoc.text)
    spans = regex_run(doc, doc_type=gdoc.doc_type)
    return merge(spans, doc_text=doc.text)


def _predict_ner_only(gdoc: GoldDoc) -> list[Span]:
    """NER-only detection."""
    from rta.detect.ner import run as ner_run

    doc = load(gdoc.text)
    try:
        spans = ner_run(doc)
    except Exception:
        spans = []
    return merge(spans, doc_text=doc.text)


def _predict_full_no_routing(gdoc: GoldDoc) -> list[Span]:
    """Full pipeline without doc-type routing (only common rules)."""
    from rta.detect.ner import run as ner_run
    from rta.detect.regex import run as regex_run

    doc = load(gdoc.text)
    regex_spans = regex_run(doc, doc_types=["common"])
    try:
        ner_spans = ner_run(doc)
    except Exception:
        ner_spans = []
    return merge(regex_spans + ner_spans, doc_text=doc.text)


def _predict_full(gdoc: GoldDoc) -> list[Span]:
    """Full pipeline with routing."""
    from rta.detect.ner import run as ner_run
    from rta.detect.regex import run as regex_run
    from rta.detect.rules import boost_ner_scores, get_title_cues

    doc = load(gdoc.text)
    doc_types = [gdoc.doc_type] if gdoc.doc_type else []
    regex_spans = regex_run(doc, doc_types=doc_types)
    try:
        ner_spans = ner_run(doc)
        title_cues = get_title_cues(doc_types)
        if title_cues:
            ner_spans = boost_ner_scores(ner_spans, doc.text, title_cues)
    except Exception:
        ner_spans = []
    return merge(regex_spans + ner_spans, doc_text=doc.text)


def _predict_presidio(gdoc: GoldDoc) -> list[Span]:
    """Presidio baseline."""
    from rta.eval.presidio_baseline import run_presidio

    return run_presidio(gdoc.text)


def run_eval() -> None:
    """Run evaluation on hand-labeled gold set."""
    cfg = get_config()
    gold_path = Path(cfg.paths.data) / "gold" / "handlabel.jsonl"
    tbl_dir = Path(cfg.paths.reports) / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    if not gold_path.exists():
        logger.error("Gold annotations not found: %s", gold_path)
        return

    gold_docs = read_gold_docs_jsonl(gold_path)
    logger.info("Loaded %d gold documents", len(gold_docs))

    systems: dict[str, Any] = {
        "regex_only": _predict_regex_only,
        "ner_only": _predict_ner_only,
        "full_no_routing": _predict_full_no_routing,
        "full": _predict_full,
    }

    # Try Presidio
    try:
        from presidio_analyzer import AnalyzerEngine  # noqa: F401

        systems["presidio"] = _predict_presidio
    except ImportError:
        logger.info("Presidio not installed — skipping baseline")

    all_metrics: dict[str, dict] = {}
    for name, predict_fn in systems.items():
        logger.info("--- Evaluating: %s ---", name)
        metrics = _eval_system(gold_docs, predict_fn, name)
        all_metrics[name] = metrics
        generate_report(metrics, name, "handlabel", tbl_dir)

    # Write combined summary table
    summary_path = tbl_dir / "detection_summary.md"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write("# Detection Performance Summary (hand-labeled)\n\n")
        f.write("| System | Direct-ID Recall | Micro F1 | Micro F2 | Leak Rate |\n")
        f.write("|---|---|---|---|---|\n")

        display_names = {
            "presidio": "Presidio (default)",
            "regex_only": "Ours: regex only",
            "ner_only": "Ours: NER only",
            "full_no_routing": "Ours: full (no routing)",
            "full": "Ours: full",
        }
        for key in ["presidio", "regex_only", "ner_only", "full_no_routing", "full"]:
            if key not in all_metrics:
                continue
            m = all_metrics[key]
            micro = m.get("micro", {})
            direct = m.get("_direct_id_recall", {}).get("value", 0.0)
            leak = m.get("_leak_rate", {}).get("value", 0.0)
            f1 = micro.get("f1", 0.0)
            f2 = micro.get("f2", 0.0)
            f.write(
                f"| {display_names.get(key, key)} "
                f"| {direct:.4f} "
                f"| {f1:.4f} "
                f"| {f2:.4f} "
                f"| {leak:.4f} |\n"
            )

    logger.info("Wrote %s", summary_path)

    # Also write CSV
    csv_path = tbl_dir / "detection_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "direct_id_recall", "micro_f1", "micro_f2", "leak_rate"])
        for key in ["presidio", "regex_only", "ner_only", "full_no_routing", "full"]:
            if key not in all_metrics:
                continue
            m = all_metrics[key]
            micro = m.get("micro", {})
            writer.writerow(
                [
                    key,
                    f"{m.get('_direct_id_recall', {}).get('value', 0.0):.4f}",
                    f"{micro.get('f1', 0.0):.4f}",
                    f"{micro.get('f2', 0.0):.4f}",
                    f"{m.get('_leak_rate', {}).get('value', 0.0):.4f}",
                ]
            )
    logger.info("Wrote %s", csv_path)


def run_classifier_eval() -> None:
    """Report classifier performance if model is trained."""
    cfg = get_config()
    model_path = Path(cfg.classify.path)
    meta_path = model_path.with_suffix(".meta.json")
    tbl_dir = Path(cfg.paths.reports) / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        report = meta.get("test_report", {})
        accuracy = report.get("accuracy", 0.0)
        macro_f1 = report.get("macro avg", {}).get("f1-score", 0.0)
        logger.info("Classifier — Accuracy: %.4f  Macro-F1: %.4f", accuracy, macro_f1)

        md_path = tbl_dir / "classifier_performance.md"
        with md_path.open("w", encoding="utf-8") as f:
            f.write("# Classifier Performance\n\n")
            f.write("| Metric | Value |\n")
            f.write("|---|---|\n")
            f.write(f"| Accuracy | {accuracy:.4f} |\n")
            f.write(f"| Macro F1 | {macro_f1:.4f} |\n")

            # Per-class breakdown
            f.write("\n## Per-class metrics\n\n")
            f.write("| Class | Precision | Recall | F1 | Support |\n")
            f.write("|---|---|---|---|---|\n")
            for cls in sorted(report):
                if cls in ("accuracy", "macro avg", "weighted avg"):
                    continue
                m = report[cls]
                f.write(
                    f"| {cls} | {m['precision']:.4f} | {m['recall']:.4f} "
                    f"| {m['f1-score']:.4f} | {int(m['support'])} |\n"
                )

        logger.info("Wrote %s", md_path)
    elif model_path.exists():
        logger.info("Classifier model found but no metadata — run `rta classify train` to generate")
    else:
        logger.info("No classifier model found — run `rta classify train` first")


if __name__ == "__main__":
    run_eval()
    run_classifier_eval()
