#!/usr/bin/env python3
"""
Recompute ``ner_entity_precision``, ``ner_entity_recall``, ``ner_entity_f1`` in existing ``*_qa.csv``
(and matching ``*_scores.csv``) using the same NER as ``guideline_methods.run_evaluation``, then
optionally rewrite aggregate ``metrics*.csv`` in that directory.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import guideline_methods as gm  # noqa: E402

NER_KEYS: Sequence[str] = ("ner_entity_precision", "ner_entity_recall", "ner_entity_f1")
METRICS_AVERAGED = "metrics_averaged_per_method.csv"
METRICS_PER_EX = "metrics_per_example_all_methods.csv"
METRICS_TOPIC = "metrics_averaged_per_topic_per_method.csv"


def _row_ner_incomplete(r: Dict[str, Any]) -> bool:
    for k in NER_KEYS:
        v = r.get(k)
        if v is None:
            return True
        s = str(v).strip()
        if s == "":
            return True
        try:
            float(s.replace(",", ""))
        except (TypeError, ValueError):
            return True
    return False


def _as_float_str(v: Any) -> str:
    if v is None or v == "":
        return ""
    try:
        return f"{float(v):.6f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v).strip()


def _read_csv_rows(path: Path) -> tuple[List[Dict[str, str]], List[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fieldnames = list(r.fieldnames or [])
        rows = [dict(x) for x in r]
    return rows, fieldnames


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})


def _merge_fieldnames(base: List[str], extra: Sequence[str]) -> List[str]:
    seen = set(base)
    out = list(base)
    for k in extra:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _ensure_ner_fieldnames(fieldnames: List[str]) -> List[str]:
    fn = [f for f in fieldnames if f not in NER_KEYS]
    if "word_f1" in fn:
        i = fn.index("word_f1") + 1
        return fn[:i] + list(NER_KEYS) + fn[i:]
    return _merge_fieldnames(fn, list(NER_KEYS))


def _format_ner_float_columns(rows: List[Dict[str, Any]]) -> None:
    for r in rows:
        for k in NER_KEYS:
            v = r.get(k)
            if isinstance(v, (int, float)):
                r[k] = _as_float_str(v)


def _sync_scores_from_qa(
    qa_rows: List[Dict[str, Any]], scores_path: Path, *, dry_run: bool
) -> bool:
    if not scores_path.is_file():
        return False
    s_rows, s_fields = _read_csv_rows(scores_path)
    if len(s_rows) != len(qa_rows):
        print(
            f"  WARN: row count mismatch {scores_path.name} ({len(s_rows)}) vs QA ({len(qa_rows)}); "
            f"not updating scores",
            file=sys.stderr,
        )
        return False
    s_fields = _ensure_ner_fieldnames(s_fields)
    for i, sr in enumerate(s_rows):
        for k in NER_KEYS:
            sr[k] = _as_float_str(qa_rows[i].get(k))
    if not dry_run:
        _write_csv(scores_path, s_rows, s_fields)
    print(f"  updated {scores_path.name} ({len(s_rows)} rows)")
    return True


def _rebuild_metrics_csvs_in_dir(
    out_dir: Path,
    *,
    dry_run: bool,
    quiet: bool = False,
    enrich_with_method_meta: bool = False,
    qa_source_dir: Optional[Path] = None,
) -> None:
    """Rewrite the three ``metrics*.csv`` files in ``out_dir`` from all ``*_qa.csv`` in ``qa_source_dir``.

    When ``qa_source_dir`` is None (default), read ``*_qa.csv`` from ``out_dir`` (same as before).
    """
    qa_dir = (qa_source_dir or out_dir).resolve()
    qa_paths = sorted(qa_dir.glob("*_qa.csv"))
    if not qa_paths:
        return

    if dry_run:
        if not quiet:
            n = len(qa_paths)
            extra = " (+ base_method / main_model columns)" if enrich_with_method_meta else ""
            src_note = f" (from {qa_dir})" if qa_source_dir is not None else ""
            print(
                f"  [dry-run] would rewrite {METRICS_AVERAGED}, {METRICS_PER_EX}, {METRICS_TOPIC} "
                f"in {out_dir.resolve()} from {n} *_qa.csv{src_note}{extra}"
            )
        return

    if enrich_with_method_meta:
        per_ex_headers = [
            "method",
            "base_method",
        ] + [k for k in gm.HEADERS_SCORES if k != "method"]
        topic_avg_headers = [
            "method",
            "base_method",
            "main_model",
            "topic",
            "n_examples",
            "n_with_gold",
            "answer_word_len_mean",
            "sacrebleu_mean",
            "rougeL_f_mean",
            "word_precision_mean",
            "word_recall_mean",
            "word_f1_mean",
            "ner_entity_precision_mean",
            "ner_entity_recall_mean",
            "ner_entity_f1_mean",
        ]
    else:
        per_ex_headers = ["method"] + [k for k in gm.HEADERS_SCORES if k != "method"]
        topic_avg_headers = [
            "method",
            "topic",
            "n_examples",
            "n_with_gold",
            "answer_word_len_mean",
            "sacrebleu_mean",
            "rougeL_f_mean",
            "word_precision_mean",
            "word_recall_mean",
            "word_f1_mean",
            "ner_entity_precision_mean",
            "ner_entity_recall_mean",
            "ner_entity_f1_mean",
        ]

    all_avg_rows: List[Dict[str, Any]] = []
    all_per_ex: List[Dict[str, Any]] = []
    all_topic_rows: List[Dict[str, Any]] = []

    for qa_path in qa_paths:
        rows, _ = _read_csv_rows(qa_path)
        if not rows:
            continue
        stem = qa_path.name[: -len("_qa.csv")]
        if enrich_with_method_meta:
            report_key = stem
            base_method = (rows[0].get("method") or "").strip()
            file_main = (rows[0].get("main_model") or "").strip()
            safe_key = report_key
        else:
            safe_key = (rows[0].get("method") or stem).strip() or stem
        rows_with_gold = [r for r in rows if (r.get("gold_answer") or "").strip()]

        if enrich_with_method_meta:
            avg_row: Dict[str, Any] = {
                "method": report_key,
                "base_method": base_method,
                "main_model": file_main,
                "n_examples": len(rows),
            }
        else:
            avg_row = {
                "method": safe_key,
                "n_examples": len(rows),
            }
        avg_row.update(
            {
                "n_with_gold": len(rows_with_gold),
                "answer_word_len_mean": gm._mean_answer_word_length(rows),  # type: ignore[misc]
                "sacrebleu_mean": gm._mean_over_rows("sacrebleu", rows_with_gold),  # type: ignore[misc]
                "rougeL_f_mean": gm._mean_over_rows("rougeL_f", rows_with_gold),  # type: ignore[misc]
                "word_precision_mean": (
                    gm._mean_over_rows("word_precision", rows_with_gold) if rows_with_gold else 0.0
                ),
                "word_recall_mean": (
                    gm._mean_over_rows("word_recall", rows_with_gold) if rows_with_gold else 0.0
                ),
                "word_f1_mean": (
                    gm._mean_over_rows("word_f1", rows_with_gold) if rows_with_gold else 0.0
                ),
                "ner_entity_precision_mean": (
                    gm._mean_over_rows("ner_entity_precision", rows_with_gold) if rows_with_gold else 0.0
                ),
                "ner_entity_recall_mean": (
                    gm._mean_over_rows("ner_entity_recall", rows_with_gold) if rows_with_gold else 0.0
                ),
                "ner_entity_f1_mean": (
                    gm._mean_over_rows("ner_entity_f1", rows_with_gold) if rows_with_gold else 0.0
                ),
            }
        )
        all_avg_rows.append(avg_row)

        for r in rows:
            if enrich_with_method_meta:
                all_per_ex.append(
                    {
                        "method": report_key,
                        "base_method": base_method,
                        **{k: r.get(k, "") for k in gm.HEADERS_SCORES if k != "method"},
                    }
                )
            else:
                all_per_ex.append(
                    {
                        "method": safe_key,
                        **{k: r.get(k, "") for k in gm.HEADERS_SCORES if k != "method"},
                    }
                )

        by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            topic_name = str(r.get("topic", "")).strip() or "unknown"
            by_topic[topic_name].append(r)
        for topic_name, topic_rows in sorted(by_topic.items()):
            tw_gold = [r for r in topic_rows if (r.get("gold_answer") or "").strip()]
            topic_common: Dict[str, Any] = {
                "topic": topic_name,
                "n_examples": len(topic_rows),
                "n_with_gold": len(tw_gold),
                "answer_word_len_mean": gm._mean_answer_word_length(topic_rows),  # type: ignore
                "sacrebleu_mean": gm._mean_over_rows("sacrebleu", tw_gold),  # type: ignore
                "rougeL_f_mean": gm._mean_over_rows("rougeL_f", tw_gold),  # type: ignore
                "word_precision_mean": (
                    gm._mean_over_rows("word_precision", tw_gold) if tw_gold else 0.0
                ),
                "word_recall_mean": (
                    gm._mean_over_rows("word_recall", tw_gold) if tw_gold else 0.0
                ),
                "word_f1_mean": (
                    gm._mean_over_rows("word_f1", tw_gold) if tw_gold else 0.0
                ),
                "ner_entity_precision_mean": (
                    gm._mean_over_rows("ner_entity_precision", tw_gold) if tw_gold else 0.0
                ),
                "ner_entity_recall_mean": (
                    gm._mean_over_rows("ner_entity_recall", tw_gold) if tw_gold else 0.0
                ),
                "ner_entity_f1_mean": (
                    gm._mean_over_rows("ner_entity_f1", tw_gold) if tw_gold else 0.0
                ),
            }
            if enrich_with_method_meta:
                all_topic_rows.append(
                    {
                        "method": report_key,
                        "base_method": base_method,
                        "main_model": file_main,
                        **topic_common,
                    }
                )
            else:
                all_topic_rows.append({"method": safe_key, **topic_common})

    if not all_avg_rows:
        return

    def _w(path: Path, headers: List[str], rows2: List[Dict[str, Any]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=headers)
            w.writeheader()
            for row in rows2:
                w.writerow({h: row.get(h, "") for h in headers})

    d = out_dir.resolve()
    _w(d / METRICS_AVERAGED, list(all_avg_rows[0].keys()), all_avg_rows)
    _w(d / METRICS_PER_EX, per_ex_headers, all_per_ex)
    _w(d / METRICS_TOPIC, topic_avg_headers, all_topic_rows)
    if not quiet:
        print(
            f"  rebuilt {METRICS_AVERAGED} ({len(all_avg_rows)} methods), "
            f"{METRICS_PER_EX} ({len(all_per_ex)} rows), {METRICS_TOPIC} ({len(all_topic_rows)} rows)"
        )


def _collect_qa_files(paths: List[Path]) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        p = p.resolve()
        if p.is_file():
            if p.name.endswith("_qa.csv"):
                out.append(p)
            else:
                print(f"Skip (not *_qa.csv): {p}", file=sys.stderr)
        elif p.is_dir():
            out.extend(sorted(p.glob("*_qa.csv")))
        else:
            print(f"Skip (not found): {p}", file=sys.stderr)
    return sorted(set(out), key=lambda x: str(x))


def process_one_qa(
    qa_path: Path,
    nlp: Any,
    *,
    dry_run: bool,
    batch_size: int,
    only_if_missing: bool = False,
) -> int:
    """Return number of rows written (full recompute) or NER-affected row count (only_if_missing)."""
    rows, fieldnames = _read_csv_rows(qa_path)
    if not rows:
        print(f"  skip empty: {qa_path.name}")
        return 0
    for r in rows:
        for k in NER_KEYS:
            r.setdefault(k, "")

    if not only_if_missing:
        gm._apply_ner_metrics_to_rows(
            rows,  # type: ignore[arg-type]
            nlp,
            max_chars=gm.NER_TEXT_MAX_CHARS,
            batch_size=batch_size,
        )
        _format_ner_float_columns(rows)
        fieldnames = _ensure_ner_fieldnames(fieldnames)

        stem = qa_path.name[: -len("_qa.csv")]
        scores_path = qa_path.with_name(f"{stem}_scores.csv")

        if dry_run:
            if scores_path.is_file():
                print(
                    f"  [dry-run] would write {qa_path.name} + {scores_path.name} "
                    f"({len(rows)} rows)"
                )
            else:
                print(f"  [dry-run] would write {qa_path.name} only ({len(rows)} rows)")
            return len(rows)
        _write_csv(qa_path, rows, fieldnames)
        print(f"  updated {qa_path.name} ({len(rows)} rows)")
        if scores_path.is_file():
            _sync_scores_from_qa(rows, scores_path, dry_run=False)
        return len(rows)

    need_zero: List[int] = []
    need_ner: List[int] = []
    for i, r in enumerate(rows):
        if not _row_ner_incomplete(r):
            continue
        g = (r.get("gold_answer") or "").strip()
        if g:
            need_ner.append(i)
        else:
            need_zero.append(i)

    if not need_zero and not need_ner:
        print(f"  skip (NER already present): {qa_path.name} ({len(rows)} rows)")
        return 0

    n_affected = len(need_zero) + len(need_ner)
    stem = qa_path.name[: -len("_qa.csv")]
    scores_path = qa_path.with_name(f"{stem}_scores.csv")
    if dry_run:
        extra = f"{len(need_ner)} with spaCy, {len(need_zero)} no-gold zero-fill"
        if scores_path.is_file():
            print(
                f"  [dry-run] would update {n_affected} rows ({extra}): {qa_path.name} + {scores_path.name}"
            )
        else:
            print(
                f"  [dry-run] would update {n_affected} rows ({extra}): {qa_path.name} only"
            )
        return n_affected

    for i in need_zero:
        rows[i]["ner_entity_precision"] = 0.0
        rows[i]["ner_entity_recall"] = 0.0
        rows[i]["ner_entity_f1"] = 0.0
    if need_ner:
        sub = [rows[i] for i in need_ner]
        gm._apply_ner_metrics_to_rows(
            sub,  # type: ignore[arg-type]
            nlp,
            max_chars=gm.NER_TEXT_MAX_CHARS,
            batch_size=batch_size,
        )
    _format_ner_float_columns(rows)
    fieldnames = _ensure_ner_fieldnames(fieldnames)
    _write_csv(qa_path, rows, fieldnames)
    print(
        f"  updated {qa_path.name} ({n_affected} NER rows: {len(need_ner)} gold, {len(need_zero)} no-gold)"
    )
    if scores_path.is_file():
        _sync_scores_from_qa(rows, scores_path, dry_run=False)
    return n_affected


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Recompute NER entity P/R/F1 in *_qa.csv (and *_scores.csv) under result folders."
    )
    ap.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="qna_results directory(ies) and/or path(s) to specific *_qa.csv files",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write files; show what would be processed",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("NER_BATCH", "32") or "32"),
        metavar="N",
        help="spaCy pipe batch size (default: 32 or env NER_BATCH)",
    )
    ap.add_argument(
        "--only-if-missing",
        action="store_true",
        help="Only fill rows with missing/invalid NER cells; skip files where all rows already have NER",
    )
    args = ap.parse_args()

    qa_files = _collect_qa_files(args.paths)
    if not qa_files:
        raise SystemExit("No *_qa.csv files found.")

    nlp = gm._load_biomed_ner_nlp()
    if nlp is None:
        print(
            f"ERROR: no NER backend available. "
            f"NER_BACKEND={gm.NER_BACKEND!r}, MEDCAT_MODEL_PATH={gm.MEDCAT_MODEL_PATH!r}, "
            f"BIOMED_NER_SPACY_MODEL={gm.BIOMED_NER_SPACY_MODEL!r}. "
            "Set MEDCAT_MODEL_PATH or install spacy + scispaCy model.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    print(
        f"NER backend={nlp.backend!r}  NER_TEXT_MAX_CHARS={gm.NER_TEXT_MAX_CHARS}  "
        f"batch_size={args.batch_size}"
    )
    total_rows = 0
    touched_dirs: Dict[str, Path] = {}
    for qa in qa_files:
        print(f"{qa}")
        n = process_one_qa(
            qa,
            nlp,
            dry_run=args.dry_run,
            batch_size=max(1, args.batch_size),
            only_if_missing=args.only_if_missing,
        )
        total_rows += n
        if n > 0:
            touched_dirs[str(qa.parent.resolve())] = qa.parent.resolve()
    for d in sorted(touched_dirs.values(), key=str):
        print(f"summary CSVs: {d}")
        _rebuild_metrics_csvs_in_dir(d, dry_run=args.dry_run)
    if args.only_if_missing:
        print(f"Done. Files={len(qa_files)}  ner_rows_updated={total_rows}")
    else:
        print(f"Done. Files={len(qa_files)}  total_rows={total_rows}")


if __name__ == "__main__":
    main()
