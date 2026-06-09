#!/usr/bin/env python3
"""
Rebuild QNA metrics from ``*_qa.csv`` under one or more result directories.

Default behavior derives ``answer`` from raw columns using **only** the fields indicated:

  - **line_numbers**: ``answer`` becomes ``""`` only when **both** ``line_raw`` is empty and the
    ``pred_line_numbers`` list is empty (e.g. JSON ``[]`` or missing). If either has content,
    use the existing ``answer`` column.
  - **copy_and_filter**: JSON parsed from ``agent2_raw``, **only** the ``copied`` field.
  - **multiagent** (Agent 3 off, ``multiagent_agent3__alse`` / inactive ``|m3a3=``): JSON from
    ``agent2_raw``, **only** ``subset`` — join list elements as strings with newlines. If
    ``agent2_raw`` is empty/whitespace or ``subset`` yields no text, use full ``agent1``.
  - **multiagent** (Agent 3 on: ``|m3a3=1|``, ``true``, or ``yes``): JSON from ``agent3_raw``,
    **only** ``items[].subset`` (join each ``subset`` list with newlines, then join groups with
    newlines); if empty, JSON from ``agent2_raw`` **only** ``subset``; if still empty, full ``agent1``.
  - **structured_minimal**: JSON from ``structured_raw``; concatenate only values of keys
    named exactly ``text`` at any depth (no ``reason``, ``subset``, etc.).

After new ``answer`` text is set, **all** answer-dependent metrics are cleared and recomputed from
scratch: ``answer_word_len``, ROUGE-L, word P/R/F1, and NER entity P/R/F1 (same utilities as
``guideline_methods``). SacreBLEU is not computed. Stale values from the previous CSV cannot carry over.
Writes updated ``*_qa.csv`` and ``*_scores.csv`` (both **without** a ``sacrebleu`` / BLEU column) and
rebuilds the three aggregate ``metrics*.csv`` summaries. **Does not** write
``metrics_bootstrap_after_rebuild.csv``; any such file left from older runs is removed when the
directory is processed. If an input ``*_qa.csv`` omits overlap columns (e.g. ``word_precision`` /
``word_recall`` / ``word_f1``), those headers are inserted so recomputed values are not dropped by
the CSV writer.

For each ``*_qa.csv``, optionally writes ``<stem>_rebuild_sample_report.json`` (see
``--rebuild-samples``): a JSON document with a ``samples`` array of evenly spaced rows, each
with the CSV ``answer`` cell before rebuild,
the strict-derived ``answer`` after rebuild, ``gold_answer`` (reference), truncated raw source
columns (``agent*``, ``structured_raw``, ``line_raw``), sorted NER entity strings extracted
from reference and from the derived answer (same spaCy model as metrics), and the same
numeric score columns as ``*_scores.csv``.

With ``--keep-original-answer-if-empty``, when **strict** extraction (JSON ``subset`` /
``items``, ``copied``, etc.) yields only whitespace—**not** counting the multiagent terminal
fallback to ``agent1``—the original CSV ``answer`` cell is restored. The final stored answer is
still the usual strict pipeline (including ``agent1``) when that extraction is non-empty.

Usage:
  python3 analysis/rebuild_metrics_from_qa_dir.py /path/to/qna_results
  python3 analysis/rebuild_metrics_from_qa_dir.py /path/to/qna_results -o ./rebuild_out
  python3 analysis/rebuild_metrics_from_qa_dir.py /path --aggregate-only
  python3 analysis/rebuild_metrics_from_qa_dir.py /path --dry-run
  python3 analysis/rebuild_metrics_from_qa_dir.py /path --rebuild-samples 30
  python3 analysis/rebuild_metrics_from_qa_dir.py /path --keep-original-answer-if-empty

With ``--output-dir`` / ``-o``, all generated files go under
``OUTPUT/<folder_name>__origin_<8hex>/`` (hash of the absolute source path keeps names unique).
A ``REBUILD_SOURCE.txt`` file in each output folder records the original directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import numbers
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rouge_score import rouge_scorer

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import guideline_methods as gm  # noqa: E402
from analysis.recompute_ner_metrics import (  # noqa: E402
    NER_KEYS,
    _as_float_str,
    _ensure_ner_fieldnames,
    _format_ner_float_columns,
    _read_csv_rows,
    _rebuild_metrics_csvs_in_dir,
    _write_csv,
)

REBUILD_SOURCE_FILE = "REBUILD_SOURCE.txt"
REBUILD_SAMPLE_REPORT_SUFFIX = "_rebuild_sample_report.json"
LEGACY_BOOTSTRAP_OUT = "metrics_bootstrap_after_rebuild.csv"
REBUILD_SAMPLE_RAW_MAX_CHARS = 12000

# Raw columns included in sample reports (truncated); extras ignored if absent from row.
_REBUILD_SAMPLE_RAW_KEYS = (
    "agent1",
    "agent2_raw",
    "agent3_raw",
    "structured_raw",
    "line_raw",
)


def _output_leaf_name(original: Path) -> str:
    """Unique folder name: basename + short hash of resolved path."""
    resolved = str(original.resolve())
    h = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:8]
    base = original.name or "results"
    safe = re.sub(r"[^\w.-]+", "_", base).strip("_") or "results"
    return f"{safe}__origin_{h}"


def _remove_legacy_bootstrap_csv(results_dir: Path) -> None:
    """Older versions wrote this file; delete if present so it is not left alongside new outputs."""
    p = results_dir / LEGACY_BOOTSTRAP_OUT
    try:
        if p.is_file():
            p.unlink()
            print(f"  removed legacy {LEGACY_BOOTSTRAP_OUT}")
    except OSError as e:
        print(f"  WARN: could not remove {p}: {e}", file=sys.stderr)


def _write_source_marker(dest_dir: Path, source_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    p = dest_dir / REBUILD_SOURCE_FILE
    lines = [
        "# Written by analysis/rebuild_metrics_from_qa_dir.py",
        f"original_results_directory={source_dir.resolve()}",
        "",
    ]
    p.write_text("\n".join(lines), encoding="utf-8")


def _first_method_token(method_cell: str) -> str:
    return (method_cell or "").split("|", 1)[0].strip().lower()


def _pred_line_numbers_nonempty(row: Dict[str, Any]) -> bool:
    """True if ``pred_line_numbers`` parses to a non-empty list of line indices."""
    v = row.get("pred_line_numbers")
    if isinstance(v, list):
        return bool(v)
    s = str(v or "").strip()
    if not s:
        return False
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return len(parsed) > 0
    except json.JSONDecodeError:
        pass
    nums = gm.parse_int_list(s)
    return len(nums) > 0


def _multiagent_agent3_on(method_cell: str) -> bool:
    lc = (method_cell or "").lower()
    return "|m3a3=1" in lc or "|m3a3=true" in lc or "|m3a3=yes" in lc


def _only_copied_from_obj(obj: Dict[str, Any]) -> str:
    if "copied" not in obj:
        return ""
    v = obj.get("copied")
    if isinstance(v, list):
        return "\n".join(str(x).strip() for x in v if str(x).strip()).strip()
    return str(v).strip()


def _only_subset_joined(obj: Dict[str, Any]) -> str:
    """Join ``subset`` list entries; only the ``subset`` key (Agent 2 JSON)."""
    if "subset" not in obj:
        return ""
    v = obj.get("subset")
    if isinstance(v, list):
        return "\n".join(str(x).strip() for x in v if str(x).strip()).strip()
    if v is None:
        return ""
    return str(v).strip()


def _agent3_items_subsets_joined(raw: str) -> str:
    """Agent 3 JSON: only ``items[].subset`` (each ``subset`` joined like Agent 2); ignore other keys."""
    obj = gm.first_json_block(raw or "") or {}
    if not isinstance(obj, dict):
        return ""
    items = obj.get("items")
    if not isinstance(items, list):
        return ""
    blocks: List[str] = []
    for it in items:
        if isinstance(it, dict):
            j = _only_subset_joined(it)
            if j:
                blocks.append(j)
    return "\n".join(blocks).strip()


def _structured_only_text_values(obj: Any) -> str:
    chunks: List[str] = []

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "text" and v is not None:
                    s = str(v).strip()
                    if s:
                        chunks.append(s)
                elif k != "text":
                    walk(v)
        elif isinstance(o, list):
            for it in o:
                walk(it)

    walk(obj)
    return "\n".join(chunks).strip()


def derive_answer_strict(
    row: Dict[str, Any],
    *,
    method_cell: str,
    suppress_terminal_agent1: bool = False,
) -> str:
    """
    ``suppress_terminal_agent1`` (for multiagent only): if True, return ``""`` when JSON paths
    yield nothing instead of falling back to ``agent1``. Used with ``--keep-original-answer-if-empty``
    to detect “no extracted content” without treating ``agent1`` as filling that gap.
    """
    tok = _first_method_token(method_cell)

    if tok == "line_numbers":
        lr = (row.get("line_raw") or "").strip()
        has_lines = _pred_line_numbers_nonempty(row)
        if not lr and not has_lines:
            return ""
        return str(row.get("answer") or "")

    if tok == "copy_and_filter":
        obj = gm.first_json_block(row.get("agent2_raw") or "") or {}
        if isinstance(obj, dict):
            return _only_copied_from_obj(obj)
        return ""

    if tok == "multiagent":
        if _multiagent_agent3_on(method_cell):
            raw3 = (row.get("agent3_raw") or "").strip()
            if raw3:
                t = _agent3_items_subsets_joined(raw3)
                if t:
                    return t
            raw2 = (row.get("agent2_raw") or "").strip()
            if raw2:
                obj2 = gm.first_json_block(raw2) or {}
                if isinstance(obj2, dict):
                    j2 = _only_subset_joined(obj2)
                    if j2:
                        return j2
            if suppress_terminal_agent1:
                return ""
            return str(row.get("agent1") or "").strip()
        raw2 = (row.get("agent2_raw") or "").strip()
        if not raw2:
            if suppress_terminal_agent1:
                return ""
            return str(row.get("agent1") or "").strip()
        obj2 = gm.first_json_block(raw2) or {}
        if isinstance(obj2, dict):
            joined = _only_subset_joined(obj2)
            if joined:
                return joined
        if suppress_terminal_agent1:
            return ""
        return str(row.get("agent1") or "").strip()

    if tok == "structured_minimal":
        raw_parsed = gm.first_json_block(row.get("structured_raw") or "") or {}
        return _structured_only_text_values(raw_parsed)

    return str(row.get("answer") or "")


_score_keys_numeric: Tuple[str, ...] = (
    "rougeL_f",
    "word_precision",
    "word_recall",
    "word_f1",
    "ner_entity_precision",
    "ner_entity_recall",
    "ner_entity_f1",
)

_METRICS_IN_SAMPLE_REPORT: Tuple[str, ...] = _score_keys_numeric + ("answer_word_len",)

# QA CSVs from some exports omit overlap columns; DictWriter would drop recomputed cells without these headers.
_OVERLAP_METRIC_KEYS: Tuple[str, ...] = (
    "rougeL_f",
    "word_precision",
    "word_recall",
    "word_f1",
    "answer_word_len",
)

# Popped from each row after ``answer`` is updated so old CSV strings never persist.
_REBUILD_RECOMPUTED_KEYS: Tuple[str, ...] = _OVERLAP_METRIC_KEYS + tuple(NER_KEYS)
# No longer computed; remove from in-memory row so it never appears in exports.
_STRIP_BLEU_KEY: Tuple[str, ...] = ("sacrebleu",)

_REBUILD_QA_FIELDNAMES_EXCLUDE: frozenset[str] = frozenset({"sacrebleu"})

# ``*_scores.csv`` written by rebuild: same as guideline HEADERS_SCORES but no BLEU column.
_SCORES_CSV_FIELDNAMES: Tuple[str, ...] = tuple(
    k for k in gm.HEADERS_SCORES if k != "sacrebleu"
)


def _fieldnames_for_qa_csv_out(fieldnames: Sequence[str]) -> List[str]:
    """Drop ``sacrebleu`` from the written ``*_qa.csv`` header (column excluded from output)."""
    return [f for f in fieldnames if f not in _REBUILD_QA_FIELDNAMES_EXCLUDE]


def _clear_stale_answer_metrics(rows: List[Dict[str, Any]]) -> None:
    """Remove overlap + NER metric keys before recomputation (fresh values only for new answers)."""
    for r in rows:
        for k in _REBUILD_RECOMPUTED_KEYS:
            r.pop(k, None)
        for k in _STRIP_BLEU_KEY:
            r.pop(k, None)


def _ensure_overlap_metric_fieldnames(fieldnames: List[str]) -> List[str]:
    """Ensure headers include ROUGE-L/word-bag/answer_word_len so recomputed values are written."""
    fn = list(fieldnames)
    present = set(fn)
    for i, k in enumerate(_OVERLAP_METRIC_KEYS):
        if k in present:
            continue
        prev = _OVERLAP_METRIC_KEYS[i - 1] if i > 0 else None
        if prev is not None and prev in fn:
            idx = fn.index(prev) + 1
        elif "gold_answer" in fn:
            idx = fn.index("gold_answer") + 1
        elif "answer" in fn:
            idx = fn.index("answer") + 1
        else:
            idx = len(fn)
        fn.insert(idx, k)
        present.add(k)
    return fn


class _RougeLScorer:
    def __init__(self) -> None:
        self._rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def rouge_l_f(self, ref: str, hyp: str) -> float:
        if not (ref or "").strip() or not (hyp or "").strip():
            return 0.0
        s = self._rouge.score(ref, hyp)
        return float(s["rougeL"].fmeasure)


def recompute_overlap_scores(r: Dict[str, Any], br: _RougeLScorer) -> None:
    gold = str(r.get("gold_answer") or "")
    ans = str(r.get("answer") or "")
    r["answer_word_len"] = len(ans.split())
    if not gold.strip():
        r["rougeL_f"] = 0.0
        r["word_precision"] = 0.0
        r["word_recall"] = 0.0
        r["word_f1"] = 0.0
        return
    r["rougeL_f"] = br.rouge_l_f(gold, ans)
    gw = gm._eval_normalize_words(gold)
    aw = gm._eval_normalize_words(ans)
    wp, wr, wf = gm._word_bag_prf(gw, aw)
    r["word_precision"] = wp
    r["word_recall"] = wr
    r["word_f1"] = wf


def format_numeric_scores_for_csv(r: Dict[str, Any]) -> None:
    """Format score cells for CSV; accepts Python floats and other ``numbers.Real`` (e.g. numpy scalars)."""
    for k in _score_keys_numeric:
        v = r.get(k)
        if isinstance(v, numbers.Real) and not isinstance(v, bool):
            r[k] = _as_float_str(float(v))
        elif isinstance(v, str) and v.strip():
            try:
                r[k] = _as_float_str(float(v.replace(",", "")))
            except ValueError:
                pass
    awl = r.get("answer_word_len")
    try:
        r["answer_word_len"] = int(float(awl)) if awl not in ("", None) else 0
    except (TypeError, ValueError):
        r["answer_word_len"] = 0


def _sample_row_indices(n_rows: int, n_samples: int) -> List[int]:
    """Evenly spaced indices in ``[0, n_rows)``, deduplicated, ordered (deterministic)."""
    if n_rows <= 0 or n_samples <= 0:
        return []
    k = min(n_samples, n_rows)
    if k == n_rows:
        return list(range(n_rows))
    denom = max(k - 1, 1)
    idxs = [int(round(i * (n_rows - 1) / denom)) for i in range(k)]
    out: List[int] = []
    seen = set()
    for i in idxs:
        i = max(0, min(n_rows - 1, i))
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _env_truthy(name: str) -> bool:
    v = (os.getenv(name) or "").strip().lower()
    return v in ("1", "true", "yes", "y", "on")


def _truncate_long_field(val: Any, limit: int) -> str:
    t = str(val or "")
    if len(t) <= limit:
        return t
    return t[:limit] + f"\n... [truncated, original_char_len={len(t)}]"


def _sorted_entity_strings_from_text(nlp: Any, text: str, *, max_chars: int) -> str:
    """Same normalized entity strings as ``guideline_methods`` NER metrics (sorted for display)."""
    if nlp is None or not (text or "").strip():
        return ""
    doc = nlp((text or "")[:max_chars])
    ents = sorted(gm._entity_set_from_doc(doc))
    return "; ".join(ents)


def _write_rebuild_sample_report(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    indices: Sequence[int],
    *,
    nlp: Any,
    qa_filename: str,
    source_results_dir: str,
) -> None:
    """Write one UTF-8 JSON file: root object with ``samples`` array (indented, pretty-printed)."""
    meta_keys = ("method", "main_model", "auxiliary_model", "embed_model", "answer_source_model")
    ctx_keys = ("topic", "question_new", "guideline_id", "pred_line_numbers", "gold_line_numbers")

    sample_list: List[Dict[str, Any]] = []
    for pos, i in enumerate(indices):
        r = rows[i]
        gold = str(r.get("gold_answer") or "")
        ans = str(r.get("answer") or "")
        strict_only = str(r.get("_strict_derived_answer") or "")
        rec: Dict[str, Any] = {
            "sample_pos": pos + 1,
            "row_index": i + 1,
            "answer_cell_before_rebuild": str(r.get("_csv_answer_before_derive") or ""),
            "answer_strict_derived": strict_only,
            "answer_final_after_rebuild": ans,
            "gold_answer_reference": gold,
            "ner_entities_reference_gold": _sorted_entity_strings_from_text(
                nlp, gold, max_chars=gm.NER_TEXT_MAX_CHARS
            ),
            "ner_entities_answer_derived": _sorted_entity_strings_from_text(
                nlp, ans, max_chars=gm.NER_TEXT_MAX_CHARS
            ),
        }
        for k in meta_keys:
            rec[k] = str(r.get(k) or "").strip()
        for k in ctx_keys:
            rec[k] = r.get(k, "")
        raw_trunc: Dict[str, str] = {}
        for rk in _REBUILD_SAMPLE_RAW_KEYS:
            raw_trunc[rk] = _truncate_long_field(r.get(rk), REBUILD_SAMPLE_RAW_MAX_CHARS)
        rec["raw_columns_truncated"] = raw_trunc
        rec["metrics"] = {k: r.get(k, "") for k in _METRICS_IN_SAMPLE_REPORT}
        sample_list.append(rec)

    doc: Dict[str, Any] = {
        "qa_file": qa_filename,
        "source_results_dir": source_results_dir or "",
        "n_rows_scanned": len(rows),
        "n_samples": len(sample_list),
        "samples": sample_list,
    }
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def process_one_qa_file(
    qa_read_path: Path,
    *,
    qa_write_path: Optional[Path] = None,
    nlp: Any,
    ner_batch_size: int,
    br: _RougeLScorer,
    dry_run: bool,
    source_results_dir: str = "",
    rebuild_samples: int = 0,
    keep_original_if_derived_empty: bool = False,
) -> None:
    out_qa = qa_write_path if qa_write_path is not None else qa_read_path
    rows, fieldnames = _read_csv_rows(qa_read_path)
    if not rows:
        return
    stem = qa_read_path.name[: -len("_qa.csv")]

    for r in rows:
        r.setdefault("gold_line_numbers", "")
        for k in NER_KEYS:
            r.setdefault(k, "")

    for r in rows:
        r["_csv_answer_before_derive"] = str(r.get("answer") or "")
    for r in rows:
        mc = str(r.get("method") or "")
        if keep_original_if_derived_empty:
            d_gap = derive_answer_strict(
                r, method_cell=mc, suppress_terminal_agent1=True
            )
            d_full = derive_answer_strict(
                r, method_cell=mc, suppress_terminal_agent1=False
            )
            r["_strict_derived_answer"] = d_full
            if not (d_gap or "").strip():
                r["answer"] = str(r.get("_csv_answer_before_derive") or "")
            else:
                r["answer"] = d_full
        else:
            d_full = derive_answer_strict(r, method_cell=mc)
            r["_strict_derived_answer"] = d_full
            r["answer"] = d_full

    _clear_stale_answer_metrics(rows)

    for r in rows:
        recompute_overlap_scores(r, br)

    gm._apply_ner_metrics_to_rows(
        rows, nlp, max_chars=gm.NER_TEXT_MAX_CHARS, batch_size=max(1, ner_batch_size)
    )
    _format_ner_float_columns(rows)

    fieldnames = _ensure_overlap_metric_fieldnames(fieldnames)
    fieldnames = _ensure_ner_fieldnames(fieldnames)
    for r in rows:
        format_numeric_scores_for_csv(r)

    scores_path = out_qa.with_name(f"{stem}_scores.csv")

    if dry_run:
        note = f" -> {out_qa}" if qa_write_path is not None else ""
        extra = (
            f", + {stem}{REBUILD_SAMPLE_REPORT_SUFFIX} ({rebuild_samples} rows)"
            if rebuild_samples > 0
            else ""
        )
        print(
            f"  [dry-run] would update {qa_read_path.name}{note} (+ scores{extra}) ({len(rows)} rows)"
        )
        return

    _write_csv(out_qa, rows, _fieldnames_for_qa_csv_out(fieldnames))
    print(f"  updated {out_qa.name}")

    _write_scores_full(scores_path, rows)
    print(f"  wrote {scores_path.name}")

    if rebuild_samples > 0:
        idxs = _sample_row_indices(len(rows), rebuild_samples)
        sample_path = out_qa.with_name(f"{stem}{REBUILD_SAMPLE_REPORT_SUFFIX}")
        _write_rebuild_sample_report(
            sample_path,
            rows,
            idxs,
            nlp=nlp,
            qa_filename=out_qa.name,
            source_results_dir=source_results_dir,
        )
        print(f"  wrote {sample_path.name} ({len(idxs)} sample rows)")


def _write_scores_full(scores_path: Path, qa_rows: List[Dict[str, Any]]) -> None:
    with open(scores_path, "w", newline="", encoding="utf-8") as f:
        cols = list(_SCORES_CSV_FIELDNAMES)
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in qa_rows:
            w.writerow({k: r.get(k, "") for k in cols})


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Derive answers from strict raw columns, recompute metrics, rebuild summaries."
    )
    ap.add_argument(
        "results_dirs",
        nargs="+",
        type=Path,
        help="qna_results directories containing *_qa.csv",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Legacy: only rewrite metrics*.csv; do not alter *_qa.csv.",
    )
    ap.add_argument(
        "--no-enrich",
        action="store_true",
        help="Omit base_method/main_model enrichment on aggregate CSVs.",
    )
    ap.add_argument(
        "--ner-batch-size",
        type=int,
        default=int(os.getenv("NER_BATCH", "32") or "32"),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
    )
    ap.add_argument(
        "--rebuild-samples",
        type=int,
        default=int(os.getenv("REBUILD_SAMPLES", "20") or "20"),
        metavar="N",
        help=(
            "Per *_qa.csv, write <stem>_rebuild_sample_report.json with N evenly spaced rows in a "
            "JSON ``samples`` array (answers, gold, NER strings, raw columns, metrics). 0 disables."
        ),
    )
    ap.add_argument(
        "--keep-original-answer-if-empty",
        action="store_true",
        help=(
            "If strict extraction (subset/items/copied; for multiagent not counting terminal "
            "agent1 fallback) is empty, restore the original CSV answer cell. "
            "Env REBUILD_KEEP_ORIGINAL_IF_EMPTY=1/true/yes also enables."
        ),
    )
    ap.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Write all outputs under DIR/<source_basename>__origin_<hash>/ instead of "
            "overwriting the source directory. Adds REBUILD_SOURCE.txt with the original path."
        ),
    )
    args = ap.parse_args()
    enrich = not args.no_enrich
    rebuild_samples = max(0, int(args.rebuild_samples))
    keep_original_if_derived_empty = bool(
        getattr(args, "keep_original_answer_if_empty", False)
    ) or _env_truthy("REBUILD_KEEP_ORIGINAL_IF_EMPTY")

    out_root: Optional[Path] = Path(args.output_dir).resolve() if args.output_dir else None

    if args.aggregate_only:
        for d in args.results_dirs:
            source_dir = d.resolve()
            if not source_dir.is_dir():
                print(f"Skip (not a directory): {source_dir}", file=sys.stderr)
                continue
            qa = list(source_dir.glob("*_qa.csv"))
            if not qa:
                print(f"Skip (no *_qa.csv): {source_dir}", file=sys.stderr)
                continue
            if out_root is not None:
                dest_dir = out_root / _output_leaf_name(source_dir)
                if not args.dry_run:
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    _write_source_marker(dest_dir, source_dir)
                print(
                    f"Rebuilding aggregates -> {dest_dir}  (QA from {source_dir}, "
                    f"{len(qa)} files)  enrich={enrich}"
                )
                _rebuild_metrics_csvs_in_dir(
                    dest_dir,
                    dry_run=args.dry_run,
                    quiet=False,
                    enrich_with_method_meta=enrich,
                    qa_source_dir=source_dir,
                )
                if not args.dry_run:
                    _remove_legacy_bootstrap_csv(dest_dir)
            else:
                print(f"Rebuilding aggregates in {source_dir}  ({len(qa)} files)  enrich={enrich}")
                _rebuild_metrics_csvs_in_dir(
                    source_dir,
                    dry_run=args.dry_run,
                    quiet=False,
                    enrich_with_method_meta=enrich,
                )
                if not args.dry_run:
                    _remove_legacy_bootstrap_csv(source_dir)
        print("Done.")
        return

    nlp = gm._load_biomed_ner_nlp()
    if nlp is not None:
        print(f"  [NER] backend={nlp.backend!r}", file=sys.stderr)
    else:
        print(
            f"  [NER] disabled (NER_BACKEND={gm.NER_BACKEND!r}, "
            f"MEDCAT_MODEL_PATH={gm.MEDCAT_MODEL_PATH!r}); ner_entity_* will be 0.",
            file=sys.stderr,
        )
    br = _RougeLScorer()

    for d in args.results_dirs:
        source_dir = d.resolve()
        if not source_dir.is_dir():
            print(f"Skip (not a directory): {source_dir}", file=sys.stderr)
            continue
        qa_paths = sorted(source_dir.glob("*_qa.csv"))
        if not qa_paths:
            print(f"Skip (no *_qa.csv): {source_dir}", file=sys.stderr)
            continue

        if out_root is not None:
            dest_dir = out_root / _output_leaf_name(source_dir)
            if not args.dry_run:
                dest_dir.mkdir(parents=True, exist_ok=True)
                _write_source_marker(dest_dir, source_dir)
            print(f"{source_dir}  ({len(qa_paths)} *_qa.csv) -> {dest_dir}")
            write_dest = dest_dir
            src_label = str(source_dir)
        else:
            dest_dir = source_dir
            write_dest = source_dir
            print(f"{source_dir}  ({len(qa_paths)} *_qa.csv)")
            src_label = ""

        if not args.dry_run:
            for qa_path in qa_paths:
                out_q = (write_dest / qa_path.name) if out_root is not None else None
                process_one_qa_file(
                    qa_read_path=qa_path,
                    qa_write_path=out_q,
                    nlp=nlp,
                    ner_batch_size=args.ner_batch_size,
                    br=br,
                    dry_run=False,
                    source_results_dir=src_label,
                    rebuild_samples=rebuild_samples,
                    keep_original_if_derived_empty=keep_original_if_derived_empty,
                )

            _rebuild_metrics_csvs_in_dir(
                write_dest,
                dry_run=False,
                quiet=False,
                enrich_with_method_meta=enrich,
            )
            _remove_legacy_bootstrap_csv(write_dest)
        else:
            for qa_path in qa_paths:
                out_q = (write_dest / qa_path.name) if out_root is not None else None
                process_one_qa_file(
                    qa_read_path=qa_path,
                    qa_write_path=out_q,
                    nlp=nlp,
                    ner_batch_size=args.ner_batch_size,
                    br=br,
                    dry_run=True,
                    source_results_dir=src_label,
                    rebuild_samples=rebuild_samples,
                    keep_original_if_derived_empty=keep_original_if_derived_empty,
                )

    print("Done.")


if __name__ == "__main__":
    main()
