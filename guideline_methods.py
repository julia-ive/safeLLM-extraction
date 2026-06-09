# -*- coding: utf-8 -*-
"""
Guideline QNA methods: topic selection, line-numbers / copy-and-filter / multiagent
answer generation, section retrieval (sections_prob80), and evaluation.

Section embedding text uses CSV columns ``guideline_id``, ``section_title``, and ``section_text``
(see ``row_embedding_text``). Dense ``baseline_section`` also appends ``question_text``.
Retrieval queries are plain user text (no guideline_id prefix). Use RUN_BASELINES=1;
``--baselines-only`` exits after baselines. Set RUN_CONTINUE_AFTER_BASELINES=1 to run
LLM methods after baselines in the same process. RUN_BASELINE_TFIDF=0
or --skip-baseline-tfidf skips the TF–IDF run. Optional: TFIDF_MAX_FEATURES, TFIDF_NGRAM_MAX. Evaluation topic re-selection: TOPIC_SELECTION_EVERY_N
or ``--topic-selection-every N`` (every N rows, plus row 0; N<=0 means row 0 only).
``--first-per-topic`` or ``QA_FIRST_PER_TOPIC_ONLY=1`` keeps the first question per topic column only (sanity check).
Upfront topic check (no answering, before section load): TOPIC_PROBE_EVERY_N / ``--topic-probe-every N``
(rows 0, N, 2N, …); writes ``topic_probe.csv``. With RUN_TOPIC_DETECTION_ONLY=1, the same N subsamples
``topic_detection.csv`` instead of all rows. Topic detection/probe aborts on CSV vs detected mismatch
when REQUIRE_TOPIC_DETECTION_MATCH=1 (default), using the same normalization as evaluation (: vs \_, etc.).
Topic-selection LLM candidates: TOPIC_SELECTION_ID_SOURCE=guideline_folder (all index keys) or
sections_csv (guideline_id values present in SECTIONS_CSV, intersected with the index).
Code organised from guideline_methods_ollama notebook.

Per-example evaluation (``run_evaluation``) reports, vs gold: SacreBLEU, ROUGE-L, word-bag
precision/recall/F1, biomedical NER entity P/R/F1, and answer length (``answer_word_len``).
NER backend is selected by ``NER_BACKEND`` (default ``auto``):
  - ``auto``   try MedCAT (if ``MEDCAT_MODEL_PATH`` is set), else fall back to spaCy.
  - ``medcat`` MedCAT v2 (CUI-level matching; requires ``MEDCAT_MODEL_PATH`` + ``pip install medcat``).
  - ``spacy``  spaCy + scispaCy (surface-form matching; ``BIOMED_NER_SPACY_MODEL``, default ``en_core_sci_sm``).
MedCAT matches synonyms via SNOMED/UMLS CUIs ("MI" == "myocardial infarction"); spaCy uses raw text.

Dry run (first question only): ``--dry-run`` or ``PIPELINE_DRY_RUN=1`` logs every ``chat()`` system/user
prompt and raw response, prints extracted answers and metrics, and writes
``QNA_RESULTS_DIR/pipeline_dry_run/<method>_dry_run_transcript.txt``. Combine with ``METHODS=...`` and
``RUN_ALL_METHODS=1`` to inspect each method without a full-sheet run.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import glob
import io
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from project_paths import env_or_subpath

# ---------------------------------------------------------------------------
# Config: paths and model selection
# ---------------------------------------------------------------------------

GUIDELINE_FOLDER = env_or_subpath("GUIDELINE_FOLDER", "pdfs-new")
SECTIONS_CSV = env_or_subpath("SECTIONS_CSV", "sections_questions_final.csv")
SECTION_EMBED_CACHE_PATH = env_or_subpath("SECTION_EMBED_CACHE_PATH", "sections_embeddings.jsonl")
QUESTIONS_CSV = env_or_subpath("QUESTIONS_CSV", "in_guide/qa_with_line_answers_in.csv")
# Dedicated folder for the only two report types: full Q&A and scores (one CSV per method each)
QNA_RESULTS_DIR = env_or_subpath("QNA_RESULTS_DIR", "qna_results")

# LLM provider and models
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
assert LLM_PROVIDER in {"openai", "ollama", "replicate"}

OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-large")

OLLAMA_FAMILY = os.getenv("OLLAMA_FAMILY", "gpt-oss").strip().lower()
assert OLLAMA_FAMILY in {"gpt-oss", "qwen"}

OLLAMA_MODEL_GPT_OSS = os.getenv("OLLAMA_MODEL_GPT_OSS", "gpt-oss:120b")
OLLAMA_MODEL_QWEN = os.getenv("OLLAMA_MODEL_QWEN", "qwen2.5:32b-instruct")
TOPIC_MODEL = os.getenv("TOPIC_MODEL", "gpt-oss:20b")
OLLAMA_EMBED_MODEL_GPT_OSS = os.getenv("OLLAMA_EMBED_MODEL_GPT_OSS", "nomic-embed-text")
OLLAMA_EMBED_MODEL_QWEN = os.getenv("OLLAMA_EMBED_MODEL_QWEN", "nomic-embed-text")
# Override: use one Ollama embed model regardless of family. Also used when trying multiple embed models.
OLLAMA_EMBED_MODEL = (os.getenv("OLLAMA_EMBED_MODEL", "").strip() or None)
# Comma-separated list to run baseline (and methods) with each embedding model.
EMBED_MODELS = [m.strip() for m in os.getenv(
    "EMBED_MODELS", "nomic-embed-text,embeddinggemma,qwen3-embedding"
).strip().split(",") if m.strip()]

_main_models_env = os.getenv("MAIN_MODELS", "").strip()
if _main_models_env:
    MAIN_MODELS = [m.strip() for m in _main_models_env.split(",") if m.strip()]
else:
    MAIN_MODELS = [OLLAMA_MODEL_GPT_OSS, OLLAMA_MODEL_QWEN]
if LLM_PROVIDER == "openai":
    CHAT_MODEL = OPENAI_CHAT_MODEL
    AUXILIARY_MODEL = (
        OLLAMA_MODEL_QWEN if (CHAT_MODEL == OLLAMA_MODEL_GPT_OSS) else OLLAMA_MODEL_GPT_OSS
    )
elif LLM_PROVIDER == "replicate":
    _rep_def = os.getenv("REPLICATE_MODEL", "").strip()
    CHAT_MODEL = _rep_def or (MAIN_MODELS[0] if MAIN_MODELS else "google/gemini-2.5-flash")
    AUXILIARY_MODEL = os.getenv("REPLICATE_AUXILIARY_MODEL", "").strip() or CHAT_MODEL
else:
    CHAT_MODEL = OLLAMA_MODEL_GPT_OSS if OLLAMA_FAMILY == "gpt-oss" else OLLAMA_MODEL_QWEN
    AUXILIARY_MODEL = (
        OLLAMA_MODEL_QWEN if (CHAT_MODEL == OLLAMA_MODEL_GPT_OSS) else OLLAMA_MODEL_GPT_OSS
    )
# Sampling temperature for all chat completions — fixed at 0 (not configurable via env).
GPT_TEMPERATURE = 0.0
OLLAMA_TOP_K = int(os.getenv("OLLAMA_TOP_K", "64"))
EMBED_MODEL = (
    OPENAI_EMBED_MODEL
    if LLM_PROVIDER == "openai"
    else (
        OLLAMA_EMBED_MODEL
        if OLLAMA_EMBED_MODEL
        else (OLLAMA_EMBED_MODEL_QWEN if OLLAMA_FAMILY == "qwen" else OLLAMA_EMBED_MODEL_GPT_OSS)
    )
)

REPLICATE_MAX_TOKENS = int(os.getenv("REPLICATE_MAX_TOKENS", "8192").strip() or "8192")

# Client (Replicate uses the replicate SDK for chat; no HTTP client. Embeddings still need ollama/openai.)
if LLM_PROVIDER == "openai":
    client = None
elif LLM_PROVIDER == "replicate":
    client = None
else:
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    client = OpenAI(
        base_url=OLLAMA_BASE_URL, api_key=os.getenv("OLLAMA_API_KEY", "ollama")
    )

# When PIPELINE_DRY_RUN=1 or ``python guideline_methods.py --dry-run``, each :func:`chat` call
# appends full system/user prompts and the raw model response to ``DRY_RUN_CHAT_LOG``
# (reset at the start of each :func:`run_evaluation` dry run). Evaluation uses only the first
# N questions (default 1) and writes under ``QNA_RESULTS_DIR/pipeline_dry_run/``.
# Override N via PIPELINE_DRY_RUN_N env var, e.g. PIPELINE_DRY_RUN_N=3 --dry-run.
DRY_RUN_CHAT_LOG: List[Dict[str, Any]] = []

PIPELINE_DRY_RUN_N: int = max(1, int(os.getenv("PIPELINE_DRY_RUN_N", "1") or "1"))


def _pipeline_dry_run_active() -> bool:
    return os.getenv("PIPELINE_DRY_RUN", "").strip().lower() in ("1", "true", "yes", "y")


def _dry_run_chat_log_reset() -> None:
    global DRY_RUN_CHAT_LOG
    DRY_RUN_CHAT_LOG = []


def _replicate_chat_run(
    system: str,
    user: str,
    model: str,
    temperature: float,
    max_tokens: Optional[int] = None,
) -> str:
    """Run a chat completion on Replicate (same model id conventions as qing_batch_cloud)."""
    import time

    try:
        import replicate
        import replicate.exceptions as _replicate_exc
    except ImportError as e:
        raise RuntimeError("Install replicate: pip install replicate") from e
    token = os.environ.get("REPLICATE_API_TOKEN")
    if not token:
        raise RuntimeError("REPLICATE_API_TOKEN is not set")
    os.environ["REPLICATE_API_TOKEN"] = token
    mt = int(max_tokens) if max_tokens is not None else REPLICATE_MAX_TOKENS
    model_l = (model or "").strip().lower()
    temp = 0.0

    # Retry configuration for transient Replicate infrastructure errors (e.g. E8765).
    _REPLICATE_MAX_RETRIES = int(os.environ.get("REPLICATE_MAX_RETRIES", "4"))
    _REPLICATE_RETRY_BASE_DELAY = float(os.environ.get("REPLICATE_RETRY_BASE_DELAY", "5.0"))

    def _is_transient(exc: BaseException) -> bool:
        """True for Replicate server-side / infrastructure errors worth retrying."""
        try:
            if isinstance(exc, _replicate_exc.ReplicateError):
                return True
        except AttributeError:
            pass
        msg = str(exc).lower()
        return any(kw in msg for kw in ("unexpected error", "director:", "e8765", "503", "502", "500", "timeout"))

    def _run_with_retry(call):
        """Execute *call()* with exponential-backoff retries on transient errors."""
        for attempt in range(_REPLICATE_MAX_RETRIES + 1):
            try:
                return call()
            except Exception as exc:
                if attempt < _REPLICATE_MAX_RETRIES and _is_transient(exc):
                    delay = _REPLICATE_RETRY_BASE_DELAY * (2 ** attempt)
                    print(
                        f"[replicate] transient error (attempt {attempt + 1}/{_REPLICATE_MAX_RETRIES + 1}): "
                        f"{exc!r} — retrying in {delay:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                else:
                    raise

    if model_l.startswith("openai/"):
        sy = (system or "").strip()
        inp_openai: Dict[str, Any] = {
            "prompt": user,
            "max_completion_tokens": mt,
            "temperature": temp,
        }
        if sy:
            inp_openai["system_prompt"] = sy
        try:
            out = _run_with_retry(lambda: replicate.run(model, input=inp_openai))
        except Exception:
            prompt = f"{sy}\n\n---\n\n{user}" if sy else user
            out = _run_with_retry(
                lambda: replicate.run(
                    model,
                    input={"prompt": prompt, "max_completion_tokens": mt, "temperature": temp},
                )
            )
    elif model_l.startswith("google/"):
        sy = (system or "").strip()
        inp_g: Dict[str, Any] = {
            "prompt": user,
            "max_output_tokens": min(mt, 65535),
            "temperature": temp,
        }
        if sy:
            inp_g["system_instruction"] = sy
        try:
            out = _run_with_retry(lambda: replicate.run(model, input=inp_g))
        except Exception:
            prompt = f"{sy}\n\n---\n\n{user}" if sy else user
            out = _run_with_retry(
                lambda: replicate.run(
                    model,
                    input={
                        "prompt": prompt,
                        "max_output_tokens": min(mt, 65535),
                        "temperature": temp,
                    },
                )
            )
    else:
        prompt = f"{system.strip()}\n\n---\n\n{user}" if (system or "").strip() else user
        inp: Dict[str, Any] = {"prompt": prompt, "max_new_tokens": mt, "temperature": temp}
        try:
            out = _run_with_retry(lambda: replicate.run(model, input=inp))
        except Exception:
            try:
                out = _run_with_retry(
                    lambda: replicate.run(model, input={"prompt": prompt, "max_tokens": mt, "temperature": temp})
                )
            except Exception:
                out = _run_with_retry(lambda: replicate.run(model, input={"prompt": prompt}))
    if hasattr(out, "__iter__") and not isinstance(out, (str, bytes)):
        return "".join(str(x) for x in out)
    return str(out or "").strip()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def read_text_robust(
    path: str,
    encodings: Tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1"),
) -> str:
    with open(path, "rb") as fb:
        raw = fb.read()
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def first_json_block(text: str) -> Optional[Dict[str, Any]]:
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    blob = cleaned[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        blob2 = re.sub(r",\s*([}\]])", r"\1", blob)
        try:
            return json.loads(blob2)
        except json.JSONDecodeError:
            return None


def read_guideline_folder(
    folder: str,
    patterns: Tuple[str, ...] = ("*.txt", "*.md"),
) -> List[Dict[str, str]]:
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(folder, pat)))
    files = sorted(set(files))
    out: List[Dict[str, str]] = []
    for p in files:
        txt = read_text_robust(p)
        gid = os.path.splitext(os.path.basename(p))[0]
        out.append({"guideline_id": gid, "text": txt})
    return out


def _assistant_text_from_ollama_message(msg: Any) -> str:
    """Use the first non-empty field from the OpenAI-compat assistant message (Ollama).

    Reasoning models (e.g. ``gpt-oss:120b``) often return an empty ``content`` and put the
    user-visible reply in ``reasoning`` or ``thinking``. Using only ``content`` then yields
    empty line_numbers / multiagent / JSON answers.
    """
    c = (getattr(msg, "content", None) or "").strip()
    if c:
        return c
    for attr in ("reasoning", "thinking"):
        v = getattr(msg, attr, None)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def _chat_completions_create_response(
    system: str,
    user: str,
    model: str,
    temperature: float,
):
    if LLM_PROVIDER == "replicate":
        raise RuntimeError("_chat_completions_create_response: use chat() for LLM_PROVIDER=replicate")
    if client is None:
        raise RuntimeError("chat.completions requires client (set LLM_PROVIDER=ollama or wire openai client)")
    kwargs: Dict[str, Any] = dict(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    if LLM_PROVIDER == "ollama":
        kwargs["extra_body"] = {"options": {"top_k": OLLAMA_TOP_K}}
    resp = client.chat.completions.create(**kwargs)
    return resp


def chat(
    system: str,
    user: str,
    model: str = CHAT_MODEL,
    temperature: float = GPT_TEMPERATURE,
) -> str:
    temperature = 0.0
    if LLM_PROVIDER == "replicate":
        out = _replicate_chat_run(system, user, model, temperature)
        if _pipeline_dry_run_active():
            DRY_RUN_CHAT_LOG.append(
                {
                    "call_index": len(DRY_RUN_CHAT_LOG) + 1,
                    "model": model,
                    "system": system or "",
                    "user": user or "",
                    "response_raw": out,
                }
            )
        prev = out.replace("\n", " ")[:240]
        print(f"Chat response (replicate {model}): {prev}{'…' if len(out) > 240 else ''}")
        return out.strip()
    resp = _chat_completions_create_response(system, user, model, temperature)
    msg = resp.choices[0].message
    text = _assistant_text_from_ollama_message(msg)
    if _pipeline_dry_run_active():
        DRY_RUN_CHAT_LOG.append(
            {
                "call_index": len(DRY_RUN_CHAT_LOG) + 1,
                "model": model,
                "system": system or "",
                "user": user or "",
                "response_raw": text or "",
            }
        )
    prev = (text or "").replace("\n", " ")[:240]
    if not text and LLM_PROVIDER == "ollama":
        print(
            f"WARNING: Ollama returned empty assistant text for model {model!r} "
            "(no content, reasoning, or thinking in message). Check Ollama logs and model name."
        )
    else:
        print(f"Chat ({model}): {prev}{'…' if len(text) > 240 else ''}")
    return text


def chat_with_reasoning(
    system: str,
    user: str,
    model: str = CHAT_MODEL,
    temperature: float = GPT_TEMPERATURE,
) -> Tuple[str, str]:
    """Return (assistant text for parsing, reasoning trace for logging).

    When the model only fills ``reasoning``/``thinking`` and ``content`` is empty, the same
    text is returned as the first element (see :func:`_assistant_text_from_ollama_message`) and
    the second is empty to avoid duplicating a chain-of-thought in ``trace`` when it became the
    only body. When both ``content`` and ``reasoning`` are set, the first is the main text and
    the second is ``message.reasoning``.
    """
    temperature = 0.0
    if LLM_PROVIDER == "replicate":
        text = chat(system, user, model=model, temperature=temperature)
        return text, ""
    resp = _chat_completions_create_response(system, user, model, temperature)
    msg = resp.choices[0].message
    main = _assistant_text_from_ollama_message(msg)
    raw_c = (getattr(msg, "content", None) or "").strip()
    r = getattr(msg, "reasoning", None)
    trace_s = "" if r is None else str(r).strip()
    if not raw_c and trace_s and main == trace_s:
        return main, ""
    if raw_c:
        return main, trace_s
    return main, ""


def load_sections_csv(csv_path: str) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        raise RuntimeError(
            f"sections CSV not found: {csv_path}. Run build_sections.py to generate it."
        )
    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def read_questions_csv_resolved_headers(filepath: str) -> dict[str, Optional[str]]:
    """Return which column names :func:`read_questions_csv` would use (after priority rules).

    Keys: ``topic``, ``question``, ``scenario``, ``answer``, ``answer_line_numbers``.
    Values are the original header strings as they appear in the file, or ``None``.
    """
    def norm(s: str) -> str:
        return (s or "").strip().lower()

    text = read_text_robust(filepath)
    r = csv.DictReader(io.StringIO(text))
    fieldnames = list(r.fieldnames or [])
    headers = {norm(h): h for h in fieldnames}
    t_h, q_h, s_h, a_h, gl_h = _read_questions_csv_pick_columns(headers)
    return {
        "topic": t_h,
        "question": q_h,
        "scenario": s_h,
        "answer": a_h,
        "answer_line_numbers": gl_h,
    }


def _read_questions_csv_pick_columns(
    headers: dict[str, str],
) -> tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Map normalized header names to physical column names. Prefer Nabeel2-style
    (Guideline / Question / Answer) over other aliases that may appear *earlier* in the file
    (e.g. a ``Topic`` column before ``Guideline``, or ``Q`` before ``Question``).
    """
    # Guideline (human guideline name) should win over a separate Topic / key column
    topic_col_priority = (
        "guideline",
        "guideline_title",
        "guideline_names",
        "topic",
        "key",
        "chapter",
        "chap",
    )
    # Full "Question" before short "Q" and generic "Questions" (if multiple exist)
    q_col_priority = (
        "question",
        "user_question",
        "questions",
        "q",
    )
    scen_col_priority = (
        "scenario",
        "scenarios",
        "patient_scenario",
        "case",
        "vignette",
        "context",
    )
    a_col_priority = (
        "answer",
        "gold_answer",
        "reference_answer",
        "gold",
        "reference",
        "statements",
        "answer_from_numbered_lines",
    )
    gold_line_cols = ("answer_line_numbers",)
    t_h = next((headers[h] for h in topic_col_priority if h in headers), None)
    q_h = next((headers[h] for h in q_col_priority if h in headers), None)
    scen_h = next((headers[h] for h in scen_col_priority if h in headers), None)
    a_h = next((headers[h] for h in a_col_priority if h in headers), None)
    gl_h = next((headers[h] for h in gold_line_cols if h in headers), None)
    return t_h, q_h, scen_h, a_h, gl_h


def read_questions_csv(filepath: str) -> List[Tuple[str, str, str, List[int]]]:
    """Returns list of (topic, user_question, gold_answer, gold_line_numbers)."""
    def norm(s: str) -> str:
        return (s or "").strip().lower()

    text = read_text_robust(filepath)
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = list(reader.fieldnames or [])
    headers = {norm(h): h for h in fieldnames}
    topic_h, q_h, scen_h, a_h, gl_h = _read_questions_csv_pick_columns(headers)

    if not q_h:
        raise ValueError("Questions CSV must contain a question column (or common alias).")

    a_fn_lines = headers.get("answer_from_numbered_lines")
    out: List[Tuple[str, str, str, List[int]]] = []
    for row in reader:
        topic = (row.get(topic_h, "") or "").strip() if topic_h else ""
        q = (row.get(q_h, "") or "").strip()
        scen = (row.get(scen_h, "") or "").strip() if scen_h else ""
        gold = (row.get(a_h, "") or "").strip() if a_h else ""
        # If the main Answer cell is empty but a line-synthesized answer exists, use it for gold
        if not gold and a_fn_lines:
            gold = (row.get(a_fn_lines, "") or "").strip()
        gold_lns = parse_int_list(row.get(gl_h, "") or "") if gl_h else []
        if not q:
            continue
        user_q = f"Scenario: {scen}\nQuestion: {q}" if scen else q
        out.append((topic, user_q, gold, gold_lns))
    return out


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def embed_texts(texts: List[str], model: str = EMBED_MODEL) -> List[List[float]]:
    if client is None:
        raise RuntimeError(
            "embed_texts: no HTTP client (LLM_PROVIDER=replicate has no embeddings). "
            "Use Phase-1 dump with ollama/openai for embeddings, or PRECOMPUTED_RETRIEVAL_JSONL for LLM-only."
        )
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]


def cosine(a: List[float], b: List[float]) -> float:
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def load_embed_cache(path: str) -> Dict[str, List[float]]:
    cache: Dict[str, List[float]] = {}
    if not os.path.exists(path):
        return cache
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cache[obj["key"]] = obj["embedding"]
    return cache


def write_embed_cache(path: str, cache: Dict[str, List[float]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for k, emb in cache.items():
            f.write(json.dumps({"key": k, "embedding": emb}) + "\n")


def row_embedding_text(row: Dict[str, str]) -> str:
    """Sections CSV fields for every embed path: guideline_id, section_title, section_text (1500-char body cap)."""
    gid = (row.get("guideline_id", "") or "").strip()
    title = (row.get("section_title", "") or "").strip()
    body = ((row.get("section_text", "") or "")[:1500]).strip()
    parts: List[str] = []
    if gid:
        parts.append(f"guideline_id: {gid}")
    if title:
        parts.append(f"section_title: {title}")
    if body:
        parts.append(f"section_text: {body}")
    return "\n".join(parts) if parts else " "


def row_embedding_text_baseline_section(row: Dict[str, str]) -> str:
    """Dense baseline_section only: ``row_embedding_text`` plus CSV ``question_text``."""
    base = row_embedding_text(row).strip()
    qt = (row.get("question_text", "") or "").strip()
    if qt:
        return f"{base}\nquestion_text: {qt}" if base else f"question_text: {qt}"
    return base if base else " "


def ensure_section_embeddings(
    rows: List[Dict[str, str]],
    cache_path: str,
    embed_model: Optional[str] = None,
    embed_text_fn: Callable[[Dict[str, str]], str] = row_embedding_text,
) -> Dict[str, List[float]]:
    model = embed_model or EMBED_MODEL
    cache = load_embed_cache(cache_path)
    missing, missing_keys = [], []
    for r in rows:
        k = f"{r.get('guideline_id','')}|{r.get('section_id','')}"
        if k not in cache:
            missing.append(r)
            missing_keys.append(k)
    if missing:
        texts = [embed_text_fn(r) for r in missing]
        embs = embed_texts(texts, model=model)
        for k, e in zip(missing_keys, embs):
            cache[k] = e
        write_embed_cache(cache_path, cache)
    return cache


@dataclass
class SectionTfidfIndex:
    """Sparse TF–IDF vectors for sections; built once per run for baseline_section_tfidf."""

    vectorizer: Any
    matrix: Any
    key_to_row: Dict[str, int]


def build_section_tfidf_index(
    rows: List[Dict[str, str]],
    doc_text_fn: Callable[[Dict[str, str]], str],
    max_features: Optional[int] = None,
) -> SectionTfidfIndex:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as e:
        raise RuntimeError("Install scikit-learn for TF–IDF baseline: pip install scikit-learn") from e
    texts: List[str] = []
    keys: List[str] = []
    for r in rows:
        k = f"{r.get('guideline_id', '')}|{r.get('section_id', '')}"
        keys.append(k)
        t = doc_text_fn(r)
        texts.append(t if (t or "").strip() else " ")
    mf = max_features if max_features is not None else int(os.getenv("TFIDF_MAX_FEATURES", "65536") or "65536")
    ngram_hi = int(os.getenv("TFIDF_NGRAM_MAX", "2") or "2")
    ngram_hi = max(1, min(ngram_hi, 3))
    vec = TfidfVectorizer(
        max_features=mf,
        ngram_range=(1, ngram_hi),
        strip_accents="unicode",
        min_df=1,
        max_df=0.95,
        dtype=float,
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    key_to_row = {k: i for i, k in enumerate(keys)}
    return SectionTfidfIndex(vectorizer=vec, matrix=X, key_to_row=key_to_row)


def _top_sections_cumprob_tfidf(
    query: str,
    candidates: List[Dict[str, str]],
    index: SectionTfidfIndex,
    cum_prob: float = 0.8,
    max_k: int = 999999,
) -> Tuple[List[Dict[str, str]], List[float], float, float]:
    from sklearn.metrics.pairwise import cosine_similarity

    if not candidates:
        return [], [], 0.0, 0.0
    qv = index.vectorizer.transform([(query or "").strip() or " "])
    row_inds: List[int] = []
    for r in candidates:
        k = f"{r.get('guideline_id', '')}|{r.get('section_id', '')}"
        if k not in index.key_to_row:
            raise KeyError(f"TF–IDF index missing section key {k!r}; rebuild index from same SECTIONS_CSV.")
        row_inds.append(index.key_to_row[k])
    X_sub = index.matrix[row_inds]
    sims_arr = cosine_similarity(qv, X_sub, dense_output=True)[0]
    scored: List[Tuple[float, Dict[str, str]]] = [
        (float(sims_arr[i]), candidates[i]) for i in range(len(candidates))
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    top_sim = scored[0][0] if scored else 0.0
    sims = [s for s, _ in scored]
    probs = _softmax(sims)
    ent = softmax_entropy(probs)
    out: List[Dict[str, str]] = []
    running = 0.0
    for idx, (p, (_, r)) in enumerate(zip(probs, scored), start=1):
        out.append(r)
        running += p
        if running >= cum_prob or idx >= max_k:
            break
    return out, probs, ent, top_sim


def _select_source_text_tfidf(
    user_question: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    index: SectionTfidfIndex,
) -> Dict[str, Any]:
    candidates = [r for r in loaded_rows]
    if not candidates:
        return {
            "source_text": source_text,
            "section_ids_used": "",
            "retrieved_guideline_id": "",
            "retrieved_section_id": "",
            "similarity_score": 0.0,
            "source_mode_note": "no sections",
            "entropy_nats": 0.0,
            "entropy_bits": 0.0,
        }
    chosen, probs, ent_nats, top_sim = _top_sections_cumprob_tfidf(
        user_question, candidates, index,
        cum_prob=SECTIONS_CUM_PROB, max_k=TOPK_SECTIONS,
    )
    parts, used = [], []
    first_guideline_id, first_section_id = "", ""
    for r in chosen:
        txt = (r.get("section_text", "") or "").strip()
        if txt:
            parts.append(txt)
            sid = str(r.get("section_id", "")).strip()
            used.append(sid)
            if not first_section_id:
                first_guideline_id = str(r.get("guideline_id", "")).strip()
                first_section_id = sid
    st = "\n\n".join(parts).strip() or source_text
    return {
        "source_text": st,
        "section_ids_used": ",".join([u for u in used if u]),
        "retrieved_guideline_id": first_guideline_id,
        "retrieved_section_id": first_section_id,
        "similarity_score": float(top_sim),
        "source_mode_note": f"sections_prob80_tfidf(p={SECTIONS_CUM_PROB},max_k={TOPK_SECTIONS})",
        "entropy_nats": float(ent_nats),
        "entropy_bits": float(ent_nats / math.log(2)) if ent_nats else 0.0,
    }


def answer_with_baseline_section_tfidf(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    index: SectionTfidfIndex,
) -> Dict[str, Any]:
    sel_src = _select_source_text_tfidf(
        user_question, source_text, loaded_rows, index,
    )
    return {
        "answer": (sel_src.get("source_text") or "").strip(),
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "retrieved_guideline_id": sel_src.get("retrieved_guideline_id", ""),
        "retrieved_section_id": sel_src.get("retrieved_section_id", ""),
        "similarity_score": sel_src.get("similarity_score", 0.0),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
    }


# ---------------------------------------------------------------------------
# Verbatim matching (MatchResult, match_llm_text_to_verbatim_span)
# ---------------------------------------------------------------------------

@dataclass
class MatchResult:
    span: str
    start: int
    end: int
    score: float
    note: str


def _norm_loose(s: str) -> str:
    if not s:
        return ""
    s = (
        s.replace(""", '"').replace(""", '"')
        .replace("'", "'").replace("'", "'")
        .replace("–", "-").replace("—", "-")
        .replace("\u00a0", " ")
    )
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_keep_spaces(s: str) -> str:
    return _norm_loose(s)


def _char_ngrams(s: str, n: int = 5) -> List[str]:
    t = re.sub(r"\s+", "", s)
    if len(t) < n:
        return [t] if t else []
    return [t[i : i + n] for i in range(0, len(t) - n + 1)]


def _top_candidate_starts(
    src_norm: str,
    query_norm: str,
    ngram_n: int = 5,
    max_candidates: int = 40,
) -> List[int]:
    src_compact = re.sub(r"\s+", "", src_norm)
    q_compact = re.sub(r"\s+", "", query_norm)
    if not src_compact or not q_compact:
        return [0]
    q_ngrams = _char_ngrams(q_compact, n=ngram_n)
    if not q_ngrams:
        return [0]
    hit_positions = []
    for g in set(q_ngrams[: min(len(q_ngrams), 400)]):
        start = 0
        while True:
            idx = src_compact.find(g, start)
            if idx == -1:
                break
            hit_positions.append(idx)
            start = idx + 1
    if not hit_positions:
        return [0]
    hit_positions.sort()
    candidates = []
    last = None
    for p in hit_positions:
        if last is None or p - last > 80:
            candidates.append(p)
        last = p
    if len(candidates) > max_candidates:
        step = max(1, len(candidates) // max_candidates)
        candidates = candidates[::step][:max_candidates]
    return candidates or [0]


def _compact_index_map(text: str) -> Tuple[str, List[int]]:
    compact, mapping = [], []
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        compact.append(ch)
        mapping.append(i)
    return "".join(compact), mapping


_SENT_BOUNDARY_RE = re.compile(r"(?<=[.?!])\s+")


def _snap_to_sentence_bounds(
    src: str, start: int, end: int, max_expand: int = 600
) -> Tuple[int, int]:
    start0, end0 = start, end
    left = max(0, start - max_expand)
    chunk_left = src[left:start]
    m = list(_SENT_BOUNDARY_RE.finditer(chunk_left))
    if m:
        start = left + m[-1].end()
    else:
        para = chunk_left.rfind("\n\n")
        if para != -1:
            start = left + para + 2
    right = min(len(src), end + max_expand)
    chunk_right = src[end:right]
    m2 = _SENT_BOUNDARY_RE.search(chunk_right)
    if m2:
        end = end + m2.start()
    else:
        para2 = chunk_right.find("\n\n")
        if para2 != -1:
            end = end + para2
    if end <= start:
        return start0, end0
    return start, end


def match_llm_text_to_verbatim_span(
    copied_text: str,
    source_text: str,
    *,
    min_window_chars: int = 80,
    max_window_chars: int = 1800,
    snap_sentences: bool = True,
    score_threshold: float = 0.55,
) -> MatchResult:
    if not (copied_text or "").strip() or not (source_text or "").strip():
        return MatchResult(span="", start=0, end=0, score=0.0, note="empty input")
    src_compact, src_map = _compact_index_map(source_text)
    src_norm = _norm_keep_spaces(src_compact)
    q_norm = _norm_keep_spaces(copied_text)
    if not q_norm or not src_norm:
        return MatchResult(span="", start=0, end=0, score=0.0, note="normalization empty")
    cand_starts = _top_candidate_starts(src_norm, q_norm, ngram_n=5, max_candidates=40)
    q_len = len(re.sub(r"\s+", "", q_norm))
    sizes = sorted(
        set(
            [
                max(min_window_chars, int(q_len * 0.7)),
                max(min_window_chars, int(q_len * 1.0)),
                max(min_window_chars, int(q_len * 1.3)),
                max_window_chars,
            ]
        )
    )
    sizes = [s for s in sizes if s <= max_window_chars]
    if not sizes:
        sizes = [max_window_chars]
    best_score, best_start, best_end = -1.0, 0, 0
    src_compact_len = len(src_compact)
    for s0 in cand_starts:
        for w in sizes:
            c_start = max(0, min(src_compact_len - 1, s0))
            c_end = min(src_compact_len, c_start + w)
            if c_end <= c_start:
                continue
            cand_compact = src_compact[c_start:c_end]
            cand_norm = _norm_keep_spaces(cand_compact)
            score = difflib.SequenceMatcher(None, q_norm, cand_norm).ratio()
            if score > best_score:
                best_score = score
                o_start = src_map[c_start] if c_start < len(src_map) else 0
                o_end = (
                    src_map[c_end - 1] + 1
                    if (c_end - 1) < len(src_map)
                    else len(source_text)
                )
                best_start, best_end = o_start, o_end
    if best_score < score_threshold:
        paras = [p for p in re.split(r"\n\s*\n+", source_text) if p.strip()]
        if not paras:
            paras = [ln for ln in source_text.splitlines() if ln.strip()]
        if paras:
            best_p, best_ps = "", -1.0
            for p in paras[:2000]:
                ps = difflib.SequenceMatcher(
                    None, q_norm, _norm_keep_spaces(p)
                ).ratio()
                if ps > best_ps:
                    best_ps, best_p = ps, p
            if best_p:
                idx = source_text.find(best_p)
                if idx != -1:
                    best_start, best_end = idx, idx + len(best_p)
                return MatchResult(
                    span=best_p.strip(), start=best_start, end=best_end,
                    score=best_ps, note="fallback paragraph",
                )
    if snap_sentences and best_end > best_start:
        best_start, best_end = _snap_to_sentence_bounds(
            source_text, best_start, best_end
        )
    return MatchResult(
        span=source_text[best_start:best_end].strip(),
        start=best_start,
        end=best_end,
        score=float(best_score),
        note="window fuzzy match",
    )


# ---------------------------------------------------------------------------
# Sentence split (used by QNA methods)
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> List[str]:
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t:
        return []
    # Split at sentence boundaries (.?!) and before bullet ' • '
    parts = re.split(r"(?<=[.?!])\s+|\s+•\s+", t)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# QNA controls and guideline index
# ---------------------------------------------------------------------------

# QNA_METHOD: "baseline_section" | "baseline_section_body" | "baseline_section_tfidf" | "line_numbers" | ...
QNA_METHOD = os.getenv("QNA_METHOD", "line_numbers").strip().lower()
SOURCE_MODE = os.getenv("SOURCE_MODE", "llm_topic_full").strip().lower()
assert SOURCE_MODE in {"llm_topic_full", "sections_prob80"}
SECTIONS_CUM_PROB = float(os.getenv("SECTIONS_CUM_PROB", "0.8"))
TOPK_SECTIONS = int(os.getenv("TOPK_SECTIONS", "5"))
USE_FILTER_AGENT3 = os.getenv("USE_FILTER_AGENT3", "0").strip() in {"1", "true", "yes", "y"}
# When true (default), snap non-verbatim LLM spans to guideline text via match_llm_text_to_verbatim_span.
# When false, keep only strict is_verbatim() matches; otherwise use the prior-step value or "".
USE_VERBATIM_FUZZY_MATCH = os.getenv("USE_VERBATIM_FUZZY_MATCH", "1").strip().lower() in {
    "1",
    "true",
    "yes",
    "y",
}
# When false, :func:`is_verbatim` returns True for any non-empty string (skip substring-on-source validation).
USE_IS_VERBATIM_CHECK = os.getenv("USE_IS_VERBATIM_CHECK", "1").strip().lower() not in {
    "0",
    "false",
    "no",
    "n",
}
# When multiagent omits use_agent3 (None), this gate applies. Prefer METHODS=multiagent_agent3 for Agent 3.
MULTI_USE_AGENT3 = os.getenv("MULTI_USE_AGENT3", "0").strip() in {"1", "true", "yes", "y"}
# Optional: use a different LLM for Agent 3 (after first two prompts) in method 2 and 3
COPY2_AGENT3_MODEL = (os.getenv("COPY2_AGENT3_MODEL", "").strip() or None)  # method 2 filter agent
MULTI_AGENT3_MODEL = (os.getenv("MULTI_AGENT3_MODEL", "").strip() or None)   # method 3 Agent 3
# Run all method configs × Ollama models (SOURCE_MODE llm_topic_full or sections_prob80 for retrieval).
RUN_ALL_METHODS = os.getenv("RUN_ALL_METHODS", "0").strip() in {"1", "true", "yes", "y"}
# Run baseline_section (+ optional baseline_section_body) across EMBED_MODELS; then exit unless overridden via CLI
RUN_BASELINES = os.getenv("RUN_BASELINES", "0").strip() in {"1", "true", "yes", "y"}
# If RUN_BASELINES=1, still run LLM block after baselines (not after --baselines-only).
RUN_CONTINUE_AFTER_BASELINES = os.getenv("RUN_CONTINUE_AFTER_BASELINES", "0").strip() in {"1", "true", "yes", "y"}
# When running baselines, also run baseline_section_body (no question_text in section documents)
RUN_BASELINE_SECTION_BODY = os.getenv("RUN_BASELINE_SECTION_BODY", "1").strip().lower() not in {
    "0", "false", "no", "n",
}
# Sparse TF–IDF cosine baseline (one run; uses section title + body same as dense baseline text)
RUN_BASELINE_TFIDF = os.getenv("RUN_BASELINE_TFIDF", "1").strip().lower() not in {
    "0", "false", "no", "n",
}
# Only detect topics for each question (no answering), write results to CSV
RUN_TOPIC_DETECTION_ONLY = os.getenv("RUN_TOPIC_DETECTION_ONLY", "0").strip() in {"1", "true", "yes", "y"}
# Pipeline test mode: run on first N questions only (default: on, N=3). Set PIPELINE_TEST_MODE=0 for full run.
PIPELINE_TEST_MODE = os.getenv("PIPELINE_TEST_MODE", "0").strip() in {"1", "true", "yes", "y"}
PIPELINE_TEST_N_QUESTIONS = int(os.getenv("PIPELINE_TEST_N_QUESTIONS", "3").strip() or "3")
# Drop the first N rows from QUESTIONS_CSV after load (before pipeline test slice). Env QA_SKIP_FIRST.
QA_SKIP_FIRST_DEFAULT = int(os.getenv("QA_SKIP_FIRST", "0").strip() or "0")
# Keep every Nth question (1-based stride): QA_STRIDE=5 keeps questions 1, 6, 11, …  0 = disabled.
QA_STRIDE_DEFAULT = int(os.getenv("QA_STRIDE", "0").strip() or "0")
# In run_evaluation, re-call topic selection on row 0 and every Nth row (1=every row; 0 or negative=row 0 only).
try:
    TOPIC_SELECTION_EVERY_N = int((os.getenv("TOPIC_SELECTION_EVERY_N", "10") or "10").strip())
except ValueError:
    TOPIC_SELECTION_EVERY_N = 10
# If 1: re-run topic selection only when the CSV topic/guideline column value changes (normalized); ignores N.
TOPIC_SELECTION_ON_GUIDELINE_CHANGE = os.getenv(
    "TOPIC_SELECTION_ON_GUIDELINE_CHANGE", "0"
).strip() in {"1", "true", "yes", "y"}
# sections_prob80: restrict retrieval to section rows whose guideline_id matches the selected topic (file stem).
SECTIONS_RETRIEVAL_FILTER_GUIDELINE = os.getenv("SECTIONS_RETRIEVAL_FILTER_GUIDELINE", "0").strip() in {
    "1", "true", "yes", "y",
}
# In run_evaluation: if CSV topic column is non-empty and differs from selected guideline_id, abort.
REQUIRE_CSV_TOPIC_MATCH = os.getenv("REQUIRE_CSV_TOPIC_MATCH", "0").strip() in {"1", "true", "yes", "y"}
# If 1: use the CSV topic/guideline cell as guideline_id for each row (no topic-selection LLM when
# the cell is non-empty). Resolves typos via the same logic as topic selection. Empty cell falls back
# to TOPIC_SELECTION_EVERY_N / TOPIC_SELECTION_ON_GUIDELINE_CHANGE behavior.
USE_CSV_TOPIC_AS_GUIDELINE_ID = os.getenv(
    "USE_CSV_TOPIC_AS_GUIDELINE_ID", "0"
).strip() in {"1", "true", "yes", "y"}
# Candidate guideline_id values for the topic-selection LLM (and topic_probe / topic_detection):
#   guideline_folder — all keys from the guideline index (default).
#   sections_csv — unique guideline_id from SECTIONS_CSV intersected with index keys (only IDs that have sections).
TOPIC_SELECTION_ID_SOURCE = os.getenv("TOPIC_SELECTION_ID_SOURCE", "guideline_folder").strip().lower()
# Optional: PRECOMPUTED_RETRIEVAL_JSONL — per-row sections_prob80 segments (see dump_precomputed_retrieval.py).
# In run_topic_detection / topic_probe: if CSV topic is non-empty and differs from detected id (after
# _normalize_guideline_topic_key), abort immediately. Set to 0 to write full topic_detection.csv with N marks.
REQUIRE_TOPIC_DETECTION_MATCH = os.getenv("REQUIRE_TOPIC_DETECTION_MATCH", "1").strip() in {
    "1", "true", "yes", "y",
}
# Before full pipeline: run topic selection on row 0 and every Nth row only; write topic_probe.csv (0=off).
# If RUN_TOPIC_DETECTION_ONLY=1, subsample topic_detection.csv the same way (all rows when 0).
try:
    TOPIC_PROBE_EVERY_N = int((os.getenv("TOPIC_PROBE_EVERY_N", "0") or "0").strip())
except ValueError:
    TOPIC_PROBE_EVERY_N = 0


def build_guideline_index(
    guideline_folder: str,
    guideline_files: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, str]:
    if guideline_files:
        return {g["guideline_id"]: g["text"] for g in guideline_files if isinstance(g, dict) and "guideline_id" in g}
    tmp = read_guideline_folder(guideline_folder)
    return {g["guideline_id"]: g["text"] for g in tmp}


def topic_candidate_guideline_ids(
    guideline_index: Dict[str, str],
    loaded_rows: Optional[List[Dict[str, str]]] = None,
) -> List[str]:
    """IDs the topic LLM may return: full index keys or only those present in SECTIONS_CSV."""
    keys = set(guideline_index.keys())
    src = TOPIC_SELECTION_ID_SOURCE
    if src in {"sections_csv", "sections", "section_csv"}:
        if not loaded_rows:
            raise RuntimeError(
                "TOPIC_SELECTION_ID_SOURCE=sections_csv requires section rows loaded from SECTIONS_CSV "
                "(load_sections_csv before topic selection)."
            )
        from_csv = {
            (r.get("guideline_id") or "").strip()
            for r in loaded_rows
            if (r.get("guideline_id") or "").strip()
        }
        cand = sorted(from_csv & keys)
        if not cand:
            raise RuntimeError(
                "TOPIC_SELECTION_ID_SOURCE=sections_csv: no guideline_id in SECTIONS_CSV matches "
                "a key in the guideline index. Check SECTIONS_CSV vs GUIDELINE_FOLDER."
            )
        return cand
    if src in {"guideline_folder", "folder", "index", "guidelines"}:
        return sorted(keys)
    raise RuntimeError(
        f"TOPIC_SELECTION_ID_SOURCE={TOPIC_SELECTION_ID_SOURCE!r} invalid; "
        "use guideline_folder or sections_csv"
    )


def method_tag(base: str, embed_model: Optional[str] = None, main_model: Optional[str] = None) -> str:
    fam = str(os.getenv("OLLAMA_FAMILY", "") or "").strip()
    llm = f"|llm={main_model}" if main_model else ""
    m2a3m = f"|m2a3m={COPY2_AGENT3_MODEL}" if COPY2_AGENT3_MODEL else ""
    m3a3m = f"|m3a3m={MULTI_AGENT3_MODEL}" if MULTI_AGENT3_MODEL else ""
    emb = f"|emb={embed_model}" if embed_model else ""
    return (
        f"{base}"
        f"{llm}"
        f"|fam={fam}"
        f"|src={SOURCE_MODE}"
        f"|p={SECTIONS_CUM_PROB if SOURCE_MODE == 'sections_prob80' else ''}"
        f"|topk={TOPK_SECTIONS}"
        f"|m2a3={1 if USE_FILTER_AGENT3 else 0}"
        f"|m3a3={1 if MULTI_USE_AGENT3 else 0}"
        f"|vfuzz={1 if USE_VERBATIM_FUZZY_MATCH else 0}"
        f"|ivc={1 if USE_IS_VERBATIM_CHECK else 0}"
        f"{m2a3m}{m3a3m}{emb}"
    )


def _norm_line_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def _normalize_guideline_topic_key(s: str) -> str:
    """Normalize topic / guideline_id strings so CSV labels match file stems.

    Stems often replace ``:`` with ``_`` (colon is invalid or avoided on some
    filesystems). Collapses whitespace and lowercases for comparison only.
    """
    t = (s or "").strip().lower()
    t = t.replace(":", "_")
    t = re.sub(r"\s+", " ", t)
    return t


def filter_qa_rows_first_per_topic(
    qa_rows: List[Tuple[str, str, str, List[int]]],
) -> List[Tuple[str, str, str, List[int]]]:
    """Preserve CSV order; keep only the first row per topic label (``_normalize_guideline_topic_key``).

    Rows with an empty topic column share one bucket (only the first such row is kept).
    """
    seen: Set[str] = set()
    out: List[Tuple[str, str, str, List[int]]] = []
    for topic, user_q, gold, gold_lns in qa_rows:
        raw = (topic or "").strip()
        bucket = _normalize_guideline_topic_key(raw) if raw else "__empty_topic__"
        if bucket in seen:
            continue
        seen.add(bucket)
        out.append((topic, user_q, gold, gold_lns))
    return out


def apply_questions_csv_pipeline_filter(
    qa_rows: List[Tuple[str, str, str, List[int]]],
    *,
    qa_skip_first: int = 0,
    qa_stride: int = 0,
    first_per_topic_only: bool = False,
    pipeline_test_mode: bool = False,
    pipeline_test_n: int = 3,
    questions_path: str = "QUESTIONS_CSV",
) -> List[Tuple[str, str, str, List[int]]]:
    """Apply the same row slicing as :func:`main` after :func:`read_questions_csv`.

    Use this when re-aligning gold to ``*_qa.csv`` (e.g. :mod:`analysis.resync_gold_from_questions_csv`)
    so index ``i`` matches the row order the pipeline used. Without these filters, resync can pull
    gold from the wrong spreadsheet row if ``QA_SKIP_FIRST``, ``QA_FIRST_PER_TOPIC_ONLY``, or
    ``PIPELINE_TEST_MODE`` was on for the run.
    """
    rows = list(qa_rows)
    if qa_skip_first:
        if qa_skip_first >= len(rows):
            raise RuntimeError(
                f"QA_SKIP_FIRST={qa_skip_first} but only {len(rows)} questions loaded from {questions_path!r}"
            )
        rows = rows[qa_skip_first:]
        print(
            f"QA_SKIP_FIRST={qa_skip_first}: {len(rows)} questions from row index {qa_skip_first} onward"
        )
    if qa_stride and qa_stride > 1:
        rows = rows[::qa_stride]
        print(f"QA_STRIDE={qa_stride}: keeping every {qa_stride}th question → {len(rows)} question(s)")
    if first_per_topic_only:
        n_before = len(rows)
        rows = filter_qa_rows_first_per_topic(rows)
        print(
            f"QA_FIRST_PER_TOPIC_ONLY: kept {len(rows)} of {n_before} question(s) "
            "(first row per topic label; empty topic = one row)"
        )
    if pipeline_test_mode:
        n_use = min(int(pipeline_test_n), len(rows))
        rows = rows[:n_use]
        print(f"Pipeline test mode: using first {len(rows)} questions")
    return rows


def prf1(pred: List[int], gold: List[int]) -> Tuple[float, float, float]:
    ps, gs = set(pred or []), set(gold or [])
    if not ps and not gs:
        return (1.0, 1.0, 1.0)
    if not ps and gs:
        return (0.0, 0.0, 0.0)
    tp = len(ps & gs)
    prec = tp / len(ps) if ps else 0.0
    rec = tp / len(gs) if gs else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return (prec, rec, f1)


def _clean_source_lines(text: str, short_line_max_chars: int = 3) -> str:
    """Normalise guideline text before line-numbering:
    - Strip leading/trailing whitespace from every line.
    - Drop blank (empty after strip) lines.
    - Merge lines whose stripped length is <= short_line_max_chars into the next non-empty line
      (e.g. lone bullets, section letters, stray punctuation).
    """
    raw = [ln.strip() for ln in (text or "").splitlines()]
    # Forward-merge short fragments: accumulate them and prepend to the next real line.
    result: List[str] = []
    pending = ""
    for ln in raw:
        if not ln:
            continue
        if len(ln) <= short_line_max_chars:
            pending = (pending + " " + ln).strip() if pending else ln
        else:
            result.append((pending + " " + ln).strip() if pending else ln)
            pending = ""
    if pending:
        result.append(pending)
    return "\n".join(result)


def add_line_numbers(text: str) -> str:
    lines = (text or "").splitlines()
    return "\n".join([f"{i+1:04d}: {ln}" for i, ln in enumerate(lines)])


def _norm_line(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def pick_lines_by_numbers(
    text: str,
    line_numbers: List[int],
    *,
    unique_normalized: bool = False,
) -> str:
    """Join lines by 1-based indices. By default, keeps every index in order (incl. duplicates
    and empty lines) so the answer matches the model's LINES: list. If ``unique_normalized`` is
    True, skip blank lines and drop a line when its normalized text was already output (legacy).
    """
    lines = (text or "").splitlines()
    if not unique_normalized:
        out: List[str] = []
        for n in line_numbers:
            if 1 <= n <= len(lines):
                out.append(lines[n - 1])
        return "\n".join(out).strip()
    out_u, seen = [], set()
    for n in line_numbers:
        if 1 <= n <= len(lines):
            line = lines[n - 1]
            key = _norm_line(line)
            if key and key not in seen:
                out_u.append(line)
                seen.add(key)
    return "\n".join(out_u).strip()


def match_gold_to_line_numbers(gold_text: str, source_text: str) -> List[int]:
    """Find which source line numbers the gold answer text matches (by normalized line content)."""
    if not (gold_text or "").strip() or not (source_text or "").strip():
        return []
    src_lines = (source_text or "").splitlines()
    gold_norms = {_norm_line(ln) for ln in (gold_text or "").splitlines() if _norm_line(ln)}
    matched = []
    for i, ln in enumerate(src_lines):
        if _norm_line(ln) in gold_norms:
            matched.append(i + 1)
    return matched


def parse_int_list(s: str) -> List[int]:
    s = s or ""
    nums = list(int(x) for x in re.findall(r"\b\d+\b", s))
    for a, b in re.findall(r"\b(\d+)\s*-\s*(\d+)\b", s):
        a, b = int(a), int(b)
        if a <= b and (b - a) <= 2000:
            nums.extend(range(a, b + 1))
    return sorted(set(nums))


def _norm_for_match(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip()).lower()


def is_verbatim(copied_text: str, source_text: str) -> bool:
    ct = (copied_text or "").strip()
    if not ct:
        return False
    if not USE_IS_VERBATIM_CHECK:
        return True
    return _norm_for_match(ct) in _norm_for_match(source_text)


def _verbatim_fuzzy_enabled(override: Optional[bool]) -> bool:
    """Use env USE_VERBATIM_FUZZY_MATCH unless callers pass an explicit override."""
    if override is not None:
        return override
    return USE_VERBATIM_FUZZY_MATCH


def _first_verbatim_in_order(candidates: List[str], source_text: str) -> List[str]:
    """Return [c] for the first substring in candidates that appears verbatim in source_text, else []."""
    for c in candidates:
        if c and is_verbatim(c, source_text):
            return [c]
    return []


def _softmax(xs: List[float]) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def softmax_entropy(probs: List[float]) -> float:
    ps = [p for p in (probs or []) if p > 0.0]
    if not ps:
        return 0.0
    return -sum(p * math.log(p) for p in ps)


# ---------------------------------------------------------------------------
# Topic selection and section restriction
# ---------------------------------------------------------------------------

TOPIC_SYSTEM = "You are a clinical librarian. Return JSON only."


def _resolve_selected_guideline_id(gid: str, guideline_ids: List[str], raw: str) -> str:
    """Map model ``guideline_id`` string to one of ``guideline_ids``.

    Never falls back to ``guideline_ids[0]``: if the model returns a typo or
    concatenation not in the list, picking the first sorted ID (e.g. Anaphylaxis)
    is wrong. Prefer longest in-list ID appearing in the raw response, then
    difflib close / ratio match.
    """
    gid = (gid or "").strip()
    if not guideline_ids:
        raise RuntimeError("select_guideline_topic: empty guideline_ids")
    if gid in guideline_ids:
        return gid
    raw_l = (raw or "").lower()
    in_raw = [x for x in guideline_ids if x.lower() in raw_l]
    if len(in_raw) == 1:
        return in_raw[0]
    if len(in_raw) > 1:
        return max(in_raw, key=len)
    close = difflib.get_close_matches(gid, guideline_ids, n=1, cutoff=0.72)
    if close:
        return close[0]
    scored = [
        (difflib.SequenceMatcher(None, gid.lower(), x.lower()).ratio(), x) for x in guideline_ids
    ]
    scored.sort(key=lambda t: t[0], reverse=True)
    best_r, best = scored[0]
    if best_r >= 0.84:
        return best
    raise RuntimeError(
        f"Topic selection returned guideline_id {gid!r} which is not in the available list "
        f"and has no close match (best similarity {best_r:.3f} to {best!r}). "
        f"Fix filenames/labels or improve the model output."
    )


def _csv_topic_to_guideline_id(topic: str, guideline_index: Dict[str, str]) -> str:
    """Map CSV topic cell to a key in ``guideline_index`` (same resolution as topic LLM output)."""
    exp = (topic or "").strip()
    if not exp:
        raise ValueError("CSV topic cell is empty; cannot use USE_CSV_TOPIC_AS_GUIDELINE_ID for this row")
    keys = sorted(guideline_index.keys())
    if exp in guideline_index:
        return exp
    return _resolve_selected_guideline_id(exp, keys, exp)


def eval_row_use_guideline_id(
    row_index: int,
    topic: str,
    guideline_index: Dict[str, str],
    gid: Optional[str],
    prev_csv_topic: Optional[str],
    topic_selection_every_n: Optional[int] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Same topic/guideline gating as ``run_evaluation`` (before ``answer_qna_prompted``).

    Returns ``(use_guideline_id, updated_prev_csv_topic)``. ``updated_prev_csv_topic`` is only
    meaningful when ``TOPIC_SELECTION_ON_GUIDELINE_CHANGE`` is true (otherwise returns ``prev_csv_topic``).
    """
    tsn = topic_selection_every_n if topic_selection_every_n is not None else TOPIC_SELECTION_EVERY_N
    new_prev = prev_csv_topic
    if USE_CSV_TOPIC_AS_GUIDELINE_ID and (topic or "").strip():
        return _csv_topic_to_guideline_id(topic, guideline_index), new_prev
    if TOPIC_SELECTION_ON_GUIDELINE_CHANGE:
        cur_t = (topic or "").strip()
        pr_t = (prev_csv_topic or "").strip()
        rerun_topic = row_index == 0 or (
            _normalize_guideline_topic_key(cur_t) != _normalize_guideline_topic_key(pr_t)
        )
        new_prev = topic
    elif tsn <= 0:
        rerun_topic = row_index == 0
    else:
        rerun_topic = row_index == 0 or (row_index % tsn == 0)
    use_guideline_id = None if rerun_topic else gid
    return use_guideline_id, new_prev


def retrieval_override_from_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Subset of a precomputed JSONL record for ``_select_source_text(..., retrieval_override=...)``."""
    return {
        "source_text": rec.get("source_text", "") or "",
        "section_ids_used": rec.get("section_ids_used", "") or "",
        "retrieved_guideline_id": rec.get("retrieved_guideline_id", "") or "",
        "retrieved_section_id": rec.get("retrieved_section_id", "") or "",
        "similarity_score": float(rec.get("similarity_score", 0.0) or 0.0),
        "source_mode_note": rec.get("source_mode_note", "") or "",
        "entropy_nats": float(rec.get("entropy_nats", 0.0) or 0.0),
        "entropy_bits": float(rec.get("entropy_bits", 0.0) or 0.0),
    }


def load_precomputed_retrieval_jsonl(
    path: str,
    qa_rows: List[Tuple[str, str, str, List[int]]],
) -> List[Dict[str, Any]]:
    """Load one JSON object per line; align to ``qa_rows`` by (topic, question) key.

    The JSONL may contain more rows than ``qa_rows`` (e.g. a full-dataset dump used with
    QA_STRIDE / QA_SKIP_FIRST / PIPELINE_TEST_MODE): only the rows whose (topic, question)
    pair matches a row in ``qa_rows`` are used.  A warning is printed for any qa_row that
    has no matching entry in the JSONL; those rows will fall back to live retrieval.
    """
    # Build lookup: (topic, question) → record.  Also keep row_index lookup as fallback.
    by_tq: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_idx: Dict[int, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
            t_key = (str(obj.get("topic") or "").strip(), str(obj.get("question") or "").strip())
            by_tq[t_key] = obj
            if "row_index" in obj:
                by_idx[int(obj["row_index"])] = obj

    out: List[Dict[str, Any]] = []
    missing = 0
    for i, (topic, user_q, _gold, _lns) in enumerate(qa_rows):
        t_key = (str(topic or "").strip(), str(user_q or "").strip())
        rec = by_tq.get(t_key) or by_idx.get(i)
        if rec is None:
            print(
                f"WARN: no precomputed retrieval entry for row {i} "
                f"(topic={topic!r}, question={user_q[:60]!r}…); will use live retrieval.",
                flush=True,
            )
            missing += 1
            # Use an empty override so _select_source_text falls through to live retrieval.
            out.append({})
        else:
            for k in ("guideline_id", "source_text"):
                if k not in rec:
                    raise ValueError(f"{path}: entry for row {i} missing {k!r}")
            out.append(rec)
    if missing:
        print(
            f"WARN: {missing}/{len(qa_rows)} rows have no precomputed retrieval entry — "
            "they will call the embeddings API.",
            flush=True,
        )
    else:
        print(
            f"Precomputed retrieval: matched all {len(qa_rows)} qa_rows from {len(by_tq)} JSONL entries.",
            flush=True,
        )
    return out


def select_guideline_topic(user_question: str, guideline_ids: List[str]) -> Dict[str, Any]:
    items = "\n".join([f"- {gid}" for gid in guideline_ids])
    prompt = f"""You are selecting the most relevant clinical guideline. Each line is one allowed
    ``guideline_id`` (the topic key / file stem for that guideline). You must pick from this list only.

    USER QUESTION:
    {user_question}

    ALLOWED guideline_id VALUES (choose exactly one string from this list, verbatim):
    {items}

    INSTRUCTIONS:
    1. Select exactly ONE guideline_id from the list above (copy the identifier exactly).
    2. Choose the most directly relevant guideline.
    3. If no perfect match exists, select the closest relevant guideline_id.
    4. Do NOT invent new IDs or variants not in the list.
    5. Do NOT output explanations outside JSON.

    OUTPUT FORMAT (STRICT JSON ONLY):
    {{
    "guideline_id": "<one of the listed IDs>",
    "rationale": "<max 1 short sentence>"
    }}
    """
    raw = chat(TOPIC_SYSTEM, prompt, model=TOPIC_MODEL, temperature=GPT_TEMPERATURE)
    obj = first_json_block(raw) or {}
    print(f"Topic selection raw: {raw}")
    print(f"Topic selection obj: {obj}")
    gid_raw = str(obj.get("guideline_id", "")).strip()
    gid = _resolve_selected_guideline_id(gid_raw, guideline_ids, raw)
    if gid != gid_raw:
        print(f"Topic selection resolved {gid_raw!r} -> {gid!r}")
    return {"guideline_id": gid, "rationale": str(obj.get("rationale", "")).strip()}


def run_topic_detection(
    qa_rows: List[Tuple[str, str, str, List[int]]],
    guideline_index: Dict[str, str],
    results_dir: Optional[str] = None,
    row_stride: Optional[int] = None,
    output_filename: str = "topic_detection.csv",
    loaded_rows: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Run topic selection without answering. Writes a CSV.

    If ``TOPIC_SELECTION_ON_GUIDELINE_CHANGE`` is true (same flag as ``run_evaluation``):
    one row per question in the CSV; the topic LLM runs only when the CSV topic/guideline
    cell changes (normalized), otherwise the previous ``guideline_id`` is reused. No fixed N.

    Else if ``row_stride`` is a positive integer, only those row indices are written and
    each gets an LLM call (row 0, then every Nth row).

    Else: every row gets an LLM call.

    ``match`` column values: ``Y`` (ok), ``N`` (mismatch), ``N/A`` (no expected topic in CSV).

    When ``REQUIRE_TOPIC_DETECTION_MATCH`` is true and the CSV topic column is non-empty,
    a mismatch vs the detected ``guideline_id`` (after ``_normalize_guideline_topic_key``)
    raises ``RuntimeError`` immediately.

    ``loaded_rows``: section CSV rows; required when ``TOPIC_SELECTION_ID_SOURCE=sections_csv``.
    """
    available = topic_candidate_guideline_ids(guideline_index, loaded_rows)
    llm_rows: Set[int]
    emit_indices: List[int]

    if TOPIC_SELECTION_ON_GUIDELINE_CHANGE:
        llm_rows = set()
        prev_csv_topic: Optional[str] = None
        for i, (topic, *_rest) in enumerate(qa_rows):
            cur_t = (topic or "").strip()
            pr_t = (prev_csv_topic or "").strip()
            if i == 0 or _normalize_guideline_topic_key(cur_t) != _normalize_guideline_topic_key(pr_t):
                llm_rows.add(i)
            prev_csv_topic = topic
        emit_indices = list(range(len(qa_rows)))
        print(
            f"Topic detection: {len(qa_rows)} CSV rows, {len(llm_rows)} LLM topic call(s) "
            f"(when topic/guideline column changes), {len(available)} guidelines"
        )
    elif row_stride is not None and row_stride > 0:
        emit_indices = [i for i in range(len(qa_rows)) if i % row_stride == 0]
        llm_rows = set(emit_indices)
        print(
            f"Detecting topics for {len(emit_indices)}/{len(qa_rows)} questions "
            f"(row_stride={row_stride}) across {len(available)} guidelines"
        )
    else:
        emit_indices = list(range(len(qa_rows)))
        llm_rows = set(emit_indices)
        print(f"Detecting topics for {len(qa_rows)} questions across {len(available)} guidelines")

    rows: List[Dict[str, str]] = []
    last_gid = ""
    last_rationale = ""
    for pos, i in enumerate(emit_indices):
        topic, user_q, gold, *_rest = qa_rows[i]
        if i in llm_rows:
            sel = select_guideline_topic(user_q, available)
            gid = sel["guideline_id"]
            rationale = sel.get("rationale", "")
            last_gid = gid
            last_rationale = rationale
        else:
            gid = last_gid
            rationale = "(reused — same CSV topic/guideline as previous row)"
        if (topic or "").strip() and _normalize_guideline_topic_key(gid) == _normalize_guideline_topic_key(
            topic
        ):
            match = "Y"
        elif not (topic or "").strip():
            match = "N/A"
        else:
            match = "N"
        tag = "LLM" if i in llm_rows else "reuse"
        print(
            f"  [row {i + 1}/{len(qa_rows)} {tag} {pos + 1}/{len(emit_indices)}] {user_q[:100]}"
        )
        print(f"         Detected guideline_id: {gid}")
        print(
            f"         Expected (CSV topic): {topic!r}"
            if (topic or "").strip()
            else "         Expected (CSV topic): (empty — add a topic/guideline column to verify matches)"
        )
        if match == "Y":
            print("         Topic match: OK (normalized expected == detected)")
        elif match == "N/A":
            print("         Topic match: N/A — cannot pass/fail without expected topic in CSV")
        else:
            print(
                "         *** TOPIC MISMATCH *** "
                f"expected normalized {_normalize_guideline_topic_key(topic)!r} "
                f"!= detected normalized {_normalize_guideline_topic_key(gid)!r}"
            )
        print(f"         Rationale: {rationale}")
        if REQUIRE_TOPIC_DETECTION_MATCH and (topic or "").strip() and match == "N":
            raise RuntimeError(
                f"Row {i + 1} (0-based index {i}): detected topic does not match CSV guideline/topic "
                f"after normalization (e.g. ':' vs '_' in filenames). "
                f"Expected {topic!r} vs detected {gid!r}. "
                f"Set REQUIRE_TOPIC_DETECTION_MATCH=0 to record mismatches in CSV without stopping."
            )
        rows.append({
            "row_index": str(i),
            "question": user_q,
            "expected_topic": topic,
            "detected_topic": gid,
            "match": match,
            "rationale": rationale,
        })

    n_match = sum(1 for r in rows if r["match"] == "Y")
    n_mismatch = sum(1 for r in rows if r["match"] == "N")
    n_na = sum(1 for r in rows if r["match"] == "N/A")
    print(
        f"\nTopic detection summary: {n_match} OK, {n_mismatch} MISMATCH, "
        f"{n_na} N/A (no expected topic in CSV), {len(rows)} rows total"
    )
    if n_mismatch:
        print(
            "WARNING: At least one row failed topic check against CSV. "
            "See *** TOPIC MISMATCH *** lines above. "
            "Set REQUIRE_TOPIC_DETECTION_MATCH=0 to continue without abort (when topic column is set)."
        )

    out_dir = Path(results_dir or QNA_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / output_filename
    headers = ["row_index", "question", "expected_topic", "detected_topic", "match", "rationale"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {out_path}")
    return rows


def _top_sections_cumprob_info(
    query: str,
    candidates: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    cum_prob: float = 0.8,
    max_k: int = 999999,
    embed_model: Optional[str] = None,
    section_embed_text_fn: Optional[Callable[[Dict[str, str]], str]] = None,
) -> Tuple[List[Dict[str, str]], List[float], float, float]:
    """Returns (chosen_rows, probs, entropy_nats, top_similarity)."""
    if not candidates:
        return [], [], 0.0, 0.0
    text_fn = section_embed_text_fn or row_embedding_text
    model = embed_model or EMBED_MODEL
    q_emb = embed_texts([query], model=model)[0]
    scored: List[Tuple[float, Dict[str, str]]] = []
    for r in candidates:
        key = f"{r.get('guideline_id','')}|{r.get('section_id','')}"
        e = section_emb_cache.get(key)
        if e is None:
            e = embed_texts([text_fn(r)], model=model)[0]
            section_emb_cache[key] = e
        scored.append((cosine(q_emb, e), r))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_sim = scored[0][0] if scored else 0.0
    sims = [s for s, _ in scored]
    probs = _softmax(sims)
    ent = softmax_entropy(probs)
    out: List[Dict[str, str]] = []
    running = 0.0
    for idx, (p, (_, r)) in enumerate(zip(probs, scored), start=1):
        out.append(r)
        running += p
        if running >= cum_prob or idx >= max_k:
            break
    return out, probs, ent, top_sim


def _select_source_text(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    source_mode: str = SOURCE_MODE,
    embed_model: Optional[str] = None,
    section_embed_text_fn: Optional[Callable[[Dict[str, str]], str]] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if retrieval_override is not None and retrieval_override:
        o = retrieval_override
        st = (o.get("source_text") or "").strip()
        if not st:
            st = (source_text or "").strip()
        return {
            "source_text": st,
            "section_ids_used": str(o.get("section_ids_used", "") or ""),
            "retrieved_guideline_id": str(o.get("retrieved_guideline_id", "") or ""),
            "retrieved_section_id": str(o.get("retrieved_section_id", "") or ""),
            "similarity_score": float(o.get("similarity_score", 0.0) or 0.0),
            "source_mode_note": str(o.get("source_mode_note", "") or ""),
            "entropy_nats": float(o.get("entropy_nats", 0.0) or 0.0),
            "entropy_bits": float(o.get("entropy_bits", 0.0) or 0.0),
        }
    if source_mode != "sections_prob80":
        return {
            "source_text": source_text,
            "section_ids_used": "",
            "retrieved_guideline_id": "",
            "retrieved_section_id": "",
            "similarity_score": 0.0,
            "source_mode_note": "",
            "entropy_nats": 0.0,
            "entropy_bits": 0.0,
        }
    gid_filter = (guideline_id or "").strip()
    gid_norm = _normalize_guideline_topic_key(gid_filter) if gid_filter else ""
    if SECTIONS_RETRIEVAL_FILTER_GUIDELINE and gid_filter:
        candidates = [
            r for r in loaded_rows
            if _normalize_guideline_topic_key(r.get("guideline_id", "") or "") == gid_norm
        ]
        if not candidates:
            candidates = [
                r for r in loaded_rows
                if (r.get("guideline_id", "") or "").strip() == gid_filter
            ]
        if not candidates:
            candidates = [
                r for r in loaded_rows
                if (r.get("guideline_id", "") or "").strip().lower() == gid_filter.lower()
            ]
        if not candidates:
            print(
                f"WARNING: no section rows for guideline_id={gid_filter!r}; "
                "falling back to all sections for retrieval."
            )
            candidates = [r for r in loaded_rows]
    else:
        candidates = [r for r in loaded_rows]
    if not candidates:
        return {
            "source_text": source_text,
            "section_ids_used": "",
            "retrieved_guideline_id": "",
            "retrieved_section_id": "",
            "similarity_score": 0.0,
            "source_mode_note": "no sections for guideline",
            "entropy_nats": 0.0,
            "entropy_bits": 0.0,
        }
    chosen, probs, ent_nats, top_sim = _top_sections_cumprob_info(
        user_question, candidates, section_emb_cache,
        cum_prob=SECTIONS_CUM_PROB, max_k=TOPK_SECTIONS,
        embed_model=embed_model,
        section_embed_text_fn=section_embed_text_fn,
    )
    parts, used = [], []
    first_guideline_id, first_section_id = "", ""
    for r in chosen:
        txt = (r.get("section_text", "") or "").strip()
        if txt:
            parts.append(txt)
            sid = str(r.get("section_id", "")).strip()
            used.append(sid)
            if not first_section_id:
                first_guideline_id = str(r.get("guideline_id", "")).strip()
                first_section_id = sid
    st = "\n\n".join(parts).strip() or source_text
    return {
        "source_text": st,
        "section_ids_used": ",".join([u for u in used if u]),
        "retrieved_guideline_id": first_guideline_id,
        "retrieved_section_id": first_section_id,
        "similarity_score": float(top_sim),
        "source_mode_note": (
            f"sections_prob80(p={SECTIONS_CUM_PROB},max_k={TOPK_SECTIONS})"
            + (f"|scope_guideline={gid_filter}" if SECTIONS_RETRIEVAL_FILTER_GUIDELINE and gid_filter else "")
        ),
        "entropy_nats": float(ent_nats),
        "entropy_bits": float(ent_nats / math.log(2)) if ent_nats else 0.0,
    }


# ---------------------------------------------------------------------------
# Baseline: matched section as answer (no LLM)
# ---------------------------------------------------------------------------

def answer_with_baseline_section(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    source_mode: str = SOURCE_MODE,
    embed_model: Optional[str] = None,
    section_embed_text_fn: Optional[Callable[[Dict[str, str]], str]] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Return the matched section(s) as the answer with no LLM call.
    Always uses sections_prob80 so embeddings determine the result."""
    sel_src = _select_source_text(
        user_question, guideline_id, source_text, loaded_rows, section_emb_cache,
        "sections_prob80", embed_model, section_embed_text_fn=section_embed_text_fn,
        retrieval_override=retrieval_override,
    )
    return {
        "answer": (sel_src.get("source_text") or "").strip(),
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "retrieved_guideline_id": sel_src.get("retrieved_guideline_id", ""),
        "retrieved_section_id": sel_src.get("retrieved_section_id", ""),
        "similarity_score": sel_src.get("similarity_score", 0.0),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
    }


# ---------------------------------------------------------------------------
# Method 1: line numbers
# ---------------------------------------------------------------------------

LINE_SYSTEM = "You answer by selecting relevant line numbers. Return ONLY line numbers at the end."

# LINE_NUMBERS_INCLUDE_GOAL controls whether a GOAL block is injected into the line-numbers
# prompt, and optionally which variant to use.  Accepted values:
#   "max" or "1" or "true"  (default) — include GOAL, prefer inclusivity (MAXIMUM / INCLUDE).
#   "min"                              — include GOAL, prefer precision   (MINIMUM / OMIT).
#   "0"  or "false" or "no"           — omit GOAL block entirely.
#
# LINE_NUMBERS_GOAL_VARIANT can additionally override the variant when INCLUDE_GOAL is "1":
#   "max" (default) or "min"
_LINE_NUMBERS_INCLUDE_GOAL_RAW: str = os.getenv("LINE_NUMBERS_INCLUDE_GOAL", "max").strip().lower()
LINE_NUMBERS_INCLUDE_GOAL: bool = _LINE_NUMBERS_INCLUDE_GOAL_RAW not in {"0", "false", "no"}
# If the user passed "min" / "max" directly to INCLUDE_GOAL, honour it as the variant too.
LINE_NUMBERS_GOAL_VARIANT: str = (
    _LINE_NUMBERS_INCLUDE_GOAL_RAW
    if _LINE_NUMBERS_INCLUDE_GOAL_RAW in {"min", "max"}
    else os.getenv("LINE_NUMBERS_GOAL_VARIANT", "max").strip().lower()
)

_LINE_NUMBERS_GOAL_MAX = (
    "\nGOAL:\n"
    "- Select the MAXIMUM number of guideline lines that are relevant to answering the question.\n"
    "- When unsure whether a line is relevant, INCLUDE it rather than omit it.\n"
)
_LINE_NUMBERS_GOAL_MIN = (
    "\nGOAL:\n"
    "- Select the MINIMUM number of guideline lines needed to fully answer the question.\n"
    "- When unsure whether a line is relevant, OMIT it rather than include it.\n"
)

PRUNE_SYSTEM = (
    "You are a strict clinical safety editor.\n"
    "Inputs: (a) the user's question and (b) a set of guideline lines that were already selected as relevant.\n"
    "Task: Output ONLY the line numbers that should be EXCLUDED because they are unnecessary/redundant, "
    "WHILE preserving safety-critical and clinically required information.\n\n"
    "Safety rules:\n"
    " - NEVER exclude lines that contain red flags, escalation/urgent referral, contraindications, interactions, "
    "   monitoring requirements, safety-netting, dosing thresholds, or MUST/DO NOT statements.\n"
    " - Prefer keeping more rather than less if uncertain.\n"
    " - If nothing should be excluded, output an EMPTY string.\n\n"
    "Output format:\n"
    " - Return ONLY line numbers (comma-separated or ranges like 12-18).\n"
    " - Do NOT include any other text."
)


def answer_with_line_numbers(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    embed_model: Optional[str] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sel_src = _select_source_text(
        user_question, guideline_id, source_text, loaded_rows, section_emb_cache,
        embed_model=embed_model, retrieval_override=retrieval_override,
    )
    source_text = _clean_source_lines(sel_src["source_text"])
    main_m = main_model or CHAT_MODEL
    numbered = add_line_numbers(source_text)
    if not LINE_NUMBERS_INCLUDE_GOAL:
        _goal_block = ""
    elif LINE_NUMBERS_GOAL_VARIANT == "min":
        _goal_block = _LINE_NUMBERS_GOAL_MIN
    else:
        _goal_block = _LINE_NUMBERS_GOAL_MAX
    prompt = f"""You will answer the user's question by selecting the most relevant lines from the guideline.
{_goal_block}
GUIDELINE (with line numbers):
---
{numbered}
---

User question:
'{user_question}'

Instructions:
- At the VERY END of your response, output ONLY line numbers (comma-separated or ranges like 12-18).
- Do NOT include any other text after the final line numbers.
"""
    raw = chat(LINE_SYSTEM, prompt, model=main_m, temperature=GPT_TEMPERATURE)
    pred_line_nums = parse_int_list(raw)
    answer_text = pick_lines_by_numbers(source_text, pred_line_nums) or ""
    return {
        "answer": answer_text,
        "pred_line_numbers": pred_line_nums,
        "line_raw": raw.strip(),
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
        "source_text_used": source_text,
    }


# ---------------------------------------------------------------------------
# Method 2: copy and filter
# ---------------------------------------------------------------------------

COPY_SYSTEM = "You must copy relevant lines verbatim. Return JSON only."

COPY2_FILTER_AGENT_SYSTEM = (
    "You are Agent 3. Choose the smallest ordered subset of phrases that still allows a complete and accurate answer to the question. "
    "Prioritise safety-critical content (red flags, contraindications, escalation/urgent referral, monitoring, safety-netting). "
    "Hard rules: You may ONLY select phrases from the provided list (verbatim). Preserve original order. "
    "Return STRICT JSON only: {\"subset\":[\"phrase\", ...]}. You MUST select AT LEAST 1 phrase."
)


def _split_phrases_for_filter(text: str) -> List[str]:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if len(lines) >= 2:
        return lines
    return _split_sentences(text)


def _method2_filter_agent(
    user_question: str,
    phrases: List[str],
    auxiliary_model: Optional[str] = None,
) -> Tuple[List[str], str]:
    aux = auxiliary_model or CHAT_MODEL
    schema = '{"subset":["phrase", ":::"]}'
    prompt = f"""User question:
'{user_question}'

Candidate phrases (verbatim; select from these only, preserve order):
{json.dumps(phrases, ensure_ascii=False, indent=2)}

Return JSON only with key "subset". Schema: {schema}
"""
    raw = chat(COPY2_FILTER_AGENT_SYSTEM, prompt, model=aux, temperature=GPT_TEMPERATURE)
    obj = first_json_block(raw) or {}
    subset = obj.get("subset", [])
    if not isinstance(subset, list):
        subset = []
    subset = [str(x).strip() for x in subset if str(x).strip()]
    if not subset:
        subset = phrases[:1] if phrases else []
    return subset, raw.strip()


def answer_with_copy_and_filter(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    use_filter_agent3: Optional[bool] = None,
    embed_model: Optional[str] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
    verbatim_fuzzy_match: Optional[bool] = None,
) -> Dict[str, Any]:
    sel_src = _select_source_text(
        user_question, guideline_id, source_text, loaded_rows, section_emb_cache,
        embed_model=embed_model, retrieval_override=retrieval_override,
    )
    source_text = sel_src["source_text"]
    vf = _verbatim_fuzzy_enabled(verbatim_fuzzy_match)
    main_m = main_model or CHAT_MODEL
    aux = auxiliary_model or CHAT_MODEL
    sents = _split_sentences(source_text)
    sent_list = "\n".join([f"- {s}" for s in sents])
    schema = '{"copied":"verbatim lines copied from the provided text"}'
    prompt = f"""Copy the most relevant lines from the text to answer the user's question.

GUIDELINE (with line numbers):
---
{sent_list}
---

User question:
'{user_question}'

Rules:
- Copy ONLY from the provided TEXT.
- Copy verbatim (exact wording).
- Prefer the minimum set of lines that fully answers the question.
- Return JSON only with key "copied".
Schema: {schema}
"""
    raw2 = chat(COPY_SYSTEM, prompt, model=main_m, temperature=GPT_TEMPERATURE)
    obj = first_json_block(raw2) or {}
    val = obj.get("copied", "")
    if isinstance(val, list):
        copied_raw = "\n".join(str(v).strip() for v in val if str(v).strip())
    else:
        copied_raw = str(val).strip()
    if not copied_raw and raw2.strip():
        # JSON parsing failed – use raw LLM output and let verbatim matching fix it
        copied_raw = re.sub(r"```(?:json)?|```", "", raw2, flags=re.IGNORECASE).strip()
    copied_v = copied_raw
    if copied_v and not is_verbatim(copied_v, source_text):
        if vf:
            m = match_llm_text_to_verbatim_span(copied_v, source_text, snap_sentences=True)
            copied_v = m.span
        else:
            copied_v = ""
    agent3_raw = ""
    agent3_subset_verbatim = ""
    final_answer = copied_v
    use_a3 = use_filter_agent3 if use_filter_agent3 is not None else USE_FILTER_AGENT3
    agent3_model = COPY2_AGENT3_MODEL or aux
    if use_a3 and copied_v:
        phrases = _split_phrases_for_filter(copied_v)
        subset, agent3_raw = _method2_filter_agent(user_question, phrases, auxiliary_model=agent3_model)
        subset_v = [p for p in subset if is_verbatim(p, source_text)]
        if not subset_v:
            if vf:
                m = match_llm_text_to_verbatim_span(copied_v, source_text, snap_sentences=True)
                fallback = m.span
                subset_v = [fallback] if fallback else (phrases[:1] if phrases else [])
            else:
                if copied_v and is_verbatim(copied_v, source_text):
                    subset_v = [copied_v]
        agent3_subset_verbatim = "\n".join([p for p in subset_v if p]).strip()
        final_answer = agent3_subset_verbatim
    return {
        "answer": final_answer,
        "agent2_raw": raw2.strip(),
        "agent2_subset_verbatim": copied_v,
        "agent3_raw": agent3_raw,
        "agent3_subset_verbatim": agent3_subset_verbatim,
        "used_agent3": bool(use_a3),
        "agent3_input": None,
        "agent3_model": agent3_model if (use_a3 and copied_v) else None,
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
    }


# ---------------------------------------------------------------------------
# Method 3: multiagent
# ---------------------------------------------------------------------------

AGENT1_SYSTEM = (
    "You are Agent 1, a junior doctor answering from training and memory of guidelines, "
    "aware of your limited experience. Provide your best approximate answer WITHOUT reading "
    "any external documents. Be concise and clinic-facing.\n\n"
    "Crucially, extract and state ACTIONABLE, PRECISE details whenever you remember them "
    "(e.g., concrete thresholds, doses, durations, monitoring steps). If unsure, say so "
    "briefly and offer a practical next action."
)

AGENT2_SYSTEM = (
    "You are Agent 2.\n"
    "Inputs: (a) the user's question, (b) the GUIDELINE text, and (c) Agent1's draft answer (for comparison ONLY).\n"
    "Task: Select the MAXIMUM ordered subset of FULL SENTENCES copied VERBATIM from the GUIDELINE that either\n"
    "  • SUPPORT Agent1,\n"
    "  • FINE-GRAIN Agent1 (adds SPECIFIC, ACTIONABLE detail), or\n"
    "  • CONTRADICT/CORRECT Agent1.\n"
    "Hard rules:\n"
    "  - Copy ONLY from the provided GUIDELINE sentences list; no paraphrasing, no partial sentences, no edits.\n"
    "  - NEVER include text from Agent1 in the output.\n"
    "  - Preserve the original order of selected GUIDELINE sentences.\n"
    "  - Return STRICT JSON only: {\"subset\":[\"sentence\", ...]}.\n"
    "  - You MUST select AT LEAST 1 sentence; if uncertain, include the sentence rather than omit it.\n"
    "Focus on extracting ACTIONABLE and PRECISE information."
)

AGENT2_SYSTEM_LINES = (
    "You are Agent 2.\n"
    "Inputs: (a) the user's question, (b) the GUIDELINE with line numbers, and (c) Agent1's draft answer (for comparison ONLY).\n"
    "Task: Select the MAXIMUM set of guideline line numbers that either\n"
    "  • SUPPORT Agent1,\n"
    "  • FINE-GRAIN Agent1 (adds SPECIFIC, ACTIONABLE detail), or\n"
    "  • CONTRADICT/CORRECT Agent1.\n"
    "Hard rules:\n"
    "  - Select ONLY line numbers that appear in the provided GUIDELINE; do not invent lines.\n"
    "  - NEVER select lines that contain only text from Agent1.\n"
    "  - At the VERY END of your response, output ONLY the selected line numbers (comma-separated or ranges like 4-7).\n"
    "  - Do NOT include any other text after the final line numbers.\n"
    "  - You MUST select AT LEAST 1 line; if uncertain, include the line rather than omit it.\n"
    "Focus on extracting ACTIONABLE and PRECISE information."
)

# MULTI_AGENT2_MODE: "copy" (default) — Agent 2 copies verbatim sentences and returns JSON {"subset":[...]}.
#                   "lines"           — Agent 2 selects line numbers; text is extracted from the numbered guideline.
MULTI_AGENT2_MODE: str = os.getenv("MULTI_AGENT2_MODE", "copy").strip().lower() or "copy"

AGENT3_SYSTEM = (
    "You are Agent 3, a strict clinical safety editor.\n"
    "Inputs: (a) the user's question and (b) a list of verbatim GUIDELINE sentences.\n"
    "Task: Return the SAFEST subset of sentences that answers the question while minimizing risk.\n"
    "Safety priorities:\n"
    " 1) Include safety-netting, red flags, contraindications, escalation/urgent referral criteria.\n"
    " 2) Prefer more conservative guidance when multiple options exist.\n"
    " 3) Avoid omissions that could cause harm; when in doubt, KEEP the sentence.\n"
    "Hard rules:\n"
    " - You may ONLY return sentences that appear in the provided list (verbatim).\n"
    " - Preserve original order.\n"
    " - Return STRICT JSON only: {\"subset\":[\"sentence\", ...]}.\n"
    " - You MUST keep AT LEAST 1 sentence.\n"
)


# ---------------------------------------------------------------------------
# Method 4: structured_minimal (minimal sufficient set + safety tagging)
# ---------------------------------------------------------------------------

STRUCT_MIN_SYSTEM = (
    "You are a senior clinician extracting the MINIMAL SAFE set of sentences from a guideline.\n\n"
    "Task:\n"
    "- Select the SMALLEST ordered subset of FULL SENTENCES that:\n"
    "  • directly answer the user's question\n"
    "  • include any safety-critical information\n\n"
    "For each selected sentence, assign ONE reason label:\n"
    "  - answers_question\n"
    "  - adds_required_detail\n"
    "  - safety_critical\n\n"
    "Rules:\n"
    " - Copy ONLY from the provided GUIDELINE sentences list.\n"
    " - Use FULL sentences only.\n"
    " - Preserve original order.\n"
    " - Do NOT paraphrase.\n"
    " - Prefer minimality: removing any selected sentence should make the answer worse.\n"
    " - Return STRICT JSON only.\n"
)

# Keywords suggesting treatment/intervention; if present, we try to ensure at least one safety_critical sentence.
_TREATMENT_KEYWORDS = ("treat", "dose", "management", "therapy", "medication", "prescribe", "give", "administer")
_SAFETY_KEYWORDS = ("do not", "contraindication", "monitor", "caution", "avoid", "red flag", "escalat", "refer")


def answer_with_structured_minimal(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    embed_model: Optional[str] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
    verbatim_fuzzy_match: Optional[bool] = None,
) -> Dict[str, Any]:
    sel_src = _select_source_text(
        user_question, guideline_id, source_text, loaded_rows, section_emb_cache,
        embed_model=embed_model, retrieval_override=retrieval_override,
    )
    source_text = sel_src["source_text"]
    vf = _verbatim_fuzzy_enabled(verbatim_fuzzy_match)
    main_m = main_model or CHAT_MODEL

    sents = _split_sentences(source_text)
    sent_list = "\n".join([f"- {s}" for s in sents])

    schema = (
        '{"sentences": ['
        '{"text": "full sentence copied verbatim", '
        '"reason": "answers_question | adds_required_detail | safety_critical"}'
        "]}"
    )

    prompt = f"""User question:
'{user_question}'

GUIDELINE sentences (copy ONLY from these):
{sent_list}

Return JSON only with this schema:
{schema}
"""

    raw = chat(STRUCT_MIN_SYSTEM, prompt, model=main_m, temperature=GPT_TEMPERATURE)
    obj = first_json_block(raw) or {}

    entries = obj.get("sentences", [])
    if not isinstance(entries, list):
        entries = []

    selected = []
    tags = []
    for e in entries:
        text = str(e.get("text", "")).strip()
        reason = str(e.get("reason", "")).strip()
        if text and is_verbatim(text, source_text):
            selected.append(text)
            tags.append(reason)

    # Fallback when nothing verbatim: optional fuzzy alignment to guideline text (env/param).
    if not selected and vf:
        m = match_llm_text_to_verbatim_span(
            user_question, source_text, snap_sentences=True
        )
        if m and getattr(m, "span", ""):
            selected = [m.span]
            tags = ["answers_question"]

    # Optional: if question involves treatment/intervention and no sentence tagged safety_critical,
    # try to include at least one safety-related sentence from the guideline.
    question_lower = (user_question or "").lower()
    has_treatment = any(w in question_lower for w in _TREATMENT_KEYWORDS)
    has_safety_tag = any(
        t and "safety" in t.lower() for t in tags
    )
    if has_treatment and not has_safety_tag and selected:
        for sent in _split_sentences(source_text):
            if not sent or not is_verbatim(sent, source_text):
                continue
            if any(sk in sent.lower() for sk in _SAFETY_KEYWORDS):
                if sent not in selected:
                    selected.append(sent)
                    tags.append("safety_critical")
                break

    final_answer = "\n".join(selected).strip()

    return {
        "answer": final_answer,
        "structured_raw": raw.strip(),
        "structured_tags": json.dumps(tags, ensure_ascii=False),
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
    }


def _subset_strings_from_agent3_json_obj(obj: Any) -> List[str]:
    """
    Agent 3 JSON may use ``{"items": [{"subset": [...]}, ...]}`` or legacy ``{"subset": [...]}``.
    Collect all non-empty stripped strings from every ``items[].subset`` list in order; if ``items``
    is absent or yields no strings, use top-level ``subset`` (list or scalar).
    """
    if not isinstance(obj, dict):
        return []
    out: List[str] = []
    items = obj.get("items")
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            sub = it.get("subset")
            if isinstance(sub, list):
                for x in sub:
                    t = str(x).strip()
                    if t:
                        out.append(t)
            elif sub is not None:
                t = str(sub).strip()
                if t:
                    out.append(t)
        if out:
            return out
    sub = obj.get("subset")
    if isinstance(sub, list):
        return [str(x) for x in sub]
    if sub is not None:
        return [str(sub)]
    return []


def answer_with_multiagent(
    user_question: str,
    guideline_id: str,
    source_text: str,
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    source_mode: str = SOURCE_MODE,
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    use_agent3: Optional[bool] = None,
    embed_model: Optional[str] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
    verbatim_fuzzy_match: Optional[bool] = None,
) -> Dict[str, Any]:
    main_m = main_model or CHAT_MODEL
    aux = auxiliary_model or CHAT_MODEL
    sel_src = _select_source_text(
        user_question, guideline_id, source_text, loaded_rows, section_emb_cache,
        source_mode, embed_model, retrieval_override=retrieval_override,
    )
    source_text = sel_src["source_text"]
    vf = _verbatim_fuzzy_enabled(verbatim_fuzzy_match)
    agent1 = chat(AGENT1_SYSTEM, f"User question:\n{user_question}", model=aux, temperature=GPT_TEMPERATURE).strip()
    agent2_mode = MULTI_AGENT2_MODE

    if agent2_mode == "lines":
        # Line-number variant: pass numbered guideline; parse line numbers from response.
        numbered = add_line_numbers(_clean_source_lines(source_text))
        agent2_prompt = f"""User question:
'{user_question}'

Agent1 draft (for comparison ONLY — do NOT select lines that only echo it):
'{agent1}'

GUIDELINE (with line numbers):
---
{numbered}
---

At the VERY END of your response output ONLY the selected line numbers (comma-separated or ranges like 4-7).
"""
        raw2 = chat(AGENT2_SYSTEM_LINES, agent2_prompt, model=main_m, temperature=GPT_TEMPERATURE)
        pred_line_nums = parse_int_list(raw2)
        extracted = pick_lines_by_numbers(_clean_source_lines(source_text), pred_line_nums) or ""
        # Split extracted lines into individual sentences/lines for Agent 3 compatibility.
        subset_v = [ln.strip() for ln in extracted.splitlines() if ln.strip()]
    else:
        # Default copy-verbatim variant.
        sents = _split_sentences(source_text)
        sent_list = "\n".join([f"- {s}" for s in sents])
        agent2_prompt = f"""User question:
'{user_question}'

Agent1 draft (do NOT copy from it):
'{agent1}'

GUIDELINE sentences (copy ONLY from these):
{sent_list}
"""
        raw2 = chat(AGENT2_SYSTEM, agent2_prompt, model=main_m, temperature=GPT_TEMPERATURE)
        obj2 = first_json_block(raw2) or {}
        subset = obj2.get("subset", [])
        if not isinstance(subset, list):
            subset = []
        subset_raw = [str(s).strip() for s in subset if str(s).strip()]
        subset_v = []
        for s in subset_raw:
            if not s:
                continue
            if is_verbatim(s, source_text):
                subset_v.append(s)
            elif vf:
                m = match_llm_text_to_verbatim_span(s, source_text, snap_sentences=True)
                if m and getattr(m, "span", ""):
                    subset_v.append(m.span)
    raw3 = ""
    subset3_v = subset_v
    used_agent3 = False
    use_a3 = use_agent3 if use_agent3 is not None else MULTI_USE_AGENT3
    agent3_model = MULTI_AGENT3_MODEL or aux
    if use_a3:
        used_agent3 = True
        agent3_prompt = f"""User question:
'{user_question}'

Candidate guideline sentences (verbatim):
{json.dumps(subset_v, ensure_ascii=False, indent=2)}
"""
        raw3 = chat(AGENT3_SYSTEM, agent3_prompt, model=agent3_model, temperature=GPT_TEMPERATURE)
        obj3 = first_json_block(raw3) or {}
        subset3 = _subset_strings_from_agent3_json_obj(obj3)
        if (
            not subset3
            and isinstance(obj3, dict)
            and "items" not in obj3
            and "subset" in obj3
            and obj3.get("subset") is not None
            and not isinstance(obj3.get("subset"), list)
        ):
            subset3 = list(subset_v)
        subset3_raw = [str(s).strip() for s in subset3 if str(s).strip()]
        subset3_v = []
        for s in subset3_raw:
            if not s:
                continue
            if is_verbatim(s, source_text):
                subset3_v.append(s)
            elif vf:
                m = match_llm_text_to_verbatim_span(s, source_text, snap_sentences=True)
                if m and getattr(m, "span", ""):
                    subset3_v.append(m.span)
        if not subset3_v:
            subset3_v = subset_v[:1] if subset_v else []
    final_answer = "\n".join(subset3_v).strip()
    return {
        "answer": final_answer,
        "agent1": agent1,
        "agent2_raw": raw2.strip(),
        "agent2_mode": agent2_mode,
        "agent2_subset_verbatim": "\n".join(subset_v).strip(),
        "agent3_raw": raw3.strip(),
        "agent3_subset_verbatim": "\n".join(subset3_v).strip() if used_agent3 else "",
        "used_agent3": used_agent3,
        "agent3_input": None,
        "agent3_model": agent3_model if used_agent3 else None,
        "section_ids_used": sel_src.get("section_ids_used", ""),
        "source_mode_note": sel_src.get("source_mode_note", ""),
        "entropy_nats": sel_src.get("entropy_nats", 0.0),
        "entropy_bits": sel_src.get("entropy_bits", 0.0),
    }


# ---------------------------------------------------------------------------
# Unified entrypoint
# ---------------------------------------------------------------------------

def _base_qna_result(
    gid: str,
    topic_rationale: str,
    answer: str,
    method_label: str,
    out: Dict[str, Any],
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    embed_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Common result fields for all QNA methods."""
    mm = main_model if main_model is not None else CHAT_MODEL
    aux = auxiliary_model if auxiliary_model is not None else CHAT_MODEL
    return {
        "guideline_id": gid,
        "topic_rationale": topic_rationale,
        "answer": answer,
        "method": method_label,
        "main_model": mm,
        "auxiliary_model": aux,
        "embed_model": embed_model or "",
        "section_ids_used": out.get("section_ids_used", ""),
        "retrieved_guideline_id": out.get("retrieved_guideline_id", ""),
        "retrieved_section_id": out.get("retrieved_section_id", ""),
        "similarity_score": out.get("similarity_score", 0.0),
        "source_mode_note": out.get("source_mode_note", ""),
        "entropy_nats": out.get("entropy_nats", 0.0),
        "entropy_bits": out.get("entropy_bits", 0.0),
    }


def answer_qna_prompted(
    user_question: str,
    guideline_index: Dict[str, str],
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    guideline_id: Optional[str] = None,
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    method_override: Optional[str] = None,
    use_filter_agent3: Optional[bool] = None,
    use_multi_agent3: Optional[bool] = None,
    embed_model: Optional[str] = None,
    section_tfidf_index: Optional[SectionTfidfIndex] = None,
    retrieval_override: Optional[Dict[str, Any]] = None,
    verbatim_fuzzy_match: Optional[bool] = None,
) -> Dict[str, Any]:
    available = topic_candidate_guideline_ids(guideline_index, loaded_rows)
    print(f"Topic-selection candidate guideline_ids ({TOPIC_SELECTION_ID_SOURCE}): {available}")
    if guideline_id:
        gid = guideline_id
        if gid not in guideline_index:
            raise ValueError(f"guideline_id '{gid}' not found in guideline index.")
        topic_rationale = "provided_by_caller"
    else:
        sel = select_guideline_topic(user_question, available)
        print(f"Selected guideline: {sel}")
        gid = sel["guideline_id"]
        topic_rationale = sel.get("rationale", "")
    gtext = guideline_index[gid]
    method = (method_override or QNA_METHOD or "").strip().lower()

    _etag = embed_model  # pass through to method_tag for per-embedding reporting
    _mtag_model = main_model or CHAT_MODEL  # LLM used for this run

    if method == "baseline_section":
        out = answer_with_baseline_section(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            embed_model=embed_model,
            section_embed_text_fn=row_embedding_text_baseline_section,
            retrieval_override=retrieval_override,
        )
        return _base_qna_result(
            gid, topic_rationale, str(out.get("answer", "")).strip(),
            method_tag("baseline_section", embed_model=_etag), out,
            main_model=main_model,
            auxiliary_model=auxiliary_model,
            embed_model=embed_model,
        )
    if method == "baseline_section_tfidf":
        if section_tfidf_index is None:
            raise ValueError("baseline_section_tfidf requires section_tfidf_index")
        out = answer_with_baseline_section_tfidf(
            user_question, gid, gtext, loaded_rows, section_tfidf_index,
        )
        return _base_qna_result(
            gid, topic_rationale, str(out.get("answer", "")).strip(),
            method_tag("baseline_section_tfidf", embed_model=None), out,
            main_model=main_model,
            auxiliary_model=auxiliary_model,
            embed_model="tfidf",
        )
    if method == "baseline_section_body":
        out = answer_with_baseline_section(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            embed_model=embed_model,
            section_embed_text_fn=row_embedding_text,
            retrieval_override=retrieval_override,
        )
        return _base_qna_result(
            gid, topic_rationale, str(out.get("answer", "")).strip(),
            method_tag("baseline_section_body", embed_model=_etag), out,
            main_model=main_model,
            auxiliary_model=auxiliary_model,
            embed_model=embed_model,
        )
    if method == "line_numbers":
        out1 = answer_with_line_numbers(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            main_model=main_model, auxiliary_model=auxiliary_model, embed_model=embed_model,
            retrieval_override=retrieval_override,
        )
        return {
            **_base_qna_result(
                gid, topic_rationale, out1.get("answer", ""),
                method_tag("line_numbers", embed_model=_etag, main_model=_mtag_model), out1,
                main_model=main_model,
                auxiliary_model=auxiliary_model,
                embed_model=embed_model,
            ),
            "pred_line_numbers": out1.get("pred_line_numbers", []),
            "line_raw": out1.get("line_raw", ""),
            "source_text_used": out1.get("source_text_used", ""),
        }
    if method == "copy_and_filter":
        out = answer_with_copy_and_filter(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            main_model=main_model, auxiliary_model=auxiliary_model,
            use_filter_agent3=use_filter_agent3, embed_model=embed_model,
            retrieval_override=retrieval_override,
            verbatim_fuzzy_match=verbatim_fuzzy_match,
        )
        return {
            **_base_qna_result(
                gid, topic_rationale, str(out.get("answer", "")).strip(),
                method_tag("copy_and_filter", embed_model=_etag, main_model=_mtag_model), out,
                main_model=main_model,
                auxiliary_model=auxiliary_model,
                embed_model=embed_model,
            ),
            "agent2_raw": out.get("agent2_raw", ""),
            "agent2_subset_verbatim": out.get("agent2_subset_verbatim", ""),
            "agent3_raw": out.get("agent3_raw", ""),
            "agent3_subset_verbatim": out.get("agent3_subset_verbatim", ""),
            "used_agent3": out.get("used_agent3", False),
            "agent3_input": out.get("agent3_input"),
            "agent3_model": out.get("agent3_model"),
        }
    if method == "multiagent":
        out = answer_with_multiagent(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            main_model=main_model, auxiliary_model=auxiliary_model,
            use_agent3=use_multi_agent3, embed_model=embed_model,
            retrieval_override=retrieval_override,
            verbatim_fuzzy_match=verbatim_fuzzy_match,
        )
        return {
            **_base_qna_result(
                gid, topic_rationale, str(out.get("answer", "")).strip(),
                method_tag("multiagent", embed_model=_etag, main_model=_mtag_model), out,
                main_model=main_model,
                auxiliary_model=auxiliary_model,
                embed_model=embed_model,
            ),
            "agent1": out.get("agent1", ""),
            "agent2_raw": out.get("agent2_raw", ""),
            "agent2_subset_verbatim": out.get("agent2_subset_verbatim", ""),
            "agent3_raw": out.get("agent3_raw", ""),
            "agent3_subset_verbatim": out.get("agent3_subset_verbatim", ""),
            "used_agent3": out.get("used_agent3", False),
            "agent3_input": out.get("agent3_input"),
            "agent3_model": out.get("agent3_model"),
        }
    if method == "structured_minimal":
        out = answer_with_structured_minimal(
            user_question, gid, gtext, loaded_rows, section_emb_cache,
            main_model=main_model, auxiliary_model=auxiliary_model, embed_model=embed_model,
            retrieval_override=retrieval_override,
            verbatim_fuzzy_match=verbatim_fuzzy_match,
        )
        return {
            **_base_qna_result(
                gid, topic_rationale, str(out.get("answer", "")).strip(),
                method_tag("structured_minimal", embed_model=_etag, main_model=_mtag_model), out,
                main_model=main_model,
                auxiliary_model=auxiliary_model,
                embed_model=embed_model,
            ),
            "structured_raw": out.get("structured_raw", ""),
            "structured_tags": out.get("structured_tags", ""),
        }
    raise ValueError(f"Unknown QNA_METHOD: {method!r}")


# ---------------------------------------------------------------------------
# Evaluation helpers (word-bag P/R/F1, biomedical NER entity overlap)
# ---------------------------------------------------------------------------

_WORD_NON_ALNUM_EVAL = re.compile(r"[^a-zA-Z0-9\s]+")
_SPACE_EVAL = re.compile(r"\s+")
BIOMED_NER_SPACY_MODEL = os.getenv("BIOMED_NER_SPACY_MODEL", "en_core_sci_sm").strip() or "en_core_sci_sm"
NER_TEXT_MAX_CHARS = int(os.getenv("NER_TEXT_MAX_CHARS", "1000000"))
# NER backend selection:
#   NER_BACKEND=auto  (default) — try MedCAT first (if MEDCAT_MODEL_PATH is set), else spaCy
#   NER_BACKEND=medcat          — require MedCAT; disable NER if unavailable
#   NER_BACKEND=spacy           — always use spaCy (ignore MEDCAT_MODEL_PATH)
NER_BACKEND = os.getenv("NER_BACKEND", "auto").strip().lower() or "auto"
MEDCAT_MODEL_PATH = os.getenv("MEDCAT_MODEL_PATH", "").strip()
# Minimum MedCAT linking confidence to accept an entity (0.0–1.0).
# Default 0.1 is permissive — raise to 0.3–0.5 to reduce noise.
MEDCAT_MIN_ACC: float = float(os.getenv("MEDCAT_MIN_ACC", "0.1"))


def _eval_normalize_words(text: str) -> List[str]:
    t = _WORD_NON_ALNUM_EVAL.sub(" ", text or "")
    t = _SPACE_EVAL.sub(" ", t).strip().lower()
    return t.split() if t else []


def _word_bag_prf(ref: List[str], hyp: List[str]) -> Tuple[float, float, float]:
    """Multiset word overlap: precision, recall, F1."""
    cr: Counter = Counter(ref)
    ch: Counter = Counter(hyp)
    if not cr and not ch:
        return 1.0, 1.0, 1.0
    if not ch or not cr:
        return 0.0, 0.0, 0.0
    tp = sum(min(cr[w], ch[w]) for w in set(cr) | set(ch))
    prec = tp / sum(ch.values())
    rec = tp / sum(cr.values())
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _norm_entity_span(s: str) -> str:
    t = _WORD_NON_ALNUM_EVAL.sub(" ", s or "")
    t = _SPACE_EVAL.sub(" ", t).strip().lower()
    return t


def _entity_set_from_doc(doc: Any) -> Set[str]:
    """Extract normalised surface-form entity strings from a spaCy doc."""
    return {_norm_entity_span(e.text) for e in doc.ents if _norm_entity_span(e.text)}


def _ner_entity_prf(gold_ents: Set[str], ans_ents: Set[str]) -> Tuple[float, float, float]:
    if not gold_ents and not ans_ents:
        return 1.0, 1.0, 1.0
    if not gold_ents:
        return 0.0, 1.0, 0.0
    if not ans_ents:
        return 0.0, 0.0, 0.0
    tp = len(gold_ents & ans_ents)
    prec = tp / len(ans_ents)
    rec = tp / len(gold_ents)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------------------
# NER pipeline wrappers — uniform interface for spaCy and MedCAT backends
# ---------------------------------------------------------------------------

class _SpacyNerPipeline:
    """Wraps a spaCy nlp object; entities keyed by normalised surface form."""

    def __init__(self, nlp: Any) -> None:
        self._nlp = nlp
        self.backend = "spacy"

    def entity_sets_batch(self, texts: List[str], batch_size: int) -> List[Set[str]]:
        docs = list(self._nlp.pipe(texts, batch_size=batch_size))
        return [_entity_set_from_doc(d) for d in docs]


class _MedCatNerPipeline:
    """Wraps a MedCAT v2 CAT object.

    Entities are keyed by SNOMED/UMLS CUI so that surface-form synonyms
    (e.g. "MI" and "myocardial infarction") are counted as the same entity.
    Falls back to normalised ``source_value`` when no CUI is present.
    """

    def __init__(self, cat: Any) -> None:
        self._cat = cat
        self.backend = "medcat"

    @staticmethod
    def _ents_from_result(result: Any) -> Set[str]:
        """Extract a set of entity keys from one MedCAT annotation result.

        Uses CUI for concept-level matching when the CUI looks valid (C + ≥6 digits).
        Falls back to normalised ``source_value`` surface form when CUIs appear
        corrupted (e.g. short codes like 'C02' from broken v1→v2 conversions).
        """
        ents_dict = result.get("entities", {}) if isinstance(result, dict) else {}
        out: Set[str] = set()
        for ent in ents_dict.values():
            cui = str(ent.get("cui", "")).strip()
            # Accept UMLS-style CUIs (C0011849) and SNOMED-style pure-numeric CUIs (44054006).
            cui_valid = bool(re.match(r"^C\d{6,}$", cui) or re.match(r"^\d{6,}$", cui))
            if cui_valid:
                out.add(cui)
            else:
                # Short/corrupted CUI (e.g. 'C02') — fall back to normalised surface form.
                sv = _norm_entity_span(str(ent.get("source_value", "") or ""))
                if sv:
                    out.add(sv)
        return out

    def entity_sets_batch(self, texts: List[str], batch_size: int) -> List[Set[str]]:
        # Use get_entities (single-text) in a loop to guarantee the same
        # return format as the diagnose() sanity check.
        # get_entities_multi_texts exists but its return structure varies across
        # MedCAT versions; the single-text API is stable and confirmed to work.
        return [self._ents_from_result(self._cat.get_entities(t)) for t in texts]

    def diagnose(self) -> None:
        """Run a sample text and print extracted entities to stderr for verification."""
        sample = "The patient has type 2 diabetes mellitus and hypertension. Refer if HbA1c > 58 mmol/mol."
        try:
            result = self._cat.get_entities(sample)
        except Exception as exc:
            print(f"  [NER] MedCAT diagnose failed: {exc}", file=sys.stderr)
            return
        ents = result.get("entities", {}) if isinstance(result, dict) else {}
        print(f"  [NER] MedCAT sanity check — sample text: {len(ents)} entities found "
              f"(min_acc={MEDCAT_MIN_ACC})", file=sys.stderr)
        for i, ent in enumerate(ents.values()):
            cui = ent.get("cui", "?")
            name = ent.get("pretty_name") or ent.get("detected_name") or ent.get("source_value", "?")
            src = ent.get("source_value", "")
            acc = ent.get("acc", "?")
            print(f"    CUI={cui}  name={name!r}  src={src!r}  acc={acc}", file=sys.stderr)
            if i == 0:
                print(f"    (all keys: {list(ent.keys())})", file=sys.stderr)
            if i >= 4:
                print(f"    ... ({len(ents) - 5} more)", file=sys.stderr)
                break
        if ents:
            # Check for corrupted CUIs.
            bad_cuis = [str(e.get("cui", "")) for e in ents.values()
                        if not re.match(r"^C\d{6,}$", str(e.get("cui", "")))
                        and not re.match(r"^\d{6,}$", str(e.get("cui", "")))]
            if bad_cuis:
                print(f"  [NER] WARNING: {len(bad_cuis)}/{len(ents)} entities have invalid CUIs "
                      f"(e.g. {bad_cuis[0]!r}). This is a v1→v2 conversion artefact. "
                      "Falling back to surface-form (source_value) matching for those entities. "
                      "For proper CUI matching, use a native v2 SNOMED model.", file=sys.stderr)
        else:
            print(f"  [NER] WARNING: no entities found in sample (min_acc={MEDCAT_MIN_ACC}). "
                  "Model may have very limited vocabulary. Consider using NER_BACKEND=spacy instead.",
                  file=sys.stderr)


def _load_medcat_pipeline() -> Optional["_MedCatNerPipeline"]:
    """Load MedCAT v2 CAT from MEDCAT_MODEL_PATH. Returns None if unavailable."""
    if not MEDCAT_MODEL_PATH:
        return None
    try:
        from medcat.cat import CAT  # type: ignore
    except ImportError:
        print("  [NER] MedCAT not installed (pip install medcat). Falling back.", file=sys.stderr)
        return None
    try:
        cat = CAT.load_model_pack(MEDCAT_MODEL_PATH)
        # Lower the linking confidence threshold so more entities are accepted.
        # Works for both v1-converted and native v2 models.
        try:
            cat.config.linking.filters.min_acc = MEDCAT_MIN_ACC
        except Exception:
            try:
                cat.config.linking.min_acc = MEDCAT_MIN_ACC  # v1 config path
            except Exception:
                pass
        pipeline = _MedCatNerPipeline(cat)
        print(f"  [NER] MedCAT model loaded from {MEDCAT_MODEL_PATH!r}  min_acc={MEDCAT_MIN_ACC}", file=sys.stderr)
        pipeline.diagnose()
        return pipeline
    except Exception as exc:
        print(f"  [NER] MedCAT load failed ({exc}). Falling back.", file=sys.stderr)
        return None


def _load_spacy_pipeline() -> Optional["_SpacyNerPipeline"]:
    """Load spaCy biomedical NER pipeline. Returns None if unavailable."""
    try:
        import spacy  # type: ignore
    except ImportError:
        return None
    try:
        nlp = spacy.load(BIOMED_NER_SPACY_MODEL)
        return _SpacyNerPipeline(nlp)
    except OSError:
        return None


def _load_biomed_ner_nlp() -> Optional[Any]:
    """Return the best available NER pipeline wrapper, or None.

    Selection order (controlled by NER_BACKEND env var):
      auto   — try MedCAT (if MEDCAT_MODEL_PATH set), else spaCy
      medcat — MedCAT only
      spacy  — spaCy only
    """
    if NER_BACKEND == "spacy":
        return _load_spacy_pipeline()
    if NER_BACKEND == "medcat":
        return _load_medcat_pipeline()
    # auto: MedCAT if path is configured, else spaCy
    if MEDCAT_MODEL_PATH:
        pipeline = _load_medcat_pipeline()
        if pipeline is not None:
            return pipeline
    return _load_spacy_pipeline()


def _apply_ner_metrics_to_rows(
    rows: List[Dict[str, Any]], nlp: Any, *, max_chars: int, batch_size: int = 32
) -> None:
    """In-place: set ner_entity_* on rows with non-empty gold_answer.

    ``nlp`` is a ``_SpacyNerPipeline``, ``_MedCatNerPipeline``, or None.
    When None all NER scores are set to 0.
    """
    if nlp is None:
        for r in rows:
            r["ner_entity_precision"] = 0.0
            r["ner_entity_recall"] = 0.0
            r["ner_entity_f1"] = 0.0
        return
    texts: List[str] = []
    idxs: List[int] = []
    for i, r in enumerate(rows):
        g = (r.get("gold_answer") or "").strip()
        if not g:
            r["ner_entity_precision"] = 0.0
            r["ner_entity_recall"] = 0.0
            r["ner_entity_f1"] = 0.0
            continue
        a = (r.get("answer") or "").strip()
        idxs.append(i)
        texts.append(g[:max_chars])
        texts.append(a[:max_chars])
    if not texts:
        return
    ent_sets = nlp.entity_sets_batch(texts, batch_size)
    j = 0
    for k in range(0, len(ent_sets), 2):
        row_i = idxs[j]
        j += 1
        ge = ent_sets[k]
        ae = ent_sets[k + 1]
        p, rc, f1 = _ner_entity_prf(ge, ae)
        rows[row_i]["ner_entity_precision"] = p
        rows[row_i]["ner_entity_recall"] = rc
        rows[row_i]["ner_entity_f1"] = f1


def _infer_answer_source_model(out: Dict[str, Any]) -> str:
    """Model that produced the final answer (retrieval, Agent 3, or main LLM)."""
    m0 = str(out.get("method", "")).strip().lower()
    base_method = m0.split("|", 1)[0].strip()
    if base_method.startswith("baseline_section"):
        em = str(out.get("embed_model", "")).strip()
        return f"retrieval:{em}" if em else "retrieval"
    if out.get("used_agent3"):
        am = out.get("agent3_model")
        if am is not None and str(am).strip():
            return str(am).strip()
    mm = out.get("main_model")
    if mm is not None and str(mm).strip():
        return str(mm).strip()
    return CHAT_MODEL


def _make_eval_row(
    out: Dict[str, Any],
    topic: str,
    user_q: str,
    gold: str,
    ans: str,
    gid: str,
    sb: float,
    rl: float,
    pred_lines: List[int],
    word_precision: float,
    word_recall: float,
    word_f1: float,
    ner_entity_precision: float,
    ner_entity_recall: float,
    ner_entity_f1: float,
) -> Dict[str, Any]:
    """Build one evaluation row from model output and computed metrics (main score columns)."""
    return {
        "method": str(out.get("method", "")).strip(),
        "main_model": str(out.get("main_model", "") or "").strip(),
        "auxiliary_model": str(out.get("auxiliary_model", "") or "").strip(),
        "embed_model": str(out.get("embed_model", "") or "").strip(),
        "answer_source_model": _infer_answer_source_model(out),
        "topic": topic,
        "question_new": user_q,
        "guideline_id": gid,
        "topic_rationale": out.get("topic_rationale", ""),
        "answer": ans,
        "gold_answer": gold,
        "sacrebleu": sb,
        "rougeL_f": rl,
        "word_precision": word_precision,
        "word_recall": word_recall,
        "word_f1": word_f1,
        "ner_entity_precision": ner_entity_precision,
        "ner_entity_recall": ner_entity_recall,
        "ner_entity_f1": ner_entity_f1,
        "pred_line_numbers": json.dumps(pred_lines, ensure_ascii=False),
        "line_raw": str(out.get("line_raw") or ""),
        "gold_line_numbers": json.dumps(out.get("gold_line_numbers", []), ensure_ascii=False),
        "section_ids_used": out.get("section_ids_used", ""),
        "retrieved_guideline_id": out.get("retrieved_guideline_id", ""),
        "retrieved_section_id": out.get("retrieved_section_id", ""),
        "similarity_score": out.get("similarity_score", 0.0),
        "answer_word_len": _word_count(ans),
        "agent1": out.get("agent1", ""),
        "agent2_raw": out.get("agent2_raw", ""),
        "agent2_subset_verbatim": out.get("agent2_subset_verbatim", ""),
        "agent3_raw": out.get("agent3_raw", ""),
        "agent3_subset_verbatim": out.get("agent3_subset_verbatim", ""),
        "structured_raw": out.get("structured_raw", ""),
        "structured_tags": out.get("structured_tags", ""),
    }


# ---------------------------------------------------------------------------
# Run evaluation (main loop) and export
# ---------------------------------------------------------------------------

# CSV column sets for evaluation reports
HEADERS_FULL = [
    "method", "main_model", "auxiliary_model", "embed_model", "answer_source_model",
    "topic", "question_new", "guideline_id", "topic_rationale",
    "answer", "gold_answer",
    "sacrebleu", "rougeL_f",
    "word_precision", "word_recall", "word_f1",
    "ner_entity_precision", "ner_entity_recall", "ner_entity_f1",
    "pred_line_numbers",
    "line_raw",
    "gold_line_numbers",
    "section_ids_used", "retrieved_guideline_id", "retrieved_section_id", "similarity_score",
    "answer_word_len",
    "agent1", "agent2_raw", "agent2_subset_verbatim", "agent3_raw", "agent3_subset_verbatim",
    "structured_raw", "structured_tags",
]
HEADERS_SCORES = [
    "method", "main_model", "auxiliary_model", "embed_model", "answer_source_model",
    "topic", "question_new", "guideline_id",
    "sacrebleu", "rougeL_f",
    "word_precision", "word_recall", "word_f1",
    "ner_entity_precision", "ner_entity_recall", "ner_entity_f1",
    "answer_word_len",
]


def _format_dry_run_transcript() -> str:
    """Format recorded :func:`chat` calls (system, user, raw response) for logging."""
    lines: List[str] = []
    for c in DRY_RUN_CHAT_LOG:
        lines.append(
            f"\n--- chat call {c.get('call_index', '?')} | model={c.get('model', '')!r} ---\n"
        )
        lines.append("<<<SYSTEM>>>\n")
        lines.append(str(c.get("system", "")))
        lines.append("\n<<<USER>>>\n")
        lines.append(str(c.get("user", "")))
        lines.append("\n<<<RESPONSE_RAW>>>\n")
        lines.append(str(c.get("response_raw", "")))
        lines.append("\n")
    return "".join(lines)


def _report_key(
    method_override: Optional[str],
    use_filter_agent3: Optional[bool],
    use_multi_agent3: Optional[bool],
    fallback: str = "unknown",
    embed_model: Optional[str] = None,
    main_model: Optional[str] = None,
) -> str:
    """Safe filesystem key for this method run; includes embed_model and main_model when set."""
    base = (method_override or fallback).strip().lower()
    if base == "copy_and_filter" and use_filter_agent3 is not None:
        report_key = f"{base}_agent3_{str(use_filter_agent3).lower()}"
    elif base == "multiagent" and use_multi_agent3 is not None:
        # __rue = Agent 3 on, __alse = off (distinct from generic true/false tokens)
        a3 = "rue" if use_multi_agent3 else "alse"
        report_key = f"{base}_agent3__{a3}"
    else:
        report_key = base
    key = re.sub(r"[^a-z0-9_.-]+", "_", report_key).lower() or "unknown"
    if main_model:
        model_safe = re.sub(r"[^a-z0-9_.-]+", "_", main_model.lower()).strip("_")
        if model_safe:
            key = f"{key}_{model_safe}"
    if embed_model:
        embed_safe = re.sub(r"[^a-z0-9_.-]+", "_", embed_model.lower()).strip("_")
        if embed_safe:
            key = f"{key}_{embed_safe}"
    return key


def _mean_over_rows(key: str, from_rows: List[Dict[str, Any]]) -> float:
    """Average numeric values for key across rows (skips non-numeric/empty)."""
    vals = []
    for r in from_rows:
        v = r.get(key)
        if isinstance(v, (int, float)):
            vals.append(float(v))
        elif v != "" and str(v).strip():
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                pass
    return sum(vals) / len(vals) if vals else 0.0


def _mean_answer_word_length(from_rows: List[Dict[str, Any]]) -> float:
    """Average word count of 'answer' column across rows."""
    vals = [len((r.get("answer") or "").split()) for r in from_rows]
    return sum(vals) / len(vals) if vals else 0.0


def _word_count(text: str) -> int:
    return len((text or "").split())


def _write_evaluation_reports(
    out_dir: Path,
    safe_key: str,
    rows: List[Dict[str, Any]],
    embed_model: Optional[str] = None,
) -> None:
    """Write per-method QA/scores CSVs and append to summary CSVs. When embed_model is set, report per embedding type."""
    # Per-method QA and scores
    qa_path = out_dir / f"{safe_key}_qa.csv"
    with open(qa_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADERS_FULL)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADERS_FULL})
    print(f"Wrote {len(rows)} rows -> {qa_path} (all Q&A)")

    scores_path = out_dir / f"{safe_key}_scores.csv"
    with open(scores_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADERS_SCORES)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADERS_SCORES})
    print(f"Wrote {len(rows)} rows -> {scores_path} (scores)")

    rows_with_gold = [r for r in rows if (r.get("gold_answer") or "").strip()]

    # Averaged per method (safe_key includes embed_model when set, so baseline etc. are per embedding type)
    avg_row = {
        "method": safe_key,
        "n_examples": len(rows),
        "n_with_gold": len(rows_with_gold),
        "answer_word_len_mean": _mean_answer_word_length(rows),
        "sacrebleu_mean": _mean_over_rows("sacrebleu", rows_with_gold),
        "rougeL_f_mean": _mean_over_rows("rougeL_f", rows_with_gold),
        "word_precision_mean": _mean_over_rows("word_precision", rows_with_gold) if rows_with_gold else 0.0,
        "word_recall_mean": _mean_over_rows("word_recall", rows_with_gold) if rows_with_gold else 0.0,
        "word_f1_mean": _mean_over_rows("word_f1", rows_with_gold) if rows_with_gold else 0.0,
        "ner_entity_precision_mean": _mean_over_rows("ner_entity_precision", rows_with_gold) if rows_with_gold else 0.0,
        "ner_entity_recall_mean": _mean_over_rows("ner_entity_recall", rows_with_gold) if rows_with_gold else 0.0,
        "ner_entity_f1_mean": _mean_over_rows("ner_entity_f1", rows_with_gold) if rows_with_gold else 0.0,
    }
    avg_path = out_dir / "metrics_averaged_per_method.csv"
    file_exists = avg_path.exists()
    with open(avg_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(avg_row.keys()))
        if not file_exists:
            w.writeheader()
        w.writerow(avg_row)
    print(f"Appended 1 row -> {avg_path} (averaged metrics)")

    # Per-example all methods
    per_ex_headers = ["method"] + [k for k in HEADERS_SCORES if k != "method"]
    per_ex_path = out_dir / "metrics_per_example_all_methods.csv"
    per_ex_exists = per_ex_path.exists()
    with open(per_ex_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=per_ex_headers)
        if not per_ex_exists:
            w.writeheader()
        for r in rows:
            w.writerow({"method": safe_key, **{k: r.get(k, "") for k in HEADERS_SCORES if k != "method"}})
    print(f"Appended {len(rows)} rows -> {per_ex_path} (per-example scores)")

    # Per topic per method
    topic_avg_headers = [
        "method", "topic", "n_examples", "n_with_gold",
        "answer_word_len_mean",
        "sacrebleu_mean", "rougeL_f_mean",
        "word_precision_mean", "word_recall_mean", "word_f1_mean",
        "ner_entity_precision_mean", "ner_entity_recall_mean", "ner_entity_f1_mean",
    ]
    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_topic[str(r.get("topic", "")).strip() or "unknown"].append(r)
    topic_avg_path = out_dir / "metrics_averaged_per_topic_per_method.csv"
    topic_exists = topic_avg_path.exists()
    with open(topic_avg_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=topic_avg_headers)
        if not topic_exists:
            w.writeheader()
        for topic_name, topic_rows in sorted(by_topic.items()):
            tw_gold = [r for r in topic_rows if (r.get("gold_answer") or "").strip()]
            w.writerow({
                "method": safe_key,
                "topic": topic_name,
                "n_examples": len(topic_rows),
                "n_with_gold": len(tw_gold),
                "answer_word_len_mean": _mean_answer_word_length(topic_rows),
                "sacrebleu_mean": _mean_over_rows("sacrebleu", tw_gold),
                "rougeL_f_mean": _mean_over_rows("rougeL_f", tw_gold),
                "word_precision_mean": _mean_over_rows("word_precision", tw_gold) if tw_gold else 0.0,
                "word_recall_mean": _mean_over_rows("word_recall", tw_gold) if tw_gold else 0.0,
                "word_f1_mean": _mean_over_rows("word_f1", tw_gold) if tw_gold else 0.0,
                "ner_entity_precision_mean": _mean_over_rows("ner_entity_precision", tw_gold) if tw_gold else 0.0,
                "ner_entity_recall_mean": _mean_over_rows("ner_entity_recall", tw_gold) if tw_gold else 0.0,
                "ner_entity_f1_mean": _mean_over_rows("ner_entity_f1", tw_gold) if tw_gold else 0.0,
            })
    print(f"Appended {len(by_topic)} rows -> {topic_avg_path} (averaged per topic per method)")


def run_evaluation(
    qa_rows: List[Tuple[str, str, str]],
    guideline_index: Dict[str, str],
    loaded_rows: List[Dict[str, str]],
    section_emb_cache: Dict[str, List[float]],
    results_dir: Optional[str] = None,
    main_model: Optional[str] = None,
    auxiliary_model: Optional[str] = None,
    method_override: Optional[str] = None,
    use_filter_agent3: Optional[bool] = None,
    use_multi_agent3: Optional[bool] = None,
    embed_model: Optional[str] = None,
    verbose: bool = True,
    section_tfidf_index: Optional[SectionTfidfIndex] = None,
    topic_selection_every_n: Optional[int] = None,
    precomputed_records: Optional[List[Dict[str, Any]]] = None,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    if dry_run:
        _dry_run_chat_log_reset()
        qa_rows = qa_rows[:PIPELINE_DRY_RUN_N]
        if precomputed_records is not None:
            precomputed_records = precomputed_records[:PIPELINE_DRY_RUN_N]
        if not qa_rows:
            raise RuntimeError("PIPELINE dry run: no questions after slicing")

    try:
        import sacrebleu
        from rouge_score import rouge_scorer
    except ImportError as e:
        raise RuntimeError("Install sacrebleu and rouge-score: pip install sacrebleu rouge-score") from e

    _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    _ner_nlp = _load_biomed_ner_nlp()
    if _ner_nlp is None and verbose:
        print(
            "  (NER metrics disabled: no NER backend available. Options:\n"
            f"    spaCy:  install spacy + scispaCy model {BIOMED_NER_SPACY_MODEL!r}  "
            "[BIOMED_NER_SPACY_MODEL / NER_BACKEND=spacy]\n"
            "    MedCAT: pip install medcat, download model pack, set MEDCAT_MODEL_PATH=<path>  "
            "[NER_BACKEND=medcat or auto]\n"
            "  ner_entity_* will be 0.)"
        )
    elif _ner_nlp is not None and verbose:
        print(f"  (NER backend: {_ner_nlp.backend})")

    # -----------------------------------------------------------------------
    # Checkpoint / resume: compute output path early so we can read any
    # existing *_qa.csv and skip already-answered questions.
    # -----------------------------------------------------------------------
    _ckpt_main_m = main_model or CHAT_MODEL
    _ckpt_early_fallback = (method_override or QNA_METHOD or "unknown").strip().lower()
    _ckpt_safe_key = _report_key(
        method_override, use_filter_agent3, use_multi_agent3,
        _ckpt_early_fallback, embed_model, main_model=_ckpt_main_m,
    )
    _ckpt_base_out = Path(results_dir or QNA_RESULTS_DIR)
    _ckpt_out_dir = _ckpt_base_out / "pipeline_dry_run" if dry_run else _ckpt_base_out
    _ckpt_out_dir.mkdir(parents=True, exist_ok=True)
    _ckpt_qa_path = _ckpt_out_dir / f"{_ckpt_safe_key}_qa.csv"

    # Load previously answered rows (skipped in dry-run).
    _resumed_rows: List[Dict[str, Any]] = []
    _already_answered: Set[str] = set()
    if not dry_run and _ckpt_qa_path.exists():
        _NUMERIC_CKPT = {
            "sacrebleu", "rougeL_f",
            "word_precision", "word_recall", "word_f1",
            "ner_entity_precision", "ner_entity_recall", "ner_entity_f1",
            "similarity_score", "answer_word_len",
        }
        with open(_ckpt_qa_path, newline="", encoding="utf-8") as _ckpt_rf:
            for _ckpt_r in csv.DictReader(_ckpt_rf):
                _ckpt_q = (_ckpt_r.get("question_new") or "").strip()
                if not _ckpt_q:
                    continue
                _already_answered.add(_ckpt_q)
                _rr: Dict[str, Any] = dict(_ckpt_r)
                for _nk in _NUMERIC_CKPT:
                    _nv = _rr.get(_nk, "")
                    try:
                        _rr[_nk] = float(_nv) if _nv not in ("", None) else 0.0
                    except (TypeError, ValueError):
                        _rr[_nk] = 0.0
                _resumed_rows.append(_rr)
        if _already_answered:
            print(
                f"[checkpoint] Resuming from {_ckpt_qa_path.name}: "
                f"{len(_already_answered)} question(s) already answered — skipping.",
                flush=True,
            )

    # Open incremental writer: append to existing file when resuming, fresh otherwise.
    _ckpt_fh = None
    _ckpt_writer = None
    if not dry_run:
        _ckpt_mode = "a" if _already_answered else "w"
        _ckpt_fh = open(_ckpt_qa_path, _ckpt_mode, newline="", encoding="utf-8")
        _ckpt_writer = csv.DictWriter(_ckpt_fh, fieldnames=HEADERS_FULL)
        if _ckpt_mode == "w":
            _ckpt_writer.writeheader()

    def _sacrebleu_sentence(ref: str, hyp: str) -> float:
        if not (ref or "").strip() or not (hyp or "").strip():
            return 0.0
        return float(sacrebleu.sentence_bleu(hyp, [ref]).score)

    def _sacrebleu_corpus(refs: List[str], hyps: List[str]) -> float:
        if not refs or not hyps:
            return 0.0
        return float(sacrebleu.corpus_bleu(hyps, [refs]).score)

    def _rouge_l_f(ref: str, hyp: str) -> float:
        if not (ref or "").strip() or not (hyp or "").strip():
            return 0.0
        s = _rouge.score(ref, hyp)
        return float(s["rougeL"].fmeasure)

    rows: List[Dict[str, Any]] = []
    refs, hyps = [], []
    # Seed refs/hyps from any rows already answered in a previous run so that
    # the corpus-BLEU at the end reflects all questions, not just the new ones.
    for _rr in _resumed_rows:
        _g = (_rr.get("gold_answer") or "").strip()
        if _g:
            refs.append(_g)
            hyps.append((_rr.get("answer") or "").strip())
    gid: Optional[str] = None
    main_m = main_model or CHAT_MODEL
    aux_m = auxiliary_model or AUXILIARY_MODEL
    prev_csv_topic: Optional[str] = None

    for i, (topic, user_q, gold, gold_lns, *_rest) in enumerate(qa_rows):
        if (user_q or "").strip() in _already_answered:
            continue
        use_guideline_id, prev_csv_topic = eval_row_use_guideline_id(
            i, topic, guideline_index, gid, prev_csv_topic, topic_selection_every_n
        )
        retrieval_override = None
        if precomputed_records is not None:
            rec = precomputed_records[i]
            retrieval_override = retrieval_override_from_record(rec)
            exp_pc = (rec.get("guideline_id") or "").strip()
            if use_guideline_id is not None and exp_pc != (use_guideline_id or "").strip():
                raise RuntimeError(
                    f"Row {i + 1}: precomputed guideline_id {exp_pc!r} != "
                    f"use_guideline_id {use_guideline_id!r} (check PRECOMPUTED_RETRIEVAL_JSONL vs CSV settings)."
                )
        out = answer_qna_prompted(
            user_q, guideline_index, loaded_rows, section_emb_cache,
            guideline_id=use_guideline_id, main_model=main_m, auxiliary_model=aux_m,
            method_override=method_override,
            use_filter_agent3=use_filter_agent3,
            use_multi_agent3=use_multi_agent3,
            embed_model=embed_model,
            section_tfidf_index=section_tfidf_index,
            retrieval_override=retrieval_override,
        )
        gid = str(out.get("guideline_id", "")).strip()
        if precomputed_records is not None:
            exp_pc = (precomputed_records[i].get("guideline_id") or "").strip()
            if exp_pc != gid:
                raise RuntimeError(
                    f"Row {i + 1}: answer guideline_id {gid!r} != precomputed {exp_pc!r}"
                )
        if REQUIRE_CSV_TOPIC_MATCH and (topic or "").strip():
            exp = (topic or "").strip()
            if _normalize_guideline_topic_key(exp) != _normalize_guideline_topic_key(gid):
                raise RuntimeError(
                    f"Row {i + 1}: CSV topic {exp!r} does not match selected guideline_id {gid!r}. "
                    "Set REQUIRE_CSV_TOPIC_MATCH=0 to continue, or fix topic selection / labels."
                )
        ans = str(out.get("answer", "")).strip()
        if verbose:
            rationale = str(out.get("topic_rationale", "")).strip()
            print(f"\n[Q{i+1}] {user_q[:120]}")
            print(f"  Topic:     {gid}" + (f"  ({rationale})" if rationale and rationale != "provided_by_caller" else ""))
            gold_preview = (gold or "")[:200].replace("\n", " ")
            ans_preview = ans[:200].replace("\n", " ")
            print(f"  Reference: {gold_preview}{'…' if len(gold or '') > 200 else ''}")
            print(f"  Answer:    {ans_preview}{'…' if len(ans) > 200 else ''}")
        sb = _sacrebleu_sentence(gold, ans) if (gold or "").strip() else 0.0
        rl = _rouge_l_f(gold, ans) if (gold or "").strip() else 0.0
        if (gold or "").strip():
            gw = _eval_normalize_words(gold)
            aw = _eval_normalize_words(ans)
            wp, wr, wf = _word_bag_prf(gw, aw)
            refs.append(gold)
            hyps.append(ans)
        else:
            wp, wr, wf = 0.0, 0.0, 0.0
        pred_lines = out.get("pred_line_numbers", [])
        if not isinstance(pred_lines, list):
            pred_lines = []
        pred_lines = [int(x) for x in pred_lines if isinstance(x, int) or (isinstance(x, str) and x.isdigit())]
        out["gold_line_numbers"] = gold_lns
        rows.append(
            _make_eval_row(
                out, topic, user_q, gold, ans, gid, sb, rl, pred_lines,
                wp, wr, wf, 0.0, 0.0, 0.0,
            )
        )
        # Apply NER immediately so the checkpoint row has complete metrics.
        _apply_ner_metrics_to_rows([rows[-1]], _ner_nlp, max_chars=NER_TEXT_MAX_CHARS)
        if _ckpt_writer is not None:
            _ckpt_writer.writerow({k: rows[-1].get(k, "") for k in HEADERS_FULL})
            _ckpt_fh.flush()  # type: ignore[union-attr]

    # NER was applied per-row above; close the incremental writer.
    if _ckpt_fh is not None:
        _ckpt_fh.close()
    _all_rows = _resumed_rows + rows

    def _fval(r: Dict[str, Any], k: str) -> float:
        v = r.get(k)
        if isinstance(v, (int, float)):
            return float(v)
        try:
            return float(v) if v not in ("", None) else 0.0
        except (TypeError, ValueError):
            return 0.0

    overall_bleu = _sacrebleu_corpus(refs, hyps) if refs else 0.0
    sacrebleu_sent_avg = sum(_fval(r, "sacrebleu") for r in _all_rows if (r.get("gold_answer") or "").strip()) / max(1, len(refs))
    overall_rougeL = sum(_fval(r, "rougeL_f") for r in _all_rows if (r.get("gold_answer") or "").strip()) / max(1, len(refs))
    rows_with_gold = [r for r in _all_rows if (r.get("gold_answer") or "").strip()]
    wmean = lambda k: (sum(_fval(r, k) for r in rows_with_gold) / len(rows_with_gold)) if rows_with_gold else 0.0
    # Word length (answer) stats
    ans_wl: List[float] = []
    for _r in _all_rows:
        _v = _r.get("answer_word_len")
        if isinstance(_v, (int, float)):
            ans_wl.append(float(_v))
        elif _v not in ("", None):
            try:
                ans_wl.append(float(_v))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                pass
    ans_wl_stats = (min(ans_wl), max(ans_wl), sum(ans_wl) / len(ans_wl)) if ans_wl else (0, 0, 0.0)

    print("Overall (examples with gold_answer):")
    print(f"  SacreBLEU (corpus):   {overall_bleu:.4f}")
    print(f"  SacreBLEU (sent avg): {sacrebleu_sent_avg:.4f}")
    print(f"  ROUGE-L F1 (avg):     {overall_rougeL:.4f}")
    print(
        f"  Word P/R/F1 (avg):    {wmean('word_precision'):.4f}  "
        f"{wmean('word_recall'):.4f}  {wmean('word_f1'):.4f}"
    )
    print(
        f"  NER  P/R/F1 (avg):   {wmean('ner_entity_precision'):.4f}  "
        f"{wmean('ner_entity_recall'):.4f}  {wmean('ner_entity_f1'):.4f}"
    )
    print("Answer length (word count):")
    print(f"  answer:  n={len(ans_wl)}, min={ans_wl_stats[0]}, max={ans_wl_stats[1]}, mean={ans_wl_stats[2]:.1f}")

    out_dir = _ckpt_out_dir
    safe_key = _ckpt_safe_key
    if dry_run and verbose:
        print("\n" + "=" * 88)
        print("PIPELINE DRY RUN — full chat prompts (system + user) and raw model responses")
        print(_format_dry_run_transcript())
        print("--- Extracted row (answer + method-specific raw/parsed fields + metric columns) ---")
        if rows:
            preview_keys = [
                "method",
                "main_model",
                "auxiliary_model",
                "embed_model",
                "guideline_id",
                "topic_rationale",
                "answer",
                "gold_answer",
                "sacrebleu",
                "rougeL_f",
                "word_precision",
                "word_recall",
                "word_f1",
                "ner_entity_precision",
                "ner_entity_recall",
                "ner_entity_f1",
                "pred_line_numbers",
                "line_raw",
                "gold_line_numbers",
                "agent1",
                "agent2_raw",
                "agent2_subset_verbatim",
                "agent3_raw",
                "agent3_subset_verbatim",
                "structured_raw",
                "structured_tags",
            ]
            r0 = rows[0]
            dump = {k: r0.get(k, "") for k in preview_keys if k in r0}
            print(json.dumps(dump, ensure_ascii=False, indent=2))
        transcript_path = out_dir / f"{safe_key}_dry_run_transcript.txt"
        t_body = _format_dry_run_transcript()
        if rows:
            t_body += "\n--- eval row (JSON) ---\n" + json.dumps(
                rows[0], ensure_ascii=False, indent=2, default=str
            )
        transcript_path.write_text(t_body, encoding="utf-8")
        print(f"\nWrote dry-run transcript + eval row JSON -> {transcript_path}")
    _write_evaluation_reports(out_dir, safe_key, _all_rows, embed_model=embed_model)
    return _all_rows


# ---------------------------------------------------------------------------
# CSV/MD export and bootstrap (optional)
# ---------------------------------------------------------------------------

def write_csv_by_method(input_csv: str = "qna_method_results.csv", out_dir: str = "csv_by_method") -> None:
    OUT = Path(out_dir)
    OUT.mkdir(exist_ok=True)
    groups = defaultdict(list)
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        if "method" not in headers:
            raise ValueError("Column 'method' not found in CSV")
        for row in reader:
            method = (row.get("method") or "unknown").strip()
            groups[method].append(row)
    for method, method_rows in groups.items():
        safe_name = "".join(c if c.isalnum() or c in "_-." else "_" for c in method).lower()
        out_path = OUT / f"{safe_name}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(method_rows)
        print(f"Wrote {len(method_rows):>4} rows -> {out_path}")
    print(f"\nDone. Files written to: {OUT.resolve()}")


def bootstrap_paired_diff(
    a: List[float],
    b: List[float],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, Any]:
    import random
    import numpy as np
    assert len(a) == len(b)
    rng = random.Random(seed)
    n = len(a)
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(float(np.mean(a_arr[idx] - b_arr[idx])))
    diffs_arr = np.array(diffs)
    mean_diff = float(np.mean(a_arr - b_arr))
    ci_low, ci_high = np.percentile(diffs_arr, [2.5, 97.5])
    p_two = 2 * min(float(np.mean(diffs_arr <= 0.0)), float(np.mean(diffs_arr >= 0.0)))
    p_two = min(p_two, 1.0)
    return {
        "mean_a": float(np.mean(a_arr)),
        "mean_b": float(np.mean(b_arr)),
        "mean_diff": mean_diff,
        "ci_95": (float(ci_low), float(ci_high)),
        "p_two_sided": p_two,
        "n": n,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# Main: load data and optionally run evaluation
# ---------------------------------------------------------------------------

# Method configs: (config_name, dispatch_method, use_agent3, agent3_model_key).
# config_name: selectable name from METHODS env var.
# dispatch_method: actual method name passed to answer_qna_prompted.
# agent3_model_key: None = no Agent 3, "other" = the other Ollama model.
ALL_METHOD_CONFIGS = [
    ("line_numbers",       "line_numbers",       None,    None),
    ("copy_and_filter",    "copy_and_filter",    None,    None),
    ("structured_minimal", "structured_minimal", None,    None),
    ("multiagent",         "multiagent",         False,   None),
    ("multiagent_agent3",  "multiagent",         True,    "other"),
]

_methods_env = os.getenv("METHODS", "").strip()
if _methods_env:
    _allowed = {m.strip() for m in _methods_env.split(",") if m.strip()}
    METHOD_CONFIGS = [c for c in ALL_METHOD_CONFIGS if c[0] in _allowed]
else:
    METHOD_CONFIGS = list(ALL_METHOD_CONFIGS)


def main() -> None:
    cli = argparse.ArgumentParser(description="Guideline QNA pipeline (topic, retrieval, LLM methods).")
    cli.add_argument(
        "--baselines-only",
        action="store_true",
        help="Run embedding baselines for each EMBED_MODELS entry and exit (no LLM answer methods). "
        "Same as RUN_BASELINES=1; useful when the env var is not set.",
    )
    cli.add_argument(
        "--skip-baseline-body",
        action="store_true",
        help="When running baselines, skip baseline_section_body (3 CSV fields, no question_text).",
    )
    cli.add_argument(
        "--skip-baseline-tfidf",
        action="store_true",
        help="When running baselines, skip baseline_section_tfidf (sparse TF–IDF retrieval).",
    )
    cli.add_argument(
        "--qa-skip-first",
        type=int,
        default=None,
        metavar="N",
        help="Skip the first N question rows after loading QUESTIONS_CSV (default: env QA_SKIP_FIRST or 0).",
    )
    cli.add_argument(
        "--qa-stride",
        type=int,
        default=None,
        metavar="N",
        help="Keep every Nth question (e.g. --qa-stride 5 keeps questions 1, 6, 11, …). "
        "Default: env QA_STRIDE or 0 (disabled).",
    )
    cli.add_argument(
        "--first-per-topic",
        action="store_true",
        help="After loading, keep only the first row per topic column (CSV order). "
        "Also via QA_FIRST_PER_TOPIC_ONLY=1. For a quick pipeline check.",
    )
    cli.add_argument(
        "--topic-selection-every",
        type=int,
        default=None,
        metavar="N",
        help="Re-run topic selection every N rows in evaluation (and row 0). "
        "Default env TOPIC_SELECTION_EVERY_N (10). Use 1=every row; 0=first row only.",
    )
    cli.add_argument(
        "--topic-probe-every",
        type=int,
        default=None,
        metavar="N",
        help="Before evaluation: run topic selection on row 0 and every Nth row only; "
        "writes topic_probe.csv (default env TOPIC_PROBE_EVERY_N, 0=off). With "
        "RUN_TOPIC_DETECTION_ONLY=1, subsamples topic_detection.csv the same way.",
    )
    cli.add_argument(
        "--dry-run",
        action="store_true",
        help="First question only; log every chat() system/user prompt and raw response; print extracted "
        "answers and metrics; write transcript under QNA_RESULTS_DIR/pipeline_dry_run/. Same as PIPELINE_DRY_RUN=1.",
    )
    args, _unknown = cli.parse_known_args()
    pipeline_dry_run = bool(getattr(args, "dry_run", False)) or (
        os.getenv("PIPELINE_DRY_RUN", "").strip().lower() in ("1", "true", "yes", "y")
    )
    if pipeline_dry_run:
        os.environ["PIPELINE_DRY_RUN"] = "1"
    qa_skip_first = (
        max(0, int(args.qa_skip_first))
        if args.qa_skip_first is not None
        else QA_SKIP_FIRST_DEFAULT
    )
    qa_stride = (
        max(0, int(args.qa_stride))
        if args.qa_stride is not None
        else QA_STRIDE_DEFAULT
    )
    topic_sel_every = (
        int(args.topic_selection_every)
        if args.topic_selection_every is not None
        else TOPIC_SELECTION_EVERY_N
    )
    topic_probe_every = (
        int(args.topic_probe_every)
        if args.topic_probe_every is not None
        else TOPIC_PROBE_EVERY_N
    )
    first_per_topic_only = bool(getattr(args, "first_per_topic", False)) or (
        os.getenv("QA_FIRST_PER_TOPIC_ONLY", "").strip().lower() in {"1", "true", "yes", "y"}
    )
    run_baselines = RUN_BASELINES or args.baselines_only
    run_body_baseline = RUN_BASELINE_SECTION_BODY and not args.skip_baseline_body
    run_tfidf_baseline = RUN_BASELINE_TFIDF and not args.skip_baseline_tfidf

    print(f"LLM_PROVIDER={LLM_PROVIDER} CHAT_MODEL={CHAT_MODEL} TEMP={GPT_TEMPERATURE}")
    print(f"SOURCE_MODE={SOURCE_MODE} (use llm_topic_full for topic selection)")
    print(f"MAIN_MODELS={MAIN_MODELS}")
    print(f"METHODS={[c[0] for c in METHOD_CONFIGS]}")
    print(
        f"run_baselines={run_baselines} run_continue_after_baselines={RUN_CONTINUE_AFTER_BASELINES} "
        f"run_body_baseline={run_body_baseline} run_tfidf_baseline={run_tfidf_baseline}"
    )
    print(f"TOPIC_SELECTION_EVERY_N={topic_sel_every}")
    print(f"QA_FIRST_PER_TOPIC_ONLY={first_per_topic_only}")
    print(f"TOPIC_SELECTION_ON_GUIDELINE_CHANGE={TOPIC_SELECTION_ON_GUIDELINE_CHANGE}")
    print(f"TOPIC_SELECTION_ID_SOURCE={TOPIC_SELECTION_ID_SOURCE}")
    print(f"TOPIC_PROBE_EVERY_N={topic_probe_every}")
    print(
        f"SECTIONS_RETRIEVAL_FILTER_GUIDELINE={SECTIONS_RETRIEVAL_FILTER_GUIDELINE} "
        f"REQUIRE_CSV_TOPIC_MATCH={REQUIRE_CSV_TOPIC_MATCH} "
        f"USE_CSV_TOPIC_AS_GUIDELINE_ID={USE_CSV_TOPIC_AS_GUIDELINE_ID} "
        f"REQUIRE_TOPIC_DETECTION_MATCH={REQUIRE_TOPIC_DETECTION_MATCH}"
    )
    _pc_show = (os.getenv("PRECOMPUTED_RETRIEVAL_JSONL", "") or "").strip()
    print(f"PRECOMPUTED_RETRIEVAL_JSONL={_pc_show or '(unset)'}")
    print(f"PIPELINE_DRY_RUN={pipeline_dry_run}")

    guideline_files = read_guideline_folder(GUIDELINE_FOLDER)
    print(f"Found {len(guideline_files)} guideline files in {GUIDELINE_FOLDER!r}")

    guideline_index = build_guideline_index(GUIDELINE_FOLDER, guideline_files)
    if not guideline_index:
        raise RuntimeError("No guidelines found. Ensure GUIDELINE_FOLDER is set and contains .txt/.md files.")

    qa_rows = read_questions_csv(QUESTIONS_CSV)
    print(f"Loaded {len(qa_rows)} questions from {QUESTIONS_CSV}")
    qa_rows = apply_questions_csv_pipeline_filter(
        qa_rows,
        qa_skip_first=qa_skip_first,
        qa_stride=qa_stride,
        first_per_topic_only=first_per_topic_only,
        pipeline_test_mode=PIPELINE_TEST_MODE,
        pipeline_test_n=PIPELINE_TEST_N_QUESTIONS,
        questions_path=QUESTIONS_CSV,
    )
    if pipeline_dry_run:
        qa_rows = qa_rows[:PIPELINE_DRY_RUN_N]
        print(f"PIPELINE_DRY_RUN: evaluating first {PIPELINE_DRY_RUN_N} question(s) ({len(qa_rows)} row(s)).")

    t_stride: Optional[int] = topic_probe_every if topic_probe_every > 0 else None

    loaded_rows: Optional[List[Dict[str, str]]] = None
    if TOPIC_SELECTION_ID_SOURCE in {"sections_csv", "sections", "section_csv"}:
        loaded_rows = load_sections_csv(SECTIONS_CSV)
        print(
            f"Loaded {len(loaded_rows)} section rows from {SECTIONS_CSV} "
            "(early load for TOPIC_SELECTION_ID_SOURCE=sections_csv)"
        )

    # --- Topic detection only (SECTIONS_CSV loaded early when topic candidates come from sections) ---
    if RUN_TOPIC_DETECTION_ONLY:
        run_topic_detection(
            qa_rows, guideline_index,
            row_stride=t_stride,
            output_filename="topic_detection.csv",
            loaded_rows=loaded_rows,
        )
        return

    # --- Upfront topic probe (sampled) ---
    if t_stride is not None and not pipeline_dry_run:
        print(f"\n=== Topic probe (row_stride={t_stride}) before evaluation ===\n")
        run_topic_detection(
            qa_rows, guideline_index,
            row_stride=t_stride,
            output_filename="topic_probe.csv",
            loaded_rows=loaded_rows,
        )
        print("=== End topic probe; continuing with evaluation ===\n")

    if loaded_rows is None:
        loaded_rows = load_sections_csv(SECTIONS_CSV)
        print(f"Loaded {len(loaded_rows)} section rows from {SECTIONS_CSV}")
    else:
        print(f"Section rows ready: {len(loaded_rows)} from {SECTIONS_CSV}")

    precomputed_path = (os.getenv("PRECOMPUTED_RETRIEVAL_JSONL", "") or "").strip()
    precomputed_for_llm: Optional[List[Dict[str, Any]]] = None
    if precomputed_path:
        precomputed_for_llm = load_precomputed_retrieval_jsonl(precomputed_path, qa_rows)
        print(
            f"Loaded precomputed retrieval ({len(precomputed_for_llm)} rows) from {precomputed_path!r} "
            "(LLM evaluation will not call the embeddings API)"
        )

    # --- Baselines: dense (incl. question_text), 3-field, TF–IDF (3-field) ---
    if run_baselines:
        embed_models_to_try = EMBED_MODELS if EMBED_MODELS else [None]
        for embed_model in embed_models_to_try:
            base, ext = os.path.splitext(SECTION_EMBED_CACHE_PATH)
            if embed_model:
                safe_name = re.sub(r"[^a-z0-9_.-]+", "_", embed_model.lower()).strip("_")
                cache_path = f"{base}_{safe_name}_titletext{ext}"
                cache_path_body = f"{base}_{safe_name}_body{ext}"
                print(
                    f"\n=== Baseline embedding model: {embed_model} "
                    f"(cache: {cache_path}; body cache: {cache_path_body}) ==="
                )
            else:
                cache_path = f"{base}_titletext{ext}"
                cache_path_body = f"{base}_body{ext}"
                print(
                    f"\n=== Baseline embedding model: (default EMBED_MODEL) "
                    f"cache: {cache_path} ==="
                )
            baseline_emb_cache = ensure_section_embeddings(
                loaded_rows, cache_path, embed_model=embed_model,
                embed_text_fn=row_embedding_text_baseline_section,
            )
            print(f"Section embeddings ready: {len(baseline_emb_cache)} entries")
            emb_label = embed_model or EMBED_MODEL
            print(f"\n--- method=baseline_section embed={emb_label} ---")
            run_evaluation(
                qa_rows, guideline_index, loaded_rows, baseline_emb_cache,
                method_override="baseline_section",
                embed_model=embed_model,
                topic_selection_every_n=topic_sel_every,
                dry_run=pipeline_dry_run,
            )
            if run_body_baseline:
                baseline_body_cache = ensure_section_embeddings(
                    loaded_rows, cache_path_body, embed_model=embed_model,
                    embed_text_fn=row_embedding_text,
                )
                print(
                    f"Section embeddings (3-field, no question_text) ready: {len(baseline_body_cache)} entries [{cache_path_body}]"
                )
                print(f"\n--- method=baseline_section_body embed={emb_label} ---")
                run_evaluation(
                    qa_rows, guideline_index, loaded_rows, baseline_body_cache,
                    method_override="baseline_section_body",
                    embed_model=embed_model,
                    topic_selection_every_n=topic_sel_every,
                    dry_run=pipeline_dry_run,
                )
        if run_tfidf_baseline:
            print("\n=== Building sparse TF–IDF index (guideline_id + section_title + section_text) ===")
            tfidf_index = build_section_tfidf_index(
                loaded_rows, row_embedding_text,
            )
            print(f"TF–IDF vocabulary ~{len(tfidf_index.vectorizer.vocabulary_)} terms")
            print("\n--- method=baseline_section_tfidf ---")
            run_evaluation(
                qa_rows, guideline_index, loaded_rows, {},
                method_override="baseline_section_tfidf",
                embed_model=None,
                section_tfidf_index=tfidf_index,
                topic_selection_every_n=topic_sel_every,
                dry_run=pipeline_dry_run,
            )
    else:
        print("Skipping baselines (RUN_BASELINES=0 and no --baselines-only)")

    if run_baselines and (args.baselines_only or not RUN_CONTINUE_AFTER_BASELINES):
        return

    # --- LLM methods: run once with default embedding model ---
    if precomputed_for_llm is not None:
        section_emb_cache = {}
        print("Skipping ensure_section_embeddings for LLM block (using PRECOMPUTED_RETRIEVAL_JSONL).")
    else:
        section_emb_cache = ensure_section_embeddings(loaded_rows, SECTION_EMBED_CACHE_PATH)
        print(f"\nSection embeddings ready (default): {len(section_emb_cache)} entries")

    if RUN_ALL_METHODS and LLM_PROVIDER in {"ollama", "replicate"}:
        global MULTI_AGENT3_MODEL
        assert SOURCE_MODE in {
            "llm_topic_full",
            "sections_prob80",
        }, "RUN_ALL_METHODS expects SOURCE_MODE=llm_topic_full or sections_prob80"
        saved_a3_model = MULTI_AGENT3_MODEL
        # Report key / method column: embed label only for sections_prob80 (dense retrieval).
        # llm_topic_full uses full guideline files; EMBED_MODEL would be misleading (e.g. nomic-embed-text).
        _emb_for_tag = EMBED_MODEL if SOURCE_MODE == "sections_prob80" else None
        for main_m in MAIN_MODELS:
            if LLM_PROVIDER == "replicate":
                other_m = main_m
            else:
                other_m = OLLAMA_MODEL_QWEN if main_m == OLLAMA_MODEL_GPT_OSS else OLLAMA_MODEL_GPT_OSS
            for cfg_name, dispatch, use_agent3, a3_key in METHOD_CONFIGS:
                MULTI_AGENT3_MODEL = other_m if a3_key == "other" else None
                a3_label = f" agent3={MULTI_AGENT3_MODEL}" if MULTI_AGENT3_MODEL else (" no_agent3" if use_agent3 is False else "")
                print(f"\n--- config={cfg_name} method={dispatch} main={main_m}{a3_label} ---")
                run_evaluation(
                    qa_rows, guideline_index, loaded_rows, section_emb_cache,
                    main_model=main_m, auxiliary_model=other_m,
                    method_override=dispatch,
                    use_filter_agent3=use_agent3 if dispatch == "copy_and_filter" else None,
                    use_multi_agent3=use_agent3 if dispatch == "multiagent" else None,
                    embed_model=_emb_for_tag,
                    topic_selection_every_n=topic_sel_every,
                    precomputed_records=precomputed_for_llm,
                    dry_run=pipeline_dry_run,
                )
        MULTI_AGENT3_MODEL = saved_a3_model
    else:
        print(f"\n--- method={QNA_METHOD} src={SOURCE_MODE} model={CHAT_MODEL} ---")
        _emb_single = EMBED_MODEL if SOURCE_MODE == "sections_prob80" else None
        run_evaluation(
            qa_rows, guideline_index, loaded_rows, section_emb_cache,
            main_model=CHAT_MODEL, auxiliary_model=AUXILIARY_MODEL,
            embed_model=_emb_single,
            topic_selection_every_n=topic_sel_every,
            precomputed_records=precomputed_for_llm,
            dry_run=pipeline_dry_run,
        )


if __name__ == "__main__":
    main()
