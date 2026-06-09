#!/usr/bin/env python3
"""
Build the sections CSV from guideline text files.
Extracted from guideline_methods_ollama notebook.
Run: python build_sections.py [--folder GUIDELINE_FOLDER] [--out SECTIONS_CSV]
"""

import argparse
import csv
import difflib
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional

from project_paths import env_or_subpath

from openai import OpenAI


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def read_text_robust(
    path: str,
    encodings: tuple = ("utf-8", "utf-8-sig", "cp1252", "latin-1"),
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
    patterns: tuple = ("*.txt", "*.md"),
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


# ---------------------------------------------------------------------------
# LLM client (Ollama or OpenAI)
# ---------------------------------------------------------------------------

def _make_client() -> OpenAI:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "openai":
        return OpenAI()
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("OLLAMA_API_KEY", "ollama")
    return OpenAI(base_url=base_url, api_key=api_key)


def chat(
    client: OpenAI,
    system: str,
    user: str,
    model: str,
    temperature: float = 0.0,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Paragraph-first prompts
# ---------------------------------------------------------------------------

PARSE_SYSTEM = "You are an expert medical educator. Return JSON only."


def build_subparts_prompt(paragraph: str, para_id: str) -> str:
    schema = (
        "Return STRICT JSON with this schema (no extra keys):\n"
        "{\n"
        "  \"subparts\": [\n"
        "    {\n"
        f'      "section_id": "{para_id}-S1",\n'
        '      "title": "string",\n'
        '      "question": "<= 16 words; actionable",\n'
        '      "text": "verbatim span copied EXACTLY from the paragraph"\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    return f"""Create smaller clinically coherent subparts from the paragraph and identify relevant questions, including those answered by tables provided as JSON.

PARAGRAPH (verbatim):
---
{paragraph}
---

Context:
- Any associated tables are available separately as structured JSON.
- Some questions may be better answered using these table JSONs rather than paragraph text.

Task:
- Identify 2–6 subparts that can each answer a distinct question.
- Subparts may overlap and may be different lengths; one subpart may contain another.
- For each subpart:
  - Provide a short title
  - Provide ONE short question (<= 16 words)
  - Provide the supporting 'text' as a verbatim span copied EXACTLY from the paragraph
- Additionally, extract any questions that would naturally be answered using the table JSONs
  (e.g. numeric thresholds, dose schedules, timelines, categorical criteria).

Rules:
- Copy all paragraph 'text' spans exactly; do not modify wording.
- Do NOT invent content not present in the paragraph or tables.
- JSON ONLY. No markdown, no commentary.
{schema}
""".strip()


def build_paragraph_question_prompt(paragraph: str) -> str:
    schema = (
        "Return STRICT JSON with this schema (no extra keys):\n"
        "{\n"
        '  "title": "string",\n'
        '  "question": "<= 16 words; actionable"\n'
        "}\n"
    )
    return f"""Given this guideline section, write ONE best user-facing question that this paragraph answers.

PARAGRAPH (verbatim):
---
{paragraph}
---

Guidance:
- Question should be specific and decision-relevant.
- Keep it short (<= 16 words).

JSON ONLY. No markdown, no commentary.
{schema}
""".strip()


# ---------------------------------------------------------------------------
# Verbatim + window matching
# ---------------------------------------------------------------------------

def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _norm_for_match(s: str) -> str:
    return _norm_ws(s).lower()


def _split_sentences(text: str) -> List[str]:
    t = _norm_ws(text)
    if not t:
        return []
    parts = re.split(r"(?<=[.?!])\s+", t)
    return [p.strip() for p in parts if p.strip()]


def _best_verbatim_span(
    section_text: str,
    source_text: str,
    min_sents: int = 1,
    max_sents: int = 10,
) -> str:
    """Closest contiguous window of sentences from source_text to section_text."""
    g_sents = _split_sentences(source_text or "")
    if not g_sents:
        return section_text
    target = _norm_for_match(section_text)
    if not target:
        return section_text
    best_span = ""
    best_score = -1.0
    max_sents = min(max_sents, len(g_sents))
    for w in range(min_sents, max_sents + 1):
        for i in range(0, len(g_sents) - w + 1):
            span = " ".join(g_sents[i : i + w])
            s = difflib.SequenceMatcher(None, target, _norm_for_match(span)).ratio()
            if s > best_score:
                best_score = s
                best_span = span
    return best_span or section_text


# ---------------------------------------------------------------------------
# Parse guideline -> sections -> rows -> CSV
# ---------------------------------------------------------------------------

def parse_guideline(
    guideline_text: str,
    client: OpenAI,
    model: str,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    gt = guideline_text or ""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", gt) if p.strip()]
    all_sections: List[Dict[str, Any]] = []
    guideline_title = ""

    for pi, para in enumerate(paragraphs, 1):
        para_id = f"P{pi}"
        print(para)

        raw1 = chat(
            client,
            PARSE_SYSTEM,
            build_paragraph_question_prompt(para),
            model=model,
            temperature=temperature,
        )
        obj1 = first_json_block(raw1) or {}
        p_title = str(obj1.get("title", "")).strip() or f"Paragraph {pi}"
        p_q = str(obj1.get("question", "")).strip() or "What does this paragraph recommend?"

        all_sections.append({
            "section_id": para_id,
            "title": p_title,
            "text": para,
            "question": p_q,
        })

        raw2 = chat(
            client,
            PARSE_SYSTEM,
            build_subparts_prompt(para, para_id),
            model=model,
            temperature=temperature,
        )
        obj2 = first_json_block(raw2) or {}
        subparts = obj2.get("subparts", [])
        if not isinstance(subparts, list):
            subparts = []

        for si, sp in enumerate(subparts, 1):
            sid = str(sp.get("section_id") or f"{para_id}-S{si}").strip()
            title = str(sp.get("title", "")).strip() or f"{para_id} subpart {si}"
            q = str(sp.get("question", "")).strip()
            txt = str(sp.get("text", "")).strip()
            if txt and _norm_for_match(txt) not in _norm_for_match(para):
                txt = _best_verbatim_span(txt, para, min_sents=1, max_sents=10)

            # Re-run the focused single-question prompt on the extracted subpart text.
            if txt:
                raw_sq = chat(
                    client,
                    PARSE_SYSTEM,
                    build_paragraph_question_prompt(txt),
                    model=model,
                    temperature=temperature,
                )
                obj_sq = first_json_block(raw_sq) or {}
                title = str(obj_sq.get("title", "")).strip() or title
                q = str(obj_sq.get("question", "")).strip() or q

            all_sections.append({
                "section_id": sid,
                "title": title,
                "text": txt,
                "question": q,
            })

    return {"guideline_title": guideline_title, "sections": all_sections}


def sections_to_rows(guideline_id: str, parsed: Dict[str, Any]) -> List[Dict[str, str]]:
    rows = []
    gname = parsed.get("guideline_title", "")
    for sec in parsed.get("sections", []):
        rows.append({
            "guideline_id": guideline_id,
            "guideline_title": gname,
            "section_id": sec.get("section_id", ""),
            "section_title": sec.get("title", ""),
            "section_text": sec.get("text", ""),
            "question_text": sec.get("question", ""),
        })
    return rows


def write_sections_csv(rows: List[Dict[str, str]], csv_path: str) -> None:
    headers = [
        "guideline_id",
        "guideline_title",
        "section_id",
        "section_title",
        "section_text",
        "question_text",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in headers})


def build_sections_csv(
    guideline_folder: str,
    sections_csv_path: str,
    *,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> int:
    """Parse all guidelines in folder and write sections CSV. Returns row count."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if model is None:
        if provider == "openai":
            model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        else:
            model = os.getenv("OLLAMA_MODEL_GPT_OSS", "gpt-oss:120b")
    client = _make_client()
    guideline_files = read_guideline_folder(guideline_folder)
    if not guideline_files:
        raise RuntimeError(f"No guideline files found in: {guideline_folder}")
    all_rows: List[Dict[str, str]] = []
    for item in guideline_files:
        gid = item["guideline_id"]
        print(f"Parsing guideline: {gid}")
        parsed = parse_guideline(item["text"], client=client, model=model, temperature=temperature)
        all_rows.extend(sections_to_rows(gid, parsed))
    write_sections_csv(all_rows, sections_csv_path)
    print(f"Wrote {len(all_rows)} rows -> {sections_csv_path}")
    return len(all_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sections CSV from guideline text files")
    parser.add_argument(
        "--folder",
        default=env_or_subpath("GUIDELINE_FOLDER", "pdfs-new"),
        help="Folder containing .txt/.md guideline files (default: pdfs-new or GUIDELINE_FOLDER)",
    )
    parser.add_argument(
        "--out",
        default=env_or_subpath("SECTIONS_CSV", "sections_questions_full.csv"),
        help="Output CSV path (default: sections_questions_full.csv or SECTIONS_CSV)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Chat model override (default: from LLM_PROVIDER / OLLAMA_MODEL_GPT_OSS / OPENAI_CHAT_MODEL)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("GPT_TEMPERATURE", "0")),
        help="LLM temperature (default: 0)",
    )
    args = parser.parse_args()
    build_sections_csv(
        args.folder,
        args.out,
        model=args.model,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
