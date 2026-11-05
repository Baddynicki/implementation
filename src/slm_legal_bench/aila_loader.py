from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import re


@dataclass
class AILADocument:
    doc_id: str
    text: str
    task: str
    source_path: str


def normalize_text(text: str) -> str:
    return " ".join(text.replace("\x00", " ").split())


def _safe_read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_aila_documents(folder: str | Path, task: str) -> List[AILADocument]:
    folder = Path(folder)
    docs: List[AILADocument] = []

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    for path in sorted(folder.glob("*.txt")):
        if path.name.lower() == "desktop.ini":
            continue

        doc_id = path.stem
        text = normalize_text(_safe_read_text(path))

        if not text:
            continue

        docs.append(
            AILADocument(
                doc_id=doc_id,
                text=text,
                task=task,
                source_path=str(path),
            )
        )

    if not docs:
        raise ValueError(f"No .txt documents found in {folder}")

    return docs


def load_aila_queries(query_file: str | Path) -> List[Tuple[str, str]]:
    query_file = Path(query_file)
    if not query_file.exists():
        raise FileNotFoundError(f"Query file not found: {query_file}")

    lines = _safe_read_text(query_file).splitlines()
    queries: List[Tuple[str, str]] = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if "||" in line:
            qid, qtext = line.split("||", 1)
            qid = qid.strip()
            qtext = normalize_text(qtext)
            if qid and qtext:
                queries.append((qid, qtext))

    if queries:
        return queries

    text = _safe_read_text(query_file).strip()
    matches = list(re.finditer(r"(AILA_Q\d+)", text))
    for i, match in enumerate(matches):
        qid = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        qtext = normalize_text(text[start:end])
        if qtext:
            queries.append((qid, qtext))

    if not queries:
        raise ValueError(f"Could not parse queries from {query_file}")

    return queries


def load_qrels(qrels_file: str | Path) -> Dict[str, Dict[str, int]]:
    qrels_file = Path(qrels_file)
    if not qrels_file.exists():
        raise FileNotFoundError(f"Qrels file not found: {qrels_file}")

    qrels: Dict[str, Dict[str, int]] = {}

    with qrels_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue

            qid, _, doc_id, rel = parts
            qrels.setdefault(qid, {})[doc_id] = int(rel)

    if not qrels:
        raise ValueError(f"No qrels parsed from {qrels_file}")

    return qrels