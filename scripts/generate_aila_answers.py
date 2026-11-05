from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from llama_cpp import Llama


RankedDocument = Tuple[str, int, float]
RunData = Dict[str, List[RankedDocument]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate AILA answers with local GGUF models."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Path to the GGUF model file.",
    )

    parser.add_argument(
        "--model-name",
        required=True,
        help="Stable name used in output records.",
    )

    parser.add_argument(
        "--run",
        required=True,
        help="Path to the TREC run file.",
    )

    parser.add_argument(
        "--case-dir",
        required=True,
        help="Directory containing C<ID>.txt case files.",
    )

    parser.add_argument(
        "--query-file",
        default="data/aila/raw/Query_doc.txt",
        help="Path to the AILA query file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL path.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of retrieved cases included in the prompt.",
    )

    parser.add_argument(
        "--max-chars-per-case",
        type=int,
        default=1200,
        help="Maximum characters included from each case.",
    )

    parser.add_argument(
        "--ctx-size",
        type=int,
        default=4096,
        help="Model context size.",
    )

    parser.add_argument(
        "--n-predict",
        type=int,
        default=160,
        help="Maximum number of generated tokens.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature.",
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling probability.",
    )

    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.15,
        help="Repetition penalty.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed shared across model runs.",
    )

    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help="CPU threads used by llama.cpp.",
    )

    parser.add_argument(
        "--n-batch",
        type=int,
        default=512,
        help="Prompt-processing batch size.",
    )

    parser.add_argument(
        "--split",
        default=None,
        help=(
            "Optional split label stored in output records. "
            "This does not filter queries."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N queries.",
    )

    parser.add_argument(
        "--query-id",
        default=None,
        help="Process only one query, for example AILA_Q11.",
    )

    return parser.parse_args()


def normalize_id(value: str) -> str:
    value = Path(value).name

    match = re.search(
        r"(C\d+)",
        value,
        flags=re.IGNORECASE,
    )

    if match:
        return match.group(1).upper()

    return value.strip().upper()


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_text(text: str, max_chars: int) -> str:
    text = clean_text(text)

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "\n[TRUNCATED]"


def load_case_texts(case_dir: str | Path) -> Dict[str, str]:
    case_dir = Path(case_dir)

    if not case_dir.exists():
        raise FileNotFoundError(
            f"Case directory does not exist: {case_dir.resolve()}"
        )

    if not case_dir.is_dir():
        raise NotADirectoryError(
            f"Case path is not a directory: {case_dir.resolve()}"
        )

    case_texts: Dict[str, str] = {}
    paths = sorted(case_dir.rglob("*.txt"))

    if not paths:
        raise FileNotFoundError(
            f"No .txt files found under: {case_dir.resolve()}"
        )

    for path in paths:
        case_id = normalize_id(path.name)

        if not re.fullmatch(r"C\d+", case_id):
            continue

        case_texts[case_id] = path.read_text(
            encoding="utf-8",
            errors="ignore",
        )

    if not case_texts:
        raise RuntimeError(
            f"No case files with names such as C1354.txt found under "
            f"{case_dir.resolve()}"
        )

    print(
        f"Loaded {len(case_texts)} case documents "
        f"from {case_dir.resolve()}"
    )

    return case_texts


def load_run_file(run_path: str | Path) -> RunData:
    run_path = Path(run_path)

    if not run_path.exists():
        raise FileNotFoundError(
            f"Run file does not exist: {run_path.resolve()}"
        )

    runs: RunData = {}

    for line_number, raw_line in enumerate(
        run_path.read_text(
            encoding="utf-8",
            errors="ignore",
        ).splitlines(),
        start=1,
    ):
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        parts = line.split()

        if len(parts) < 6:
            raise ValueError(
                f"Invalid run-file line {line_number}: {raw_line}"
            )

        query_id = parts[0]
        document_id = normalize_id(parts[2])

        try:
            rank = int(parts[3])
            score = float(parts[4])
        except ValueError as exc:
            raise ValueError(
                f"Invalid rank/score on line {line_number}: {raw_line}"
            ) from exc

        runs.setdefault(query_id, []).append(
            (document_id, rank, score)
        )

    for query_id in runs:
        runs[query_id].sort(
            key=lambda item: (item[1], -item[2])
        )

    print(
        f"Loaded {len(runs)} query rankings "
        f"from {run_path.resolve()}"
    )

    return runs


def parse_query_blocks(text: str) -> Dict[str, str]:
    queries: Dict[str, str] = {}

    current_id: str | None = None
    current_lines: List[str] = []

    pattern = re.compile(
        r"^\s*(AILA_Q\d+)\s*:?\s*(.*)$",
        flags=re.IGNORECASE,
    )

    for raw_line in text.splitlines():
        line = raw_line.strip()

        match = pattern.match(line)

        if match:
            if current_id is not None:
                queries[current_id] = clean_text(
                    "\n".join(current_lines)
                )

            current_id = match.group(1).upper()
            first_content = match.group(2).strip()
            current_lines = []

            if first_content:
                current_lines.append(first_content)

            continue

        if current_id is not None:
            current_lines.append(raw_line)

    if current_id is not None:
        queries[current_id] = clean_text(
            "\n".join(current_lines)
        )

    return queries


def load_queries(query_path: str | Path) -> Dict[str, str]:
    query_path = Path(query_path)

    if not query_path.exists():
        raise FileNotFoundError(
            f"Query file does not exist: {query_path.resolve()}"
        )

    text = query_path.read_text(
        encoding="utf-8",
        errors="ignore",
    )

    queries = parse_query_blocks(text)

    if not queries:
        raise RuntimeError(
            f"No AILA query blocks found in {query_path.resolve()}"
        )

    print(
        f"Loaded {len(queries)} queries "
        f"from {query_path.resolve()}"
    )

    return queries


def build_context(
    ranked_docs: List[RankedDocument],
    case_texts: Dict[str, str],
    top_k: int,
    max_chars_per_case: int,
) -> Tuple[str, List[str]]:
    selected_doc_ids: List[str] = []
    blocks: List[str] = []

    for document_id, _, _ in ranked_docs[:top_k]:
        document_id = normalize_id(document_id)

        if document_id not in case_texts:
            continue

        case_text = truncate_text(
            case_texts[document_id],
            max_chars=max_chars_per_case,
        )

        blocks.append(
            f"[{document_id}]\n{case_text}"
        )

        selected_doc_ids.append(document_id)

    if not blocks:
        raise ValueError(
            "No retrieved document IDs matched the loaded case texts."
        )

    return "\n\n".join(blocks), selected_doc_ids


def build_prompt(
    query_text: str,
    context: str,
) -> str:
    return f"""You are a legal information retrieval assistant.

Answer the query using the retrieved case documents below.
Use only the provided documents.
If the documents are insufficient, state that clearly.
Cite supporting documents using their IDs in square brackets.

Query:
{query_text}

Retrieved case documents:
{context}

Answer:
"""


def count_tokens(
    llm: Llama,
    text: str,
    add_bos: bool,
) -> int:
    token_ids = llm.tokenize(
        text.encode("utf-8"),
        add_bos=add_bos,
    )

    return len(token_ids)


def generate_with_metrics(
    llm: Llama,
    prompt: str,
    n_predict: int,
    temperature: float,
    top_p: float,
    repeat_penalty: float,
    seed: int,
) -> Tuple[str, Dict[str, float | int | None]]:
    prompt_tokens = count_tokens(
        llm=llm,
        text=prompt,
        add_bos=True,
    )

    generation_start = time.perf_counter()

    stream = llm(
        prompt,
        max_tokens=n_predict,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        seed=seed,
        echo=False,
        stream=True,
    )

    chunks: List[str] = []
    first_chunk_time: float | None = None
    stream_chunks = 0

    for chunk in stream:
        now = time.perf_counter()

        if first_chunk_time is None:
            first_chunk_time = now

        text = chunk["choices"][0].get("text", "")

        if text:
            chunks.append(text)

        stream_chunks += 1

    generation_end = time.perf_counter()

    answer = "".join(chunks)

    generated_tokens = count_tokens(
        llm=llm,
        text=answer,
        add_bos=False,
    )

    generation_seconds = (
        generation_end - generation_start
    )

    ttft_seconds: float | None = None

    if first_chunk_time is not None:
        ttft_seconds = (
            first_chunk_time - generation_start
        )

    tokens_per_second: float | None = None

    if generation_seconds > 0:
        tokens_per_second = (
            generated_tokens / generation_seconds
        )

    metrics: Dict[str, float | int | None] = {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "stream_chunks": stream_chunks,
        "ttft_seconds": ttft_seconds,
        "generation_seconds": generation_seconds,
        "tokens_per_second": tokens_per_second,
    }

    return answer, metrics


def create_llm(args: argparse.Namespace) -> Llama:
    llm_kwargs = {
        "model_path": args.model,
        "n_ctx": args.ctx_size,
        "n_batch": args.n_batch,
        "verbose": False,
    }

    if args.n_threads is not None:
        llm_kwargs["n_threads"] = args.n_threads

    print("Loading model...")
    print(f"Model: {Path(args.model).resolve()}")
    print(f"Context size: {args.ctx_size}")
    print(f"Batch size: {args.n_batch}")

    return Llama(**llm_kwargs)


def select_query_ids(
    queries: Dict[str, str],
    runs: RunData,
    requested_query_id: str | None,
    limit: int | None,
) -> List[str]:
    query_ids = [
        query_id
        for query_id in queries
        if query_id in runs
    ]

    if requested_query_id is not None:
        requested_query_id = requested_query_id.upper()

        if requested_query_id not in queries:
            raise KeyError(
                f"Query not found in query file: {requested_query_id}"
            )

        if requested_query_id not in runs:
            raise KeyError(
                f"Query not found in run file: {requested_query_id}"
            )

        return [requested_query_id]

    if limit is not None:
        return query_ids[:limit]

    return query_ids


def round_metric(
    value: float | int | None,
) -> float | int | None:
    if value is None:
        return None

    if isinstance(value, int):
        return value

    return round(value, 6)


def main() -> None:
    args = parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    queries = load_queries(args.query_file)
    runs = load_run_file(args.run)
    case_texts = load_case_texts(args.case_dir)

    query_ids = select_query_ids(
        queries=queries,
        runs=runs,
        requested_query_id=args.query_id,
        limit=args.limit,
    )

    if not query_ids:
        raise RuntimeError(
            "No query IDs overlap between the query file and run file."
        )

    print(f"Queries to process: {len(query_ids)}")

    llm = create_llm(args)

    benchmark_config = {
        "top_k": args.top_k,
        "max_chars_per_case": args.max_chars_per_case,
        "ctx_size": args.ctx_size,
        "n_predict": args.n_predict,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "repeat_penalty": args.repeat_penalty,
        "seed": args.seed,
        "n_threads": args.n_threads,
        "n_batch": args.n_batch,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        for index, query_id in enumerate(query_ids, start=1):
            query_start = time.perf_counter()

            try:
                retrieval_start = time.perf_counter()

                ranked_docs = runs[query_id]

                context, retrieved_doc_ids = build_context(
                    ranked_docs=ranked_docs,
                    case_texts=case_texts,
                    top_k=args.top_k,
                    max_chars_per_case=args.max_chars_per_case,
                )

                retrieval_seconds = (
                    time.perf_counter() - retrieval_start
                )

                prompt_start = time.perf_counter()

                prompt = build_prompt(
                    query_text=queries[query_id],
                    context=context,
                )

                prompt_build_seconds = (
                    time.perf_counter() - prompt_start
                )

                answer, metrics = generate_with_metrics(
                    llm=llm,
                    prompt=prompt,
                    n_predict=args.n_predict,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    repeat_penalty=args.repeat_penalty,
                    seed=args.seed,
                )

                record = {
                    "query_id": query_id,
                    "split": args.split,
                    "retriever": "priorcases_bm25",
                    "model": args.model_name,
                    "model_path": str(
                        Path(args.model).resolve()
                    ),
                    "benchmark_config": benchmark_config,
                    "retrieved_doc_ids": retrieved_doc_ids,
                    "retrieval_seconds": round(
                        retrieval_seconds,
                        6,
                    ),
                    "prompt_build_seconds": round(
                        prompt_build_seconds,
                        6,
                    ),
                    "prompt_tokens": metrics["prompt_tokens"],
                    "generated_tokens": metrics[
                        "generated_tokens"
                    ],
                    "stream_chunks": metrics[
                        "stream_chunks"
                    ],
                    "ttft_seconds": round_metric(
                        metrics["ttft_seconds"]
                    ),
                    "generation_seconds": round_metric(
                        metrics["generation_seconds"]
                    ),
                    "tokens_per_second": round_metric(
                        metrics["tokens_per_second"]
                    ),
                    "end_to_end_seconds": round(
                        time.perf_counter() - query_start,
                        6,
                    ),
                    "answer": answer.strip(),
                    "error": None,
                }

            except Exception as exc:
                record = {
                    "query_id": query_id,
                    "split": args.split,
                    "retriever": "priorcases_bm25",
                    "model": args.model_name,
                    "model_path": str(
                        Path(args.model).resolve()
                    ),
                    "benchmark_config": benchmark_config,
                    "retrieved_doc_ids": [],
                    "retrieval_seconds": None,
                    "prompt_build_seconds": None,
                    "prompt_tokens": None,
                    "generated_tokens": None,
                    "stream_chunks": None,
                    "ttft_seconds": None,
                    "generation_seconds": None,
                    "tokens_per_second": None,
                    "end_to_end_seconds": round(
                        time.perf_counter() - query_start,
                        6,
                    ),
                    "answer": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

            output_file.flush()

            print(
                f"[{index}/{len(query_ids)}] {query_id} "
                f"completed"
            )

            if record["error"] is not None:
                print(
                    f"  ERROR: {record['error']}"
                )
            else:
                print(
                    f"  retrieved="
                    f"{record['retrieved_doc_ids']}"
                )
                print(
                    f"  prompt_tokens="
                    f"{record['prompt_tokens']}"
                )
                print(
                    f"  generated_tokens="
                    f"{record['generated_tokens']}"
                )
                print(
                    f"  ttft="
                    f"{record['ttft_seconds']} s"
                )
                print(
                    f"  generation="
                    f"{record['generation_seconds']} s"
                )
                print(
                    f"  tokens_per_second="
                    f"{record['tokens_per_second']}"
                )

    print(f"Finished. Results written to: {output_path.resolve()}")


if __name__ == "__main__":
    main()