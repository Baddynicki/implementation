from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Tuple


RunEntry = Tuple[str, int, float]
Runs = Dict[str, List[RunEntry]]


def load_run_file(run_file: str | Path) -> Runs:
    runs: DefaultDict[str, List[RunEntry]] = defaultdict(list)

    with open(run_file, "r", encoding="utf-8", errors="ignore") as file:
        for line_number, line in enumerate(file, start=1):
            parts = line.strip().split()

            if not line.strip():
                continue

            if len(parts) != 6:
                raise ValueError(
                    f"Invalid run file line {line_number}: "
                    f"expected 6 fields, got {len(parts)}"
                )

            qid, _, doc_id, rank, score, _ = parts

            runs[qid].append(
                (
                    doc_id,
                    int(rank),
                    float(score),
                )
            )

    for qid in runs:
        runs[qid].sort(key=lambda item: item[1])

    return dict(runs)


def fuse_rrf(
    bm25_runs: Runs,
    dense_runs: Runs,
    k: int = 60,
    top_k: int = 100,
) -> Runs:
    fused_runs: Dict[str, List[RunEntry]] = {}

    all_query_ids = sorted(set(bm25_runs) | set(dense_runs))

    for qid in all_query_ids:
        scores: Dict[str, float] = defaultdict(float)

        for run in (bm25_runs.get(qid, []), dense_runs.get(qid, [])):
            for doc_id, rank, _ in run:
                scores[doc_id] += 1.0 / (k + rank)

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        fused_runs[qid] = [
            (doc_id, rank, score)
            for rank, (doc_id, score) in enumerate(ranked, start=1)
        ]

    return fused_runs


def save_run_file(
    runs: Runs,
    output_file: str | Path,
    run_name: str,
):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for qid in sorted(runs):
            for doc_id, rank, score in runs[qid]:
                file.write(
                    f"{qid} Q0 {doc_id} {rank} {score:.10f} {run_name}\n"
                )


def main():
    parser = argparse.ArgumentParser(
        description="Fuse BM25 and dense AILA runs with Reciprocal Rank Fusion."
    )

    parser.add_argument(
        "--bm25",
        required=True,
        help="Path to BM25 run file.",
    )

    parser.add_argument(
        "--dense",
        required=True,
        help="Path to dense run file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Path to output fused run file.",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF smoothing constant.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of fused results per query.",
    )

    parser.add_argument(
        "--run-name",
        default="hybrid_rrf",
        help="Run tag written into the TREC file.",
    )

    args = parser.parse_args()

    bm25_runs = load_run_file(args.bm25)
    dense_runs = load_run_file(args.dense)

    fused_runs = fuse_rrf(
        bm25_runs=bm25_runs,
        dense_runs=dense_runs,
        k=args.rrf_k,
        top_k=args.top_k,
    )

    save_run_file(
        fused_runs,
        args.output,
        args.run_name,
    )

    print(f"Saved fused run to: {args.output}")
    print(f"Queries fused: {len(fused_runs)}")


if __name__ == "__main__":
    main()