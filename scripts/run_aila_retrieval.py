import argparse
from pathlib import Path

from slm_legal_bench.aila_loader import load_aila_queries
from slm_legal_bench.config import (
    QUERY_FILE,
    INDEX_DIR,
    RUNS_DIR,
    DEFAULT_EMBED_MODEL,
    PRIORCASE_COLLECTION,
    STATUTE_COLLECTION,
    TOP_K_DEFAULT,
)
from slm_legal_bench.embeddings import Embedder
from slm_legal_bench.vectorstore import AILAVectorStore


def write_trec_run(results, output_file: Path, run_name: str):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for qid, ranked in results.items():
            for rank, (doc_id, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {run_name}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["priorcases", "statutes"], required=True)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT)
    parser.add_argument("--run-name", default="dense_bge_small")
    parser.add_argument("--output-run", default=None)
    args = parser.parse_args()

    queries = load_aila_queries(QUERY_FILE)
    embedder = Embedder(args.embed_model)

    if args.task == "priorcases":
        collection_name = PRIORCASE_COLLECTION
        output_run = Path(args.output_run) if args.output_run else RUNS_DIR / "priorcases_dense.txt"
    else:
        collection_name = STATUTE_COLLECTION
        output_run = Path(args.output_run) if args.output_run else RUNS_DIR / "statutes_dense.txt"

    store = AILAVectorStore(
        path=str(INDEX_DIR),
        collection_name=collection_name
    )

    results = {}

    for qid, qtext in queries:
        q_emb = embedder.encode([qtext])[0]
        out = store.query(q_emb, top_k=args.top_k)

        doc_ids = out["ids"][0]
        distances = out.get("distances", [[0.0] * len(doc_ids)])[0]

        ranked = []
        for doc_id, distance in zip(doc_ids, distances):
            score = 1.0 - float(distance)
            ranked.append((doc_id, score))

        results[qid] = ranked

    write_trec_run(results, output_run, args.run_name)

    print(f"Wrote run file: {output_run}")
    print(f"Task: {args.task}")
    print(f"Queries processed: {len(results)}")


if __name__ == "__main__":
    main()