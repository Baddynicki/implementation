from __future__ import annotations

from pathlib import Path

from slm_legal_bench.aila_loader import load_aila_documents, load_aila_queries
from slm_legal_bench.bm25_retriever import AILABM25Retriever, BM25Document
from slm_legal_bench.config import CASE_DOCS_DIR, QUERY_FILE

RUNS_DIR = Path("data/aila/runs")
RUNS_DIR.mkdir(parents=True, exist_ok=True)

OUT_FILE = RUNS_DIR / "priorcases_bm25.txt"


def main():
    raw_docs = load_aila_documents(CASE_DOCS_DIR, "priorcases")
    docs = [BM25Document(doc_id=d.doc_id, text=d.text) for d in raw_docs]
    retriever = AILABM25Retriever(docs)

    queries = load_aila_queries(QUERY_FILE)

    with OUT_FILE.open("w", encoding="utf-8") as f:
        for qid, qtext in queries:
            results = retriever.search(qtext, top_k=100)
            for rank, (doc_id, score) in enumerate(results, start=1):
                f.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} bm25_baseline\n")

    print(f"Saved run to: {OUT_FILE}")


if __name__ == "__main__":
    main()