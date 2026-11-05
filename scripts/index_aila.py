import argparse

from slm_legal_bench.aila_loader import load_aila_documents
from slm_legal_bench.config import (
    CASE_DOCS_DIR,
    STATUTES_DIR,
    INDEX_DIR,
    DEFAULT_EMBED_MODEL,
    PRIORCASE_COLLECTION,
    STATUTE_COLLECTION,
)
from slm_legal_bench.embeddings import Embedder
from slm_legal_bench.vectorstore import AILAVectorStore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["priorcases", "statutes"], required=True)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    if args.task == "priorcases":
        docs_folder = CASE_DOCS_DIR
        collection_name = PRIORCASE_COLLECTION
    else:
        docs_folder = STATUTES_DIR
        collection_name = STATUTE_COLLECTION

    docs = load_aila_documents(docs_folder, task=args.task)

    ids = [d.doc_id for d in docs]
    texts = [d.text for d in docs]
    metas = [{"task": d.task, "source_path": d.source_path} for d in docs]

    embedder = Embedder(args.embed_model)
    embeddings = embedder.encode(texts)

    store = AILAVectorStore(path=str(INDEX_DIR), collection_name=collection_name)

    if args.reset:
        store.reset()

    store.add_documents(
        ids=ids,
        texts=texts,
        metadatas=metas,
        embeddings=embeddings,
    )

    print(f"Indexed {len(docs)} documents into collection: {collection_name}")
    print(f"Source folder: {docs_folder}")
    print(f"Index path: {INDEX_DIR}")


if __name__ == "__main__":
    main()