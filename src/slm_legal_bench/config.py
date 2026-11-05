from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data" / "aila"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = DATA_DIR / "runs"

CASE_DOCS_DIR = RAW_DIR / "Object_casedocs"
STATUTES_DIR = RAW_DIR / "Object_statutes"
QUERY_FILE = RAW_DIR / "Query_doc.txt"
PRIOR_QRELS_FILE = RAW_DIR / "relevance_judgments_priorcases.txt"
STATUTE_QRELS_FILE = RAW_DIR / "relevance_judgments_statutes.txt"

INDEX_DIR = REPO_ROOT / "indexes"
MODELS_DIR = REPO_ROOT / "models"
OUTPUTS_DIR = REPO_ROOT / "outputs"

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
PRIORCASE_COLLECTION = "aila_priorcases"
STATUTE_COLLECTION = "aila_statutes"

TOP_K_DEFAULT = 100

for path in [PROCESSED_DIR, RUNS_DIR, INDEX_DIR, OUTPUTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

BENCHMARK_CONFIG = {
    "top_k": 3,
    "max_chars_per_case": 1200,
    "ctx_size": 4096,
    "max_tokens": 160,
    "temperature": 0.1,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
}