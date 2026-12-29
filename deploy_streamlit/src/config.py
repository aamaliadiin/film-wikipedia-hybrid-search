from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / "index"
EVAL_DIR = PROJECT_ROOT / "evaluation"

DATASET_RAW = DATA_DIR / "dataset_crawling_ir.csv"
DATASET_PREPROCESSED = DATA_DIR / "dataset_preprocessed.csv"
STEM_CACHE_PATH = DATA_DIR / "stem_cache.json"
INDEX_PATH = INDEX_DIR / "inverted_index.json"
INDEX_TABLE_PATH = INDEX_DIR / "tabel_inverted_index.csv"
QUERIES_PATH = EVAL_DIR / "queries.csv"
HELDOUT_QUERIES_PATH = EVAL_DIR / "queries_heldout.csv"
FRESH_QUERIES_PATH = EVAL_DIR / "queries_fresh.csv"
LANGUAGE_QUERIES_PATH = EVAL_DIR / "queries_language.csv"

REQUIRED_COLUMNS = ["doc_id", "title", "url", "content", "crawl_date"]
INDEX_FIELDS = ["title", "content"]
PROTECTED_FIELDS = ["director", "cast", "writer", "producer", "production_company", "distributor", "composer"]
PHRASE_FIELDS = ["country", "genre"]

K1 = 1.2
B = 0.75
TOP_K = 10
SNIPPET_CHARS = 220
NAME_MAX_DF = 15
LEAD_BOOST = 3