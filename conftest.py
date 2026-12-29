import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
# Tests always run on the offline TF-IDF path for determinism.
os.environ.setdefault("FARM_RAG_EMBEDDER", "tfidf")
