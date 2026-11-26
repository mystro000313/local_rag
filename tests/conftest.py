"""Pytest config — point tests at a throwaway DB, not production."""
import os

# MUST run before any local_rag import
os.environ["RAG_STORE_PATH"] = "data/chroma_test"