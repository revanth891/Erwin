"""
JSON-backed vector store with cosine-similarity retrieval.

Each turn is appended after generation; at query time the top-k most
similar past entries are concatenated into the system prompt under
a `Related Memory:` heading, capped so it cannot crowd out the
current user message.
"""

import os
import json
import numpy as np

# Define the path for the persistent vector DB JSON file.
VECTOR_DB_FILE = "chat_logs/vector_db.json"

class VectorDB:
    """A small persistent vector store backed by a JSON file.

    The store is intentionally minimal: there is no index structure, every
    query does a linear scan with cosine similarity. That is fine for the
    small histories we keep (a few hundred turns at most) and it keeps the
    on-disk format human-readable.
    """

    def __init__(self, db_file: str = VECTOR_DB_FILE):
        self.db_file = db_file
        self.entries = []
        # Eagerly load on construction so callers do not need to remember.
        self.load()

    def load(self):
        """Load entries from `db_file`. Missing or corrupt file is tolerated."""
        if os.path.exists(self.db_file):
            try:
                with open(self.db_file, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
            except (json.JSONDecodeError, Exception) as e:
                # Do not crash the app over a bad vector DB; just start empty.
                print(f"Error loading vector DB: {e}")
                self.entries = []
        else:
            self.entries = []

    def save(self):
        """Persist all entries to disk, pretty-printed for diff-friendliness."""
        try:
            with open(self.db_file, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, indent=4)
        except Exception as e:
            print(f"Error saving vector DB: {e}")

    def add_entry(self, embedding: list, text: str, metadata: dict = None):
        """Append one (embedding, text) record and immediately persist.

        The 768-dim warning matches the local embedding server's dimension;
        OpenAI embeddings are 1536-dim so the warning is informational only.
        """
        if len(embedding) != 768:
            print("Warning: Embedding length is not 768.")

        entry = {
            "embedding": embedding,
            "text": text
        }
        if metadata:
            entry["metadata"] = metadata

        self.entries.append(entry)
        self.save()

    def cosine_similarity(self, vec1: list, vec2: list) -> float:
        """Cosine similarity between two equal-length vectors (returns 0 for null vectors)."""
        if len(vec1) != len(vec2):
            raise ValueError("Both embeddings must be of the same length.")

        arr1 = np.array(vec1)
        arr2 = np.array(vec2)
        norm1 = np.linalg.norm(arr1)
        norm2 = np.linalg.norm(arr2)
        # Guard against null embeddings to avoid division-by-zero.
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(arr1, arr2) / (norm1 * norm2))

    def search(self, query_embedding: list, top_n: int = 4) -> list:
        """Linear-scan search. Returns the top-N most similar entries."""
        results = []
        for entry in self.entries:
            sim = self.cosine_similarity(query_embedding, entry["embedding"])
            results.append({"entry": entry, "similarity": sim})
        # Sort by similarity, descending.
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_n]

    def get_context_string(self, query_embedding: list, top_n: int = 4) -> str:
        """Build a `Related Memory:` block ready to splice into a system prompt.

        Drops least-similar results until the block fits within a 4000-char
        budget so retrieval can never crowd the user message out of the
        context window.
        """
        results = self.search(query_embedding, top_n)
        if not results:
            return ""
        lines = ["\n\nRelated Memory:"]
        for i, result in enumerate(results, start=1):
            text = result["entry"].get("text", "")
            similarity = result["similarity"]
            lines.append(f"{text} (similarity: {similarity:.3f})")
        context_str = "\n".join(lines)
        # Trim from the bottom (least similar first) until we fit budget.
        while len(context_str) > 4000 and len(lines) > 1:
            lines.pop()
            context_str = "\n".join(lines)

        return context_str

vector_db = VectorDB()
