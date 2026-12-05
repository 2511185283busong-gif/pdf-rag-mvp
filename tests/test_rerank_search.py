from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from context_builder import build_context_from_chunks  # noqa: E402
from rerank_search import encode_passages, rerank_chunks, retrieve_candidates  # noqa: E402


CHUNKS = [
    {"chunk_id": "c0", "chunk_index": 0, "text": "apples", "source_pages": [1], "page_range": "1"},
    {"chunk_id": "c1", "chunk_index": 1, "text": "bananas", "source_pages": [2], "page_range": "2"},
]


class FakeEmbedder:
    """Maps texts mentioning apples or bananas to fixed unit vectors."""

    def __init__(self) -> None:
        self.calls: list[object] = []

    def vector(self, text: str) -> np.ndarray:
        return np.array([1.0, 0.0] if "apple" in text else [0.0, 1.0], dtype=np.float32)

    def encode(self, texts: object, **kwargs: object) -> np.ndarray:
        self.calls.append(texts)
        if isinstance(texts, str):
            return self.vector(texts)
        return np.stack([self.vector(text) for text in texts])


class FakeReranker:
    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        return [2.0 if text[:4] in query else -1.0 for query, text in pairs]


def fail_to_load(*args: object) -> None:
    raise AssertionError("a loaded model was passed, so nothing should be loaded")


class StoredVectorTests(unittest.TestCase):
    def test_stored_vectors_skip_encoding_the_chunks(self) -> None:
        embedder = FakeEmbedder()
        stored = encode_passages(embedder, CHUNKS)
        embedder.calls.clear()

        candidates, _ = retrieve_candidates(
            CHUNKS, "bananas?", "unused", 2, True, model=embedder, passage_vectors=stored
        )

        self.assertEqual(embedder.calls, ["query: bananas?"])
        self.assertEqual([item["chunk"]["chunk_id"] for item in candidates], ["c1", "c0"])

    def test_passages_are_prefixed_for_the_e5_model(self) -> None:
        embedder = FakeEmbedder()

        encode_passages(embedder, CHUNKS)

        self.assertEqual(embedder.calls, [["passage: apples", "passage: bananas"]])

    def test_vector_count_must_match_the_chunks(self) -> None:
        with self.assertRaises(ValueError):
            retrieve_candidates(
                CHUNKS, "q", "unused", 2, True,
                model=FakeEmbedder(), passage_vectors=np.zeros((1, 2), dtype=np.float32),
            )


class LoadedModelTests(unittest.TestCase):
    @patch("rerank_search.load_rerank_model", side_effect=fail_to_load)
    @patch("rerank_search.load_embedding_model", side_effect=fail_to_load)
    def test_given_models_are_used_instead_of_loading(self, *_: object) -> None:
        result = rerank_chunks(
            CHUNKS, "apples?", top_k=1, candidate_k=2, embedding_model="e",
            rerank_model="r", snippet_chars=50,
            embedder=FakeEmbedder(), reranker=FakeReranker(),
        )

        self.assertEqual([item["chunk_id"] for item in result["results"]], ["c0"])
        self.assertEqual(result["results"][0]["rerank_score"], 2.0)

    def test_context_can_be_built_from_chunks_in_memory(self) -> None:
        result = build_context_from_chunks(
            CHUNKS, "bananas?", top_k=2, candidate_k=2, embedding_model="e",
            rerank_model="r", max_context_chars=3000, max_chunk_chars=1200,
            embedder=FakeEmbedder(), reranker=FakeReranker(),
        )

        self.assertEqual([source["chunk_id"] for source in result["sources"]], ["c1", "c0"])
        self.assertIn("bananas", result["prompt"])

    def test_no_chunks_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            rerank_chunks([], "q", 1, 1, "e", "r", 50, embedder=FakeEmbedder(), reranker=FakeReranker())


if __name__ == "__main__":
    unittest.main()
