"""Vector store indexing for RAG (Phase 10).

Wraps ChromaDB for document chunk storage and cosine-similarity retrieval.
Optionally fuses BM25 keyword scores with embedding scores (hybrid mode).
"""

from __future__ import annotations

import logging

from rta.config import get_config

logger = logging.getLogger(__name__)


class VectorStore:
    """Chunk embeddings stored in a ChromaDB collection.

    When ``bm25_hybrid`` is enabled in config, :meth:`query` fuses
    cosine-similarity scores from ChromaDB with BM25 keyword scores
    via reciprocal rank fusion (RRF).  This helps with placeholder-heavy
    redacted text where exact token matches matter.
    """

    def __init__(self, doc_hash: str, chunks: list[dict]) -> None:
        self.doc_hash = doc_hash
        self.chunks = chunks
        self._collection = None
        self._embedder = None
        self._bm25 = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            cfg = get_config()
            model_name = cfg.rag.embed_model
            self._embedder = SentenceTransformer(model_name)
            logger.debug("Loaded embedding model %s", model_name)
        return self._embedder

    def _get_collection(self):
        if self._collection is not None:
            return self._collection

        import chromadb

        cfg = get_config()
        persist_dir = str(cfg.paths.cache) + "/chroma"
        client = chromadb.PersistentClient(path=persist_dir)
        name = f"doc_{self.doc_hash[:16]}"
        self._collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() == 0:
            self._index_chunks()
        return self._collection

    def _get_bm25(self):
        """Build the BM25 index (lazy, cached)."""
        if self._bm25 is not None:
            return self._bm25

        from rank_bm25 import BM25Okapi

        tokenized = [c["text"].lower().split() for c in self.chunks]
        self._bm25 = BM25Okapi(tokenized)
        logger.debug("Built BM25 index over %d chunks", len(self.chunks))
        return self._bm25

    def _index_chunks(self) -> None:
        embedder = self._get_embedder()
        texts = [c["text"] for c in self.chunks]
        embeddings = embedder.encode(texts).tolist()
        ids = [str(c["chunk_id"]) for c in self.chunks]
        self._collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
        )
        logger.info("Indexed %d chunks into ChromaDB", len(texts))

    def _query_bm25(self, question: str, top_k: int) -> list[tuple[int, float]]:
        """Return (chunk_index, bm25_score) pairs sorted by score descending."""
        bm25 = self._get_bm25()
        tokens = question.lower().split()
        scores = bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return ranked[:top_k]

    def query(self, question: str, top_k: int = 4) -> list[dict]:
        """Retrieve *top_k* chunks most similar to *question*.

        If ``bm25_hybrid`` is enabled, fuses embedding and BM25 results
        using reciprocal rank fusion (RRF, k=60).
        """
        cfg = get_config()
        use_hybrid = getattr(cfg.rag, "bm25_hybrid", False)

        embedder = self._get_embedder()
        q_embedding = embedder.encode([question]).tolist()
        collection = self._get_collection()

        n = min(top_k, len(self.chunks))
        if n == 0:
            return []

        if not use_hybrid:
            # Pure embedding retrieval
            results = collection.query(
                query_embeddings=q_embedding,
                n_results=n,
            )
            return self._format_results(results)

        # --- Hybrid: RRF fusion of embedding + BM25 ---
        # Fetch more candidates from each source for better fusion
        fetch_k = min(top_k * 3, len(self.chunks))

        # Embedding results
        emb_results = collection.query(
            query_embeddings=q_embedding,
            n_results=fetch_k,
        )

        # BM25 results
        bm25_ranked = self._query_bm25(question, fetch_k)

        # Reciprocal rank fusion (k=60 is the standard constant)
        rrf_k = 60
        chunk_scores: dict[int, float] = {}

        # Score embedding results by rank
        for rank, doc_id_str in enumerate(emb_results["ids"][0]):
            chunk_id = int(doc_id_str)
            chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        # Score BM25 results by rank
        for rank, (chunk_idx, _bm25_score) in enumerate(bm25_ranked):
            chunk_id = self.chunks[chunk_idx]["chunk_id"]
            chunk_scores[chunk_id] = chunk_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank + 1)

        # Sort by fused score and take top_k
        ranked = sorted(chunk_scores.items(), key=lambda x: -x[1])[:n]

        # Build result dicts
        retrieved: list[dict] = []
        chunk_by_id = {c["chunk_id"]: c for c in self.chunks}
        for chunk_id, rrf_score in ranked:
            chunk = chunk_by_id.get(chunk_id)
            if chunk:
                retrieved.append(
                    {
                        "chunk_id": chunk_id,
                        "text": chunk["text"],
                        "distance": 1.0 - rrf_score,  # Lower = better (like cosine distance)
                    }
                )

        logger.debug("Hybrid retrieval: %d results (embedding + BM25 RRF)", len(retrieved))
        return retrieved

    def _format_results(self, results: dict) -> list[dict]:
        """Convert ChromaDB query results to our dict format."""
        retrieved: list[dict] = []
        for i, doc_id in enumerate(results["ids"][0]):
            retrieved.append(
                {
                    "chunk_id": int(doc_id),
                    "text": results["documents"][0][i],
                    "distance": (results["distances"][0][i] if results.get("distances") else None),
                }
            )
        return retrieved
