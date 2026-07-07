"""P1-3: step-text -> embedding pipeline feeding the M4 item layer.

Requirements from the execution doc: a recorded embedding model version,
batch embedding with a disk cache (no repeated compute/API calls), and
idempotence — the same input corpus always produces the same vectors.

Default backend is TF-IDF + truncated SVD (``tfidf-svd-v1``): pure
sklearn, fully offline, deterministic given (corpus, dim, seed). It is a
*placeholder-quality* semantic space — fine for wiring and identifiability
work; swap in a neural/API backend for the paper runs by implementing the
same two-method protocol (``backend_id`` property + ``fit_transform``).
Embeddings are cached per (backend_id, corpus_sha1) so a swapped backend
never collides with stale vectors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..schemas import Trajectory


class TfidfSvdEmbedder:
    """Deterministic offline embedder: word+char TF-IDF -> truncated SVD."""

    def __init__(self, dim: int = 32, seed: int = 0):
        self.dim, self.seed = dim, seed

    @property
    def backend_id(self) -> str:
        return f"tfidf-svd-v1(dim={self.dim},seed={self.seed})"

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion

        min_df = 2 if len(texts) >= 50 else 1   # tiny corpora keep all terms
        vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=min_df,
                                     sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4),
                                     min_df=min_df, sublinear_tf=True)),
        ])
        X = vec.fit_transform(texts)
        k = min(self.dim, X.shape[1] - 1, X.shape[0] - 1)
        if k < 1:                             # degenerate corpus (<= 2 texts)
            return np.zeros((len(texts), self.dim))
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        Z = svd.fit_transform(X)
        if k < self.dim:                      # tiny corpora: zero-pad
            Z = np.hstack([Z, np.zeros((Z.shape[0], self.dim - k))])
        # unit-scale so the item layer's weight prior is comparable across
        # backends
        norm = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.clip(norm, 1e-9, None)


class EmbeddingPipeline:
    """Embed unique step texts once, cache to disk, fill Step.embedding."""

    def __init__(self, backend=None, cache_dir: str | Path = "data/emb_cache"):
        self.backend = backend or TfidfSvdEmbedder()
        self.cache_dir = Path(cache_dir)

    # -- corpus-level embedding with cache ---------------------------------
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return (len(texts), dim) vectors; identical texts share a vector."""
        uniq = sorted(set(texts))
        corpus_key = hashlib.sha1(
            (self.backend.backend_id + "\x00"
             + "\x00".join(uniq)).encode()).hexdigest()
        cache = self.cache_dir / f"{corpus_key}.npz"

        if cache.exists():
            z = np.load(cache)["Z"]
        else:
            z = self.backend.fit_transform(uniq)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, Z=z)
            (self.cache_dir / f"{corpus_key}.meta.json").write_text(json.dumps(
                {"backend": self.backend.backend_id, "n_texts": len(uniq)}))
        index = {t: i for i, t in enumerate(uniq)}
        return z[[index[t] for t in texts]]

    def cache_hit(self, texts: list[str]) -> bool:
        uniq = sorted(set(texts))
        corpus_key = hashlib.sha1(
            (self.backend.backend_id + "\x00"
             + "\x00".join(uniq)).encode()).hexdigest()
        return (self.cache_dir / f"{corpus_key}.npz").exists()

    # -- trajectory-level convenience ---------------------------------------
    def embed_trajectories(self, trajs: list[Trajectory]) -> list[Trajectory]:
        """Fill ``Step.embedding`` in place (and return the list)."""
        texts = [s.text for t in trajs for s in t.steps]
        Z = self.embed_texts(texts)
        i = 0
        for t in trajs:
            for s in t.steps:
                s.embedding = [float(x) for x in Z[i]]
                i += 1
        return trajs
