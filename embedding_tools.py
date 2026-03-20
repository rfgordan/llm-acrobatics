import numpy as np
from numpy.linalg import norm
from scipy.spatial import cKDTree
import gensim.downloader as api


class Embeddings:
    """Word embedding operations in the original vector space."""

    def __init__(self, model_name="glove-wiki-gigaword-100"):
        self.model = api.load(model_name)
        print(f"Loaded {len(self.model)} vectors of dimension {self.model.vector_size}")

    def vec(self, word):
        """Get the embedding vector for a word."""
        return self.model[word]

    def nearest(self, vector, n=10, exclude=None):
        """Find the n nearest words to a vector."""
        exclude = set(exclude or [])
        results = self.model.similar_by_vector(vector, topn=n + len(exclude))
        return [(w, round(s, 4)) for w, s in results if w not in exclude][:n]

    def diff(self, word_a, word_b):
        """Compute the direction from word_b to word_a (a - b)."""
        return self.vec(word_a) - self.vec(word_b)

    def midpoint(self, *words):
        """Average of multiple word vectors."""
        return np.mean([self.vec(w) for w in words], axis=0)

    def lerp(self, word_a, word_b, t):
        """Linear interpolation between two words. t=0 gives a, t=1 gives b."""
        return self.vec(word_a) * (1 - t) + self.vec(word_b) * t

    def slerp(self, word_a, word_b, t):
        """Spherical interpolation between two words. Traces the great circle arc."""
        a = self.vec(word_a) if isinstance(word_a, str) else word_a
        b = self.vec(word_b) if isinstance(word_b, str) else word_b
        a_norm = a / norm(a)
        b_norm = b / norm(b)
        omega = np.arccos(np.clip(np.dot(a_norm, b_norm), -1.0, 1.0))
        if omega < 1e-10:
            return a_norm
        return (np.sin((1 - t) * omega) / np.sin(omega) * a_norm
                + np.sin(t * omega) / np.sin(omega) * b_norm)

    def similarity(self, word_a, word_b):
        """Cosine similarity between two words."""
        return round(float(self.model.similarity(word_a, word_b)), 4)


class UMAPEmbeddings:
    """Word embedding operations in UMAP-projected space."""

    def __init__(self, embeddings, n_components=10, random_state=42):
        import umap

        self._embeddings = embeddings
        self._vocab = embeddings.model.index_to_key
        self._word_to_idx = {w: i for i, w in enumerate(self._vocab)}

        reducer = umap.UMAP(n_components=n_components, metric="cosine",
                            random_state=random_state)
        self._projected = reducer.fit_transform(embeddings.model.vectors)
        self._tree = cKDTree(self._projected)

        print(f"Projected {len(self._vocab)} words to {n_components}d UMAP space")

    def vec(self, word):
        """Get a word's coordinates in UMAP space."""
        return self._projected[self._word_to_idx[word]]

    def nearest(self, point, n=10, exclude=None):
        """Find nearest words to a point in UMAP space."""
        exclude = set(exclude or [])
        dists, idxs = self._tree.query(point, k=n + len(exclude))
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)
        return [(self._vocab[i], round(d, 4)) for d, i in zip(dists, idxs)
                if i < len(self._vocab) and self._vocab[i] not in exclude][:n]

    def lerp(self, word_a, word_b, t):
        """Interpolate between two words in UMAP space."""
        return self.vec(word_a) * (1 - t) + self.vec(word_b) * t


def walk(interp_fn, nearest_fn, word_a, word_b, steps=7, n=3, exclude=None):
    """Walk between two words, printing nearest neighbors at each step."""
    exclude = set(exclude or [])
    exclude |= {word_a, word_b}
    for t in np.linspace(0, 1, steps):
        result = nearest_fn(interp_fn(word_a, word_b, t), n=n, exclude=exclude)
        labels = [w for w, _ in result]
        print(f"  t={t:.2f}  {labels}")
