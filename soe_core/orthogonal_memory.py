from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

ROLES = ("PA", "OA", "AIA", "EA")


def deterministic_hash_embed(texts: Sequence[str], dim: int = 384) -> np.ndarray:
    """Fast, offline deterministic embedder for unit tests (no model download)."""
    vectors = np.zeros((len(texts), dim), dtype=np.float64)
    for row_idx, text in enumerate(texts):
        tokens = text.lower().split()
        if not tokens:
            continue
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vectors[row_idx, idx] += sign
        norm = np.linalg.norm(vectors[row_idx])
        if norm > 0:
            vectors[row_idx] /= norm
    return vectors


@dataclass
class RetrievedDoc:
    role: str
    doc_id: str
    text: str
    score: float


class OrthogonalRoleMemory:
    def __init__(
        self,
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        rank_per_role: int = 16,
    ) -> None:
        self.embed_fn = embed_fn or deterministic_hash_embed
        self.rank_per_role = rank_per_role
        self.role_bases: Dict[str, np.ndarray] = {}          # U_r: (d, k_r)
        self.role_docs: Dict[str, List[Tuple[str, str]]] = {}
        self.role_proj_vecs: Dict[str, np.ndarray] = {}      # (n_docs, d) projected into U_r

    @classmethod
    def with_sentence_transformer(
        cls,
        model_name: str = "BAAI/bge-small-en-v1.5",
        rank_per_role: int = 16,
    ) -> "OrthogonalRoleMemory":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)

        def _embed(texts: Sequence[str]) -> np.ndarray:
            arr = model.encode(list(texts), normalize_embeddings=True)
            return np.asarray(arr, dtype=np.float64)

        return cls(embed_fn=_embed, rank_per_role=rank_per_role)

    def fit(self, corpora: Dict[str, List[Tuple[str, str]]]) -> None:
        """
        corpora: { "PA": [(doc_id, text), ...], "OA": [...], "AIA": [...], "EA": [...] }
        Constructs strictly mutually orthogonal bases U_r via re-orthogonalized block QR.
        """
        q_used: np.ndarray | None = None

        for role in ROLES:
            docs = corpora.get(role, [])
            if not docs:
                raise ValueError(f"Corpus for role '{role}' cannot be empty.")

            self.role_docs[role] = docs
            texts = [t for _, t in docs]
            E = np.asarray(self.embed_fn(texts), dtype=np.float64)  # (n_docs, d)
            M = E.T  # (d, n_docs)
            d = M.shape[0]

            if q_used is None:
                q_used = np.zeros((d, 0), dtype=np.float64)

            # Double Gram-Schmidt projection out of previously locked subspaces
            M_perp = M - q_used @ (q_used.T @ M)
            M_perp = M_perp - q_used @ (q_used.T @ M_perp)

            # Thin SVD to capture the dominant orthogonal directions for this role
            U, s, _ = np.linalg.svd(M_perp, full_matrices=False)
            valid = int(np.sum(s > 1e-10))
            k = min(self.rank_per_role, valid)
            if k == 0:
                raise RuntimeError(f"Role '{role}' has zero orthogonal rank remaining.")

            U_r = U[:, :k]
            # Final re-orthogonalization pass + thin QR for machine-precision orthonormality
            U_r = U_r - q_used @ (q_used.T @ U_r)
            U_r, _ = np.linalg.qr(U_r, mode="reduced")

            self.role_bases[role] = U_r
            q_used = np.hstack([q_used, U_r])

            # Store each role document strictly inside its own subspace: P_r @ e = U_r (U_r^T e)
            coords = E @ U_r               # (n_docs, k)
            proj_vecs = coords @ U_r.T     # (n_docs, d)
            self.role_proj_vecs[role] = proj_vecs

    def project_query(self, role: str, query: str) -> np.ndarray:
        role = role.upper()
        U_r = self.role_bases[role]
        q = np.asarray(self.embed_fn([query]), dtype=np.float64)[0]  # (d,)
        return U_r @ (U_r.T @ q)

    def retrieve(self, role: str, query: str, top_k: int = 3) -> List[RetrievedDoc]:
        role = role.upper()
        q_proj = self.project_query(role, query)
        q_norm = np.linalg.norm(q_proj)

        doc_vecs = self.role_proj_vecs[role]
        scores = np.zeros(len(doc_vecs), dtype=np.float64)
        if q_norm > 1e-12:
            doc_norms = np.linalg.norm(doc_vecs, axis=1)
            denom = np.maximum(doc_norms * q_norm, 1e-12)
            scores = (doc_vecs @ q_proj) / denom

        top_idx = np.argsort(-scores)[:top_k]
        return [
            RetrievedDoc(
                role=role,
                doc_id=self.role_docs[role][i][0],
                text=self.role_docs[role][i][1],
                score=float(scores[i]),
            )
            for i in top_idx
        ]

    def cross_role_orthogonality_error(self) -> Dict[Tuple[str, str], float]:
        errors: Dict[Tuple[str, str], float] = {}
        for i, r_i in enumerate(ROLES):
            for r_j in ROLES[i + 1 :]:
                err = float(np.linalg.norm(self.role_bases[r_i].T @ self.role_bases[r_j], "fro"))
                errors[(r_i, r_j)] = err
        return errors

    def cross_role_leakage_score(self, query_role: str, query: str, target_role: str) -> float:
        """Dot product of query projected into query_role against target_role's stored subspace."""
        q_proj = self.project_query(query_role, query)
        target_vecs = self.role_proj_vecs[target_role.upper()]
        return float(np.max(np.abs(target_vecs @ q_proj)))