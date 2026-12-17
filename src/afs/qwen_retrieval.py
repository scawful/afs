"""Offline Qwen3 retrieval on Apple Silicon. No endpoint or Hub resolution."""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

from .embeddings import QWEN3_QUERY_INSTRUCTION
from .hybrid_search import HybridSearchHit

EMBEDDING = "Qwen3-Embedding-0.6B"
RERANKER = "Qwen3-Reranker-0.6B"
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based "
    'on the Query and the Instruct provided. Note that the answer can only be "yes" '
    'or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: Given a search query, retrieve relevant passages that answer the query\n"
    "<Query>: "
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _device(mx):
    requested = os.getenv("AFS_QWEN_DEVICE", "auto")
    if requested not in {"auto", "cpu", "gpu"}:
        raise ValueError("AFS_QWEN_DEVICE must be auto, cpu, or gpu")
    if requested == "cpu":
        return mx.cpu
    if mx.is_available(mx.gpu):
        return mx.gpu
    if requested == "gpu":
        raise RuntimeError("AFS_QWEN_DEVICE=gpu requires an available MLX GPU")
    return mx.cpu


MLX_INT8 = {"bits": 8, "group_size": 64, "mode": "affine"}


class _Encoder:
    def __init__(self, folder: Path, *, compact: bool = False) -> None:
        for name in ("config.json", "model.safetensors", "tokenizer.json"):
            if not (folder / name).is_file():
                raise RuntimeError(f"Missing local Qwen file: {folder / name}")
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if (
            config.get("model_type") != "qwen3"
            or not config.get("tie_word_embeddings")
            or config.get("quantization_config")
            or (config.get("quantization") is not None and (
                not compact or config["quantization"] != MLX_INT8
            ))
            or config.get("hidden_size") != 1024
        ):
            raise ValueError(f"Expected supported tied Qwen3 0.6B weights in {folder}")
        try:
            import mlx.core as mx
            from mlx_embeddings.utils import load_model
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise RuntimeError("Local Qwen requires mlx-embeddings and tokenizers") from exc
        self.mx = mx
        self.device = _device(mx)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        if compact:
            # Cap temporary allocations retained during lazy weight conversion.
            mx.set_cache_limit(64 * 1024**2)
        with mx.stream(self.device):
            self.model = load_model(folder, lazy=True)
            # Keep CPU and one-shot inference at reference precision.
            dtype = mx.float16 if compact and self.device == mx.gpu else mx.float32
            self.precision = "int8" if config.get("quantization") else (
                "float16" if dtype == mx.float16 else "float32"
            )
            self.model.set_dtype(dtype)
            mx.eval(self.model.parameters())

    def tokens(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def vector(self, text: str) -> list[float]:
        with self.mx.stream(self.device):
            ids = self.tokens(text)[:256]
            if not ids:
                raise ValueError("Empty Qwen input")
            return list(self.model(self.mx.array([ids])).text_embeds[0].tolist())

    def relevance(self, query: str, document: str) -> float:
        mx = self.mx
        # Truncate fields separately so a long question cannot displace the
        # entire passage or the assistant suffix.
        ids = (
            self.tokens(PREFIX + query[:1024])[:160]
            + self.tokens("\n<Document>: " + document)[:256]
            + self.tokens(SUFFIX)
        )
        with mx.stream(self.device):
            hidden = self.model(mx.array([ids])).last_hidden_state[0, -1]
            # Qwen3 0.6B ties the LM head to the input embeddings. Project only
            # the two answer tokens, without materializing the full vocabulary.
            answers = [self.tokenizer.token_to_id(word) for word in ("no", "yes")]
            weights = self.model.model.embed_tokens(mx.array(answers))
            return float(mx.softmax(weights @ hidden)[1].item())


def rank_files(hits: list[HybridSearchHit], limit: int) -> list[HybridSearchHit]:
    """Select distinct file matches without loading either model."""

    # Take a single passage per file before spending CPU on repeated matches.
    # Preserve strong BM25 matches even when path and project signals
    # repeatedly reward the same prefix in a large source tree.
    def priority(hit: HybridSearchHit) -> float:
        return sum(
            weight / (4 + hit.signals[name]["rank"])
            for name, weight in (
                ("text", 2),
                ("semantic", 2),
                ("exact", 2),
                ("symbol", 1),
                ("path", 1),
            )
            if name in hit.signals
        )

    unique: dict[str, HybridSearchHit] = {}
    for hit in sorted(hits, key=priority, reverse=True):
        unique.setdefault(hit.source_path, hit)
    return [replace(hit, score=priority(hit)) for hit in list(unique.values())[:limit]]


class QwenRetrieval:
    """Lazy local encoders, optionally retained by the shortlist worker."""

    _afs_embedding_provider = "local-qwen"
    _afs_embedding_model = EMBEDDING
    _afs_embedding_dimension = 1024
    _afs_embedding_query_instruction = QWEN3_QUERY_INSTRUCTION

    def __init__(self, *, compact: bool = False) -> None:
        self.compact = compact
        self.root = Path(os.getenv("AFS_QWEN_ROOT") or "~/models/qwen-retrieval").expanduser()

    @cached_property
    def embedding(self) -> _Encoder:
        return _Encoder(self.root / EMBEDDING, compact=self.compact)

    @cached_property
    def reranker(self) -> _Encoder:
        return _Encoder(self.root / RERANKER, compact=self.compact)

    def __call__(self, text: str) -> list[float]:
        return self.embedding.vector(text)

    def passage_vector(self, text: str) -> list[float]:
        return self(text)

    def query_vector(self, query: str) -> list[float]:
        return self.embedding.vector(f"{QWEN3_QUERY_INSTRUCTION} {query}")

    @staticmethod
    def worker_enabled() -> bool:
        default = "1" if os.getenv("AFS_ROOT") else "0"
        return sys.platform == "darwin" and os.getenv("AFS_QWEN_WORKER", default) == "1"

    @classmethod
    def preload(cls) -> None:
        if cls.worker_enabled():
            from .qwen_worker import preload

            preload()

    def rank(
        self,
        query: str,
        hits: list[HybridSearchHit],
        limit: int,
        *,
        indexed: bool,
        ranked: bool = False,
    ) -> list[HybridSearchHit]:
        candidates = hits[:12] if ranked else rank_files(hits, 12)
        if not candidates:
            return []
        # Full semantic search already owns an encoder for index/query vectors.
        # Keep that path in-process to avoid loading a second embedding model.
        if not indexed and self.worker_enabled():
            from .qwen_worker import rank_remote

            return rank_remote(query, candidates, limit)
        return self._rank_candidates(query, candidates, limit, indexed=indexed)

    def _rank_candidates(
        self, query: str, candidates: list[HybridSearchHit], limit: int, *, indexed: bool,
        reranker_only: bool = False,
        check_pressure: Callable[[], None] | None = None,
        before_rerank: Callable[[], None] | None = None,
    ) -> list[HybridSearchHit]:
        vectors = None if indexed or reranker_only else self.query_vector(query)
        selected: list[tuple[float, HybridSearchHit]] = []
        for rank, hit in enumerate(candidates, 1):
            signals = dict(hit.signals)
            signals["first_pass"] = {"rank": rank, "score": hit.score}
            score = hit.score
            if vectors is not None:
                if check_pressure:
                    check_pressure()
                text = f"{hit.relative_path}\n{hit.text_preview}"
                import numpy as np

                score = float(np.dot(vectors, self.passage_vector(text)))
                if not math.isfinite(score):
                    raise ValueError("Non-finite Qwen embedding score")
                signals["qwen_embedding"] = {"score": score}
            selected.append((score, replace(hit, signals=signals)))
        # Packet coverage can reorder lexical candidates independently of score.
        if not reranker_only:
            selected.sort(key=lambda pair: -pair[0])
        # The cross-encoder cannot recover a good lexical match dropped by
        # vector filtering. Fuse both ranks before trimming the candidate pool.
        shortlist = []
        for position, (_, hit) in enumerate(selected, 1):
            if vectors is not None:
                hit.signals["qwen_embedding"]["rank"] = position
            lexical_rank = hit.signals["first_pass"]["rank"]
            shortlist.append((1 / (4 + position) + 1 / (4 + lexical_rank), hit))
        shortlist.sort(key=lambda pair: -pair[0])
        if before_rerank:
            before_rerank()
        results = []
        for position, (_, hit) in enumerate(shortlist[: max(6, limit)], 1):
            doc = f"{hit.relative_path}\n{hit.text_preview}"
            if check_pressure:
                check_pressure()
            relevance = self.reranker.relevance(query, doc)
            if not 0 <= relevance <= 1:
                raise ValueError("Invalid Qwen relevance score")
            reranker_signal: dict[str, Any] = {"input_rank": position, "score": relevance}
            if reranker_only:
                reranker_signal["mode"] = "reranker-only"
            hit.signals["qwen_reranker"] = reranker_signal
            results.append(replace(hit, score=relevance))
        # Combine ranks, since raw model probabilities and retrieval scores
        # have unrelated scales. Break ties in favor of the cross-encoder.
        fused = []
        for rank, hit in enumerate(sorted(results, key=lambda hit: -hit.score), 1):
            hit.signals["qwen_reranker"]["rank"] = rank
            score = 1 / (4 + rank) + 1 / (4 + hit.signals["first_pass"]["rank"])
            fused.append(replace(hit, score=score))
        return sorted(fused, key=lambda hit: -hit.score)[:limit]
