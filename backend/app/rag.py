"""Embedding, indexing and retrieval over the policy docs."""
import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from .chunking import load_policies
from .config import settings

log = logging.getLogger("rag")

# bge models are trained with this instruction on the *query* side only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Stable namespace so re-ingesting overwrites points instead of duplicating them.
_NS = uuid.UUID("6f1c2f0e-5b1a-4c5e-9a53-0d6f8c1a7e11")

_embedder: TextEmbedding | None = None
_qdrant: QdrantClient | None = None

# Requests are served from worker threads. Without these locks, several first requests arriving
# together each see "not loaded yet" and each load their own ~230 MB copy of the model, which is
# enough to run a 512 MB host out of memory.
_init_lock = threading.Lock()
_embed_lock = threading.Lock()


@dataclass
class Hit:
    score: float
    doc: str
    title: str
    section: str
    tier: str
    text: str


def embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        with _init_lock:
            if _embedder is None:  # check again: another thread may have finished loading while we waited
                _embedder = TextEmbedding(model_name=settings.embedding_model, cache_dir=settings.embedding_cache_dir or None)
    return _embedder


def qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        with _init_lock:
            if _qdrant is None:
                if settings.qdrant_url:
                    _qdrant = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=20)
                else:
                    _qdrant = QdrantClient(path=settings.qdrant_local_path)
    return _qdrant


def _ensure_tier_index(q: QdrantClient) -> None:
    """Qdrant Cloud can refuse to filter on a payload field that has no index
    ("Index required but not found"). Local mode never complained, so this only
    shows up once you move to a hosted cluster. Creating an index that already
    exists is harmless, so we do it on every boot."""
    try:
        q.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name="tier",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception:
        log.warning("Could not create the tier payload index; tier-filtered search may fail", exc_info=True)


def ingest(recreate: bool = False) -> int:
    chunks = load_policies(Path(settings.policies_dir))
    if not chunks:
        raise RuntimeError(f"No policy files found in {settings.policies_dir}")

    q = qdrant()
    name = settings.qdrant_collection
    if recreate and q.collection_exists(name):
        q.delete_collection(name)

    vectors = [v.tolist() for v in embedder().embed([c.text for c in chunks])]

    if not q.collection_exists(name):
        q.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )

    _ensure_tier_index(q)

    q.upsert(
        collection_name=name,
        points=[
            models.PointStruct(
                id=str(uuid.uuid5(_NS, c.chunk_id)),
                vector=vec,
                payload={"doc": c.doc, "title": c.title, "section": c.section, "tier": c.tier, "text": c.text},
            )
            for c, vec in zip(chunks, vectors)
        ],
    )
    return len(chunks)


def ensure_index() -> int:
    """Index on first boot if the collection is missing or empty. Cheap no-op after that."""
    q = qdrant()
    name = settings.qdrant_collection
    if q.collection_exists(name):
        count = q.count(name).count
        if count > 0:
            _ensure_tier_index(q)
            return count
    return ingest()


def embed_query(query: str) -> list[float]:
    """One embedding at a time. On a small host the CPU can't run them in parallel any faster,
    and every extra concurrent inference holds its own working memory."""
    with _embed_lock:
        return next(iter(embedder().embed([QUERY_PREFIX + query]))).tolist()


def _search(query: str, k: int, tiers: list[str] | None = None) -> list[Hit]:
    vec = embed_query(query)
    flt = None
    if tiers:
        flt = models.Filter(must=[models.FieldCondition(key="tier", match=models.MatchAny(any=tiers))])
    result = qdrant().query_points(
        collection_name=settings.qdrant_collection,
        query=vec,
        query_filter=flt,
        limit=k,
        with_payload=True,
    )
    return [Hit(score=round(p.score, 4), **p.payload) for p in result.points]


async def retrieve(query: str, k: int | None = None, tiers: list[str] | None = None) -> list[Hit]:
    # fastembed and qdrant-client are synchronous; keep them off the event loop
    # so one slow search doesn't stall every other streaming connection.
    return await asyncio.to_thread(_search, query, k or settings.rag_top_k, tiers)
