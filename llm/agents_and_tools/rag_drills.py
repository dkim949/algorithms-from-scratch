"""Small, offline RAG mechanics: chunk, rank, route, and cite public toy text."""

from dataclasses import dataclass
from math import hypot, isfinite
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str


DOCUMENTS = """## Camera loans
The library lends a compact camera for two days.
### Return
Bring the camera back to the library desk.
## Observatory access
The astronomy club offers telescope training before the roof opens.
## Library hours
The library desk closes at six on Saturday."""


def split_headings(markdown: str) -> List[Chunk]:
    """Split at H2 outside matching code fences; H3 stays inside its parent."""
    chunks = []
    title, lines, fence = "Preamble", [], None

    def flush():
        body = "\n".join(lines).strip()
        if body:
            chunks.append(Chunk(f"c{len(chunks) + 1}", title, body))

    for line in markdown.splitlines():
        marker = re.match(r"^ {0,3}([~]{3,}|[\x60]{3,})(.*)$", line)
        if marker:
            marks, rest = marker.groups()
            if fence is None:
                fence = (marks[0], len(marks))
            elif marks[0] == fence[0] and len(marks) >= fence[1] and not rest.strip():
                fence = None
            lines.append(line)
            continue
        heading = re.match(r"^ {0,3}##[ \t]+(.+?)\s*$", line)
        if heading and fence is None:
            flush()
            title, lines = heading.group(1), [line]
        else:
            lines.append(line)
    flush()
    return chunks


STOP = {"a", "an", "the", "at", "what", "is", "can", "may", "i", "to", "for", "does"}


def tokens(text: str):
    return set(re.findall(r"[^\W_]+", text.casefold())) - STOP


def lexical(query: str, chunks: Iterable[Chunk]) -> List[Tuple[str, float]]:
    """Rank by distinct query-term overlap, excluding zeros."""
    query_set = tokens(query)
    scores = [(c.id, float(len(query_set & tokens(c.title + " " + c.text)))) for c in chunks]
    return sorted(((key, score) for key, score in scores if score), key=lambda x: (-x[1], x[0]))


def retrieve_or_abstain(query: str, chunks: Iterable[Chunk], min_terms: int = 2):
    """Fixed bounded workflow: read once, return evidence or abstain."""
    if min_terms < 1:
        raise ValueError("min_terms must be positive")
    candidates = lexical(query, chunks)
    evidence = [key for key, score in candidates if score >= min_terms][:2]
    return {"status": "retrieved" if evidence else "abstain", "evidence_ids": evidence}


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """cos = dot(left/||left||, right/||right||); reject undefined comparisons."""
    if not left or len(left) != len(right):
        raise ValueError("nonempty vectors must have equal dimension")
    if not all(isfinite(x) for seq in (left, right) for x in seq):
        raise ValueError("vectors must be finite")
    a, b = hypot(*left), hypot(*right)
    if a == 0 or b == 0:
        raise ValueError("cosine is undefined for zero vectors")
    if not isfinite(a) or not isfinite(b):
        raise ValueError("vector magnitude overflow")
    return sum((x / a) * (y / b) for x, y in zip(left, right))


def dense(query_vector: Sequence[float], vectors: Dict[str, Sequence[float]]):
    """An exhaustive tiny dense baseline, not a vector database."""
    return sorted(((key, cosine(query_vector, vec)) for key, vec in vectors.items()),
                  key=lambda x: (-x[1], x[0]))


def rrf(rankings: Iterable[Sequence[str]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal rank fusion sums 1 / (k + one-based rank) across retrievers."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


# Hand-authored evidence links, not an extracted knowledge graph.
RELATIONS = (
    ("camera", "library", "loan desk", "c1"),
    ("telescope", "observatory", "astronomy", "c2"),
    ("library", "Saturday", "opening hours", "c3"),
)


def graph_evidence(entities: Iterable[str], topics: Iterable[str], mode: str = "hybrid"):
    """Tiny dual-scope illustration. No model extraction, summaries or generation."""
    if mode not in {"local", "global", "hybrid"}:
        raise ValueError("unknown graph mode")
    e = {x.casefold() for x in entities}
    t = {x.casefold() for x in topics}
    local, broad = [], []
    for left, right, topic, key in RELATIONS:
        if e & {left.casefold(), right.casefold()}:
            local.append(key)
        if topic.casefold() in t:
            broad.append(key)
    if mode == "local":
        return local
    if mode == "global":
        return broad
    return list(dict.fromkeys(local + broad))


def reciprocal_rank(ranking: Sequence[str], gold: str) -> float:
    return next((1.0 / i for i, key in enumerate(ranking, 1) if key == gold), 0.0)
