"""Frozen Phase 7D D3 reporting from competition ranks and CL is_a."""

from collections import deque
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

TOP_K = 5
MAX_GAP = Decimal("0.05")


@dataclass(frozen=True)
class Candidate:
    identity: str
    score: Decimal
    rank: int


@dataclass(frozen=True)
class Mapping:
    name: str
    cl: str
    relation: str


UNMAPPED = Mapping("", "", "unmapped")


@dataclass(frozen=True)
class Pair:
    competitor: Candidate
    reason: str
    common: tuple = ()
    representations: tuple = ()
    parent: Candidate | None = None
    ancestor_close: bool = False


@dataclass(frozen=True)
class Decision:
    leaders: tuple
    original: Candidate | None
    final: Candidate | None
    selected: Pair | None
    reason: str
    pairs: tuple = ()
    best_proposals: tuple = ()


class Ontology:
    def __init__(self, terms, edges):
        parents = {term: set() for term in terms}
        for child, parent in edges:
            if parent not in parents:
                raise ValueError(f"Missing CL parent {parent}")
            parents[child].add(parent)
        self.terms = terms
        self.parents = {term: tuple(sorted(p)) for term, p in parents.items()}

        @lru_cache(maxsize=None)
        def strict(term):
            return frozenset(self.parents[term]).union(*(strict(p) for p in self.parents[term]))

        self.ancestors = {term: strict(term) for term in terms}
        self.common = lru_cache(maxsize=None)(self._common)

    def _common(self, first, second):
        return self.most_specific(self.ancestors[first] & self.ancestors[second])

    def most_specific(self, terms):
        less_specific = set().union(*(self.ancestors[term] for term in terms))
        return tuple(sorted(set(terms) - less_specific))

    def path(self, child, ancestor):
        """Return a deterministic shortest witness path through direct is_a edges."""
        if child not in self.ancestors or (ancestor != child and ancestor not in self.ancestors[child]):
            return ()
        queue = deque([(child,)])
        seen = {child}
        while queue:
            trail = queue.popleft()
            if trail[-1] == ancestor:
                return trail
            for parent in self.parents[trail[-1]]:
                if parent not in seen:
                    seen.add(parent)
                    queue.append((*trail, parent))
        raise AssertionError((child, ancestor))


def score_order(candidate):
    return (-candidate.score, candidate.identity)


def relative_gap(leader, other):
    return (leader.score - other.score) / leader.score


def close(leader, other, delta):
    return leader.score - other.score <= delta * leader.score


def examine(leader, competitor, mappings, ontology, equivalents):
    if not close(leader, competitor, MAX_GAP):
        return Pair(competitor, "subtype_outside_gap")
    a, b = (mappings.get(c.identity, UNMAPPED).cl for c in (leader, competitor))
    if not (a and b):
        return Pair(competitor, "missing_mapping")
    if a == b:
        return Pair(competitor, "shared_anchor")
    if a in ontology.ancestors[b] or b in ontology.ancestors[a]:
        return Pair(competitor, "nested_anchors")
    common = ontology.common(*sorted((a, b)))
    if not common:
        return Pair(competitor, "no_shared_ancestor")
    represented = (ontology.ancestors[a] & ontology.ancestors[b]) & equivalents.keys()
    supported = ontology.most_specific(
        {cl for cl in represented if any(c.score > 0 for c in equivalents[cl])}
    )
    representations = tuple(sorted((c for cl in represented for c in equivalents[cl]), key=score_order))
    if not supported:
        return Pair(competitor, "no_supported_common_ancestor", common, representations)
    if len(supported) > 1:
        return Pair(competitor, "ambiguous_supported_ancestor", common, representations)
    best = min((c for c in equivalents[supported[0]] if c.score > 0), key=lambda c: (c.rank, c.identity))
    return Pair(competitor, "qualifies", common, representations, best, close(leader, best, MAX_GAP))


def decide(candidates, mappings, ontology):
    """Use frozen ranks and scores. Each decision has at most one selected pair."""
    candidates = tuple(candidates)
    ranked = sorted((c for c in candidates if c.rank == 1 and c.score.is_finite()), key=score_order)
    leaders = tuple(c.identity for c in ranked)
    if not leaders:
        return Decision(leaders, None, None, None, "no_scoreable_candidate")
    if ranked[0].score <= 0:
        return Decision(leaders, None, None, None, "non_positive_maximum")
    if len(leaders) != 1:
        return Decision(leaders, None, None, None, "unresolved_leading_tie")
    leader = ranked[0]
    shortlist = sorted(
        (c for c in candidates if 1 < c.rank <= TOP_K and c.score.is_finite()), key=score_order
    )
    equivalents = {}
    for candidate in shortlist:
        mapping = mappings.get(candidate.identity, UNMAPPED)
        if mapping.relation == "equivalent":
            equivalents.setdefault(mapping.cl, []).append(candidate)
    pairs = tuple(examine(leader, c, mappings, ontology, equivalents) for c in shortlist)
    proposals = [p for p in pairs if p.reason == "qualifies"]
    if not proposals:
        return Decision(leaders, leader, leader, None, "no_qualifying_competitor", pairs)
    best_rank = min(p.competitor.rank for p in proposals)
    tied = tuple(p for p in proposals if p.competitor.rank == best_rank)
    concepts = ontology.most_specific({mappings[p.parent.identity].cl for p in tied})
    if len(concepts) != 1:
        return Decision(leaders, leader, leader, None, "incomparable_tied_proposals", pairs, tied)
    chosen = min(
        (p for p in tied if mappings[p.parent.identity].cl == concepts[0]),
        key=lambda p: p.competitor.identity,
    )
    return Decision(leaders, leader, chosen.parent, chosen, "broadened", pairs, tied)
