"""Three-way validation for severity.py and episodes.py.

WHAT LEG 3 IS, AND WHAT IT IS NOT
---------------------------------
For classify_severity there is no library that classifies traffic conflicts.
Leg 3 is the published threshold table (Pawar et al. 2022, §2), encoded as
_SEVERITY_TABLE independently of the implementation's if-chain. The docstring
of the test says so: it agrees with a *re-reading of the spec*, not with an
independent oracle.

For collapse_episodes there is no library either. Leg 2 uses itertools.groupby
at two levels (pair, then gap-run id from itertools.accumulate). Leg 3 uses
dict-of-lists and numpy.split. Both rest on trusted primitives (itertools,
numpy) but neither is a library that implements episode collapsing.

  classify_severity        impl | bisect re-derivation | published table
  severity_counts          impl | pure loop             | collections.Counter
  collapse_episodes        impl | groupby+accumulate    | dict+numpy.split
  episode_severity_counts  impl | Counter over _rank    | Counter over table

KNOWN RISK: episode_severity_counts' leg 2 does NOT call ConflictEpisode.severity()
(body unavailable at write time). It re-derives from min_ttc_s and max_drac_ms2
directly. If leg 1 disagrees with legs 2 and 3, then episode.severity() maps
fields differently than classify_severity(min_ttc_s, max_drac_ms2) — investigate,
do not patch the test.
"""
from __future__ import annotations

import bisect
import itertools
import math
from collections import Counter, defaultdict

import numpy as np
import pytest

from surrogate_safety_abm.analysis import episodes, severity
from surrogate_safety_abm.analysis.episodes import ConflictEpisode
from surrogate_safety_abm.analysis.severity import Severity
from surrogate_safety_abm.simulation.recorder import ConflictEvent
from tests._three_way import assert_three_way_agree

SAFE, SLIGHT, SERIOUS = 0, 1, 2

# Published thresholds (Pawar et al. 2022). Binary-exact where possible.
_SEVERITY_TABLE = (
    (1.5, None, None, SERIOUS),
    (None, None, 3.0, SERIOUS),
    (3.0, None, None, SLIGHT),
    (None, None, None, SAFE),
)


def severity_table(ttc_s, drac_ms2):
    for ttc_lt, _unused, drac_ge, value in _SEVERITY_TABLE:
        if ttc_lt is not None and ttc_s < ttc_lt:
            return value
        if drac_ge is not None and drac_ms2 >= drac_ge:
            return value
        if ttc_lt is None and drac_ge is None:
            return value
    raise AssertionError("unreachable")


def _rank_expression(ttc_s, drac_ms2):
    """Different control flow from the impl: bisect on a threshold list."""
    if drac_ms2 >= 3.0:
        return SERIOUS
    return (SERIOUS, SLIGHT, SAFE)[bisect.bisect_right([1.5, 3.0], ttc_s)]


def _ev(ttc_s, drac_ms2, *, t=0.0, a="A", b="B", dist=5.0):
    return ConflictEvent(time_s=t, agent_a=a, agent_b=b,
                         ttc_s=float(ttc_s), drac_ms2=float(drac_ms2),
                         distance_m=float(dist))


def _norm(a, b):
    return tuple(sorted((a, b)))


_CODE = {Severity.SAFE: SAFE, Severity.SLIGHT: SLIGHT, Severity.SERIOUS: SERIOUS}


# ── classify_severity ────────────────────────────────────────────────────────

# Tightest representable boundaries around 1.5 and 3.0 (binary-exact values)
TTC_GRID = [
    0.0, 1.25,
    math.nextafter(1.5, 0.0), 1.5, math.nextafter(1.5, 2.0),
    2.5,
    math.nextafter(3.0, 0.0), 3.0, math.nextafter(3.0, 4.0),
    10.0,
]
DRAC_GRID = [
    0.0, 1.5,
    math.nextafter(3.0, 0.0), 3.0, math.nextafter(3.0, 4.0),
    10.0,
]
CASES = [(t, d) for t in TTC_GRID for d in DRAC_GRID]


def test_severity_constants_pinned_to_spec():
    """Guard against a silent edit of the module constants."""
    assert severity.TTC_SERIOUS_THRESHOLD_S == 1.5
    assert severity.TTC_SLIGHT_THRESHOLD_S == 3.0
    assert severity.DRAC_CRITICAL_THRESHOLD_MS2 == 3.0


@pytest.mark.three_way
def test_classify_severity_three_way():
    leg1 = [_CODE[severity.classify_severity(_ev(t, d))] for t, d in CASES]
    leg2 = [_rank_expression(t, d) for t, d in CASES]
    leg3 = [severity_table(t, d) for t, d in CASES]
    assert_three_way_agree(leg1, leg2, leg3, rtol=0.0, atol=0.0,
        labels=("classify_severity", "bisect_rank", "published table"))


# ── severity_counts ──────────────────────────────────────────────────────────

@pytest.mark.three_way
def test_severity_counts_three_way():
    events = [_ev(t, d) for t, d in CASES]
    counts = severity.severity_counts(events)
    leg1 = [counts[Severity.SAFE], counts[Severity.SLIGHT], counts[Severity.SERIOUS]]

    loop = {SAFE: 0, SLIGHT: 0, SERIOUS: 0}
    for ev in events:
        loop[_rank_expression(ev.ttc_s, ev.drac_ms2)] += 1
    leg2 = [loop[SAFE], loop[SLIGHT], loop[SERIOUS]]

    counter = Counter(severity_table(ev.ttc_s, ev.drac_ms2) for ev in events)
    leg3 = [counter[SAFE], counter[SLIGHT], counter[SERIOUS]]

    assert_three_way_agree(leg1, leg2, leg3, rtol=0.0, atol=0.0,
        labels=("severity_counts", "pure_loop", "Counter"))


def test_severity_counts_empty_and_all_safe():
    empty = severity.severity_counts([])
    assert [empty[Severity.SAFE], empty[Severity.SLIGHT], empty[Severity.SERIOUS]] == [0, 0, 0]

    safe_only = severity.severity_counts([_ev(10.0, 0.5) for _ in range(7)])
    assert [safe_only[Severity.SAFE], safe_only[Severity.SLIGHT], safe_only[Severity.SERIOUS]] == [7, 0, 0]


# ── collapse_episodes ────────────────────────────────────────────────────────

def _events_for_collapse():
    """Out of order; one pair reversed; one gap of exactly max_gap_s (joins);
    one gap of 0.7 (splits)."""
    return [
        _ev(2.0, 1.0, t=0.8, a="B", b="A", dist=5.0),
        _ev(5.0, 0.5, t=0.0, a="A", b="B", dist=9.0),
        _ev(3.0, 0.2, t=0.4, a="A", b="C", dist=7.0),
        _ev(4.0, 0.8, t=0.3, a="A", b="B", dist=8.0),
        _ev(1.0, 1.5, t=1.5, a="A", b="B", dist=4.0),
        _ev(2.5, 0.3, t=0.1, a="A", b="C", dist=6.0),
    ]


def _aggregate(evs):
    return [evs[0].time_s, evs[-1].time_s,
            min(e.ttc_s for e in evs), max(e.drac_ms2 for e in evs),
            min(e.distance_m for e in evs), len(evs)]


def _flatten(grouped):
    pairs = sorted({p for p, _ in grouped})
    index = {p: i for i, p in enumerate(pairs)}
    out = []
    for pair, evs in grouped:
        out.extend([index[pair], *_aggregate(evs)])
    return np.array(out, dtype=float)


def _impl_vector(eps):
    pairs = sorted({(e.agent_a, e.agent_b) for e in eps})
    index = {p: i for i, p in enumerate(pairs)}
    out = []
    for e in eps:
        out.extend([index[(e.agent_a, e.agent_b)],
                    e.start_time_s, e.end_time_s,
                    e.min_ttc_s, e.max_drac_ms2, e.min_distance_m,
                    e.event_count])
    return np.array(out, dtype=float)


def _groupby_accumulate(events, max_gap_s):
    """itertools.groupby at two levels: pair, then gap-run id."""
    normalised = sorted(((_norm(ev.agent_a, ev.agent_b), ev) for ev in events),
                        key=lambda p: (p[0], p[1].time_s))
    grouped = []
    for pair, group in itertools.groupby(normalised, key=lambda p: p[0]):
        evs = [e for _, e in group]
        if len(evs) == 1:
            grouped.append((pair, evs))
            continue
        times = [e.time_s for e in evs]
        breaks = [times[i] - times[i - 1] > max_gap_s for i in range(1, len(times))]
        ids = list(itertools.accumulate([0] + [1 if b else 0 for b in breaks]))
        for _, chunk in itertools.groupby(zip(ids, evs), key=lambda x: x[0]):
            grouped.append((pair, [e for _, e in chunk]))
    return grouped


def _dict_npsplit(events, max_gap_s):
    """dict-of-lists for pairing; numpy.split on the gap boolean."""
    by_pair = defaultdict(list)
    for ev in events:
        by_pair[_norm(ev.agent_a, ev.agent_b)].append(ev)
    grouped = []
    for pair in sorted(by_pair):
        evs = sorted(by_pair[pair], key=lambda e: e.time_s)
        if len(evs) == 1:
            grouped.append((pair, evs))
            continue
        times = np.array([e.time_s for e in evs])
        breaks = np.diff(times) > max_gap_s
        split_idx = np.concatenate(([0], np.flatnonzero(breaks) + 1, [len(evs)]))
        for i in range(len(split_idx) - 1):
            grouped.append((pair, evs[split_idx[i]:split_idx[i + 1]]))
    return grouped


@pytest.mark.three_way
def test_collapse_episodes_three_way():
    events = _events_for_collapse()
    eps = episodes.collapse_episodes(events, max_gap_s=0.5)
    leg1 = _impl_vector(eps)
    leg2 = _flatten(_groupby_accumulate(events, 0.5))
    leg3 = _flatten(_dict_npsplit(events, 0.5))
    assert_three_way_agree(leg1, leg2, leg3, rtol=0.0, atol=0.0,
        labels=("collapse_episodes", "groupby+accumulate", "dict+numpy.split"))


def test_collapse_episodes_empty():
    assert episodes.collapse_episodes([], max_gap_s=0.5) == []


def test_collapse_episodes_single():
    eps = episodes.collapse_episodes([_ev(2.0, 1.0, t=0.0)], max_gap_s=0.5)
    assert len(eps) == 1
    assert eps[0].event_count == 1


def test_collapse_episodes_duplicate_timestamps_join():
    events = [_ev(2.0, 1.0, t=1.0), _ev(2.0, 1.0, t=1.0), _ev(2.0, 1.0, t=1.0)]
    eps = episodes.collapse_episodes(events, max_gap_s=0.0)
    assert len(eps) == 1
    assert eps[0].event_count == 3


def test_collapse_episodes_zero_gap_splits_distinct_times():
    events = [_ev(2.0, 1.0, t=0.0), _ev(2.0, 1.0, t=1.0)]
    eps = episodes.collapse_episodes(events, max_gap_s=0.0)
    assert len(eps) == 2


def test_collapse_episodes_rejects_negative_gap():
    with pytest.raises(ValueError):
        episodes.collapse_episodes(_events_for_collapse(), max_gap_s=-0.1)


# ── episode_severity_counts ──────────────────────────────────────────────────

def _eps():
    return [
        ConflictEpisode(agent_a="A", agent_b="B", start_time_s=0.0, end_time_s=1.0,
                        min_ttc_s=0.5, max_drac_ms2=2.0, min_distance_m=5.0, event_count=3),
        ConflictEpisode(agent_a="A", agent_b="C", start_time_s=0.0, end_time_s=1.0,
                        min_ttc_s=2.0, max_drac_ms2=1.0, min_distance_m=7.0, event_count=2),
        ConflictEpisode(agent_a="B", agent_b="C", start_time_s=0.0, end_time_s=1.0,
                        min_ttc_s=5.0, max_drac_ms2=0.5, min_distance_m=9.0, event_count=1),
        ConflictEpisode(agent_a="A", agent_b="D", start_time_s=0.0, end_time_s=1.0,
                        min_ttc_s=2.5, max_drac_ms2=4.0, min_distance_m=6.0, event_count=1),
    ]


@pytest.mark.three_way
def test_episode_severity_counts_three_way():
    eps = _eps()
    counts = episodes.episode_severity_counts(eps)
    leg1 = [counts[Severity.SAFE], counts[Severity.SLIGHT], counts[Severity.SERIOUS]]

    c2 = Counter(_rank_expression(ep.min_ttc_s, ep.max_drac_ms2) for ep in eps)
    leg2 = [c2[SAFE], c2[SLIGHT], c2[SERIOUS]]

    c3 = Counter(severity_table(ep.min_ttc_s, ep.max_drac_ms2) for ep in eps)
    leg3 = [c3[SAFE], c3[SLIGHT], c3[SERIOUS]]

    assert_three_way_agree(leg1, leg2, leg3, rtol=0.0, atol=0.0,
        labels=("episode_severity_counts", "Counter via bisect", "Counter via table"))


def test_episode_severity_counts_empty():
    counts = episodes.episode_severity_counts([])
    assert [counts[Severity.SAFE], counts[Severity.SLIGHT], counts[Severity.SERIOUS]] == [0, 0, 0]
