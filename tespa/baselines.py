"""Fit and evaluate the common event-set reporting rule for baseline rankings."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MAX_EVENTS = 10


def load_gold(path, num_entities):
    """Group forward (s, r, o, t) facts into distinct relation–object pairs."""
    gold = defaultdict(set)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                subject, relation, obj, timestamp = map(int, line.split()[:4])
                if min(subject, relation, obj) < 0 or max(subject, obj) >= num_entities:
                    raise ValueError("Fact contains an out-of-range ID")
                gold[subject, timestamp].add(relation * num_entities + obj)
    if not gold:
        raise ValueError("Expected at least one known-active query")
    return gold


def load_rankings(path, gold):
    """Align an NPZ of keys, IDs and scores to all known-active gold queries."""
    with np.load(path, allow_pickle=False) as archive:
        keys = archive["keys"]
        ids = archive["ids"][:, :MAX_EVENTS]
        scores = archive["scores"][:, :MAX_EVENTS].astype(np.float64)
        available = archive["available"] if "available" in archive else (ids >= 0).sum(axis=1)
    order = [tuple(map(int, key)) for key in keys]
    if len(set(order)) != len(order) or set(order) != set(gold):
        raise ValueError("Ranking keys must cover each known-active query exactly once")
    if keys.shape != (len(order), 2) or ids.shape != (len(order), MAX_EVENTS) or scores.shape != ids.shape:
        raise ValueError("Expected (subject, timestamp) keys and ten ranking slots per query")
    if not np.issubdtype(ids.dtype, np.integer) or available.shape != (len(order),):
        raise ValueError("Expected integer pair IDs and one candidate count per query")
    if np.any((available < 0) | (available > MAX_EVENTS) | (available != np.floor(available))):
        raise ValueError("Invalid candidate support")

    supported = np.arange(MAX_EVENTS) < available[:, None]
    live_ids = np.where(supported, ids, -1)
    sorted_ids = np.sort(live_ids, axis=1)
    duplicate = (sorted_ids[:, 1:] == sorted_ids[:, :-1]) & (sorted_ids[:, 1:] >= 0)
    if np.any(ids[supported] < 0) or np.any(duplicate) or not np.isfinite(scores[supported]).all():
        raise ValueError("Supported candidates must be distinct, valid and finite")
    if np.any((scores[:, 1:] > scores[:, :-1] + 1e-12) & supported[:, 1:]):
        raise ValueError("Candidate scores must be ranked in decreasing order")
    # Sparse INFER reports only supported candidates. Padding has no metric effect.
    scores[~supported] = -np.inf
    matches = np.array([[int(pair) in gold[key] for pair in row]
                        for key, row in zip(order, live_ids, strict=True)], dtype=np.int64)
    prefix_hits = matches.cumsum(axis=1)
    gold_sizes = np.array([len(gold[key]) for key in order], dtype=np.int64)
    return keys, scores, available.astype(np.int64), prefix_hits, gold_sizes


def report_sizes(scores, available, rule):
    """Apply the fixed-k or score-threshold rule capped by candidate support."""
    value = rule["value"]
    if rule["kind"] == "fixed" and int(value) == value and 1 <= value <= MAX_EVENTS:
        return np.minimum(available, int(value))
    if rule["kind"] == "threshold" and np.isfinite(value):
        return np.minimum(available, np.maximum(1, (scores >= value).sum(axis=1)))
    raise ValueError("Expected a fixed k in 1–10 or a finite score threshold")


def per_query_f1(prefix_hits, gold_sizes, sizes):
    """Return hits and F1, including zero F1 when a query reports no pairs."""
    rows = np.arange(len(sizes))
    hits = np.where(sizes > 0, prefix_hits[rows, np.maximum(0, sizes - 1)], 0)
    return hits, 2 * hits / (sizes + gold_sizes)


def fit_rule(scores, available, prefix_hits, gold_sizes, calibration_mask):
    """Select by calibration F1, then smaller output size, then fixed k."""
    if not calibration_mask.any():
        raise ValueError("No queries match the designated calibration timestamps")
    sample = scores[calibration_mask]
    finite = sample[np.isfinite(sample)]
    thresholds = np.unique(np.quantile(finite, np.linspace(0, 1, 101))) if finite.size else []
    rules = [{"kind": "fixed", "value": k} for k in range(1, MAX_EVENTS + 1)]
    rules.extend({"kind": "threshold", "value": float(value)} for value in thresholds)

    def criterion(rule):
        sizes = report_sizes(scores, available, rule)
        _, f1 = per_query_f1(prefix_hits, gold_sizes, sizes)
        return f1[calibration_mask].mean(), -sizes[calibration_mask].mean(), rule["kind"] == "fixed"

    return max(rules, key=criterion)


def load_decisions(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        name = next((name for name in ("own_k", "sizes", "k") if name in archive), None)
        if name is None:
            raise ValueError("Decision NPZ must contain own_k, sizes or k")
        source = archive["keys"]
        sizes = archive[name]
    if source.shape != keys.shape or sizes.shape != (len(keys),) or not np.issubdtype(sizes.dtype, np.integer):
        raise ValueError("Expected exactly one integer decision for each query")
    lookup = dict(zip(map(tuple, source), sizes, strict=True))
    if len(lookup) != len(keys) or set(lookup) != set(map(tuple, keys)):
        raise ValueError("Decision keys do not match ranking keys")
    return np.array([lookup[tuple(key)] for key in keys], dtype=np.int64)


def evaluate(ranking, sizes):
    keys, _, available, prefix_hits, gold_sizes = ranking
    if sizes.shape != available.shape or np.any((sizes < 0) | (sizes > available)):
        raise ValueError("Reported length exceeds the available candidate prefix")
    hits, f1 = per_query_f1(prefix_hits, gold_sizes, sizes)
    return {
        "queries": len(keys),
        "gold_events": int(gold_sizes.sum()),
        "predicted_events": int(sizes.sum()),
        "hits": int(hits.sum()),
        "precision": float((hits / np.maximum(sizes, 1)).mean()),
        "recall": float((hits / gold_sizes).mean()),
        "f1": float(f1.mean()),
        "micro_f1": float(2 * hits.sum() / (sizes.sum() + gold_sizes.sum())),
        "mean_k": float(sizes.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-entities", type=int, required=True)
    parser.add_argument("--test-ranking", type=Path, required=True)
    parser.add_argument("--test-facts", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decisions", type=Path, help="Replay an exported decision NPZ.")
    mode.add_argument("--rule", type=Path, help="Apply a previously selected JSON rule.")
    mode.add_argument("--valid-ranking", type=Path, help="Fit the reporting rule on validation data.")
    parser.add_argument("--valid-facts", type=Path)
    parser.add_argument("--calibration-timestamps", type=int, nargs="+")
    args = parser.parse_args()
    test = load_rankings(args.test_ranking, load_gold(args.test_facts, args.num_entities))
    rule = None
    if args.decisions:
        sizes = load_decisions(args.decisions, test[0])
    else:
        if args.rule:
            document = json.loads(args.rule.read_text(encoding="utf-8"))
            rule = document.get("rule", document.get("selection", document))
        else:
            if not args.valid_facts or not args.calibration_timestamps:
                parser.error("Fitting requires --valid-facts and the registered --calibration-timestamps.")
            valid = load_rankings(args.valid_ranking, load_gold(args.valid_facts, args.num_entities))
            rule = fit_rule(*valid[1:], np.isin(valid[0][:, 1], args.calibration_timestamps))
        sizes = report_sizes(test[1], test[2], rule)
    print(json.dumps({"rule": rule, **evaluate(test, sizes)}, indent=2))


if __name__ == "__main__":
    main()
