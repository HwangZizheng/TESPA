"""Strict-past history, relation hurdle estimates, and query event counts."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HALVES = (7, 60)
NEG_DRAWS = 12
REG = 0.001


class DecayedHistory:
    """Observed active subject-days, row occurrences and row sizes, with lazy subject decay."""
    def __init__(self, ne, nr, half):
        self.nr = nr
        self.half = half
        self.age = np.zeros(ne, dtype=int)
        self.exposure = np.zeros(ne)
        self.masses = np.zeros((ne, nr, 2), dtype=np.float32)
        self.global_mass = np.zeros((nr, 2))
        self.global_days = 0.
        self.previous_step = 0

    def advance(self, step, subjects):
        # Move the sufficient statistics to the current observed time bin.
        factor = np.exp2(-(step - self.age[subjects])/self.half)
        self.masses[subjects] *= factor[:, None, None]
        self.exposure[subjects] *= factor
        self.age[subjects] = step
        self.global_mass *= np.exp2(-(step-self.previous_step)/self.half)
        self.global_days *= np.exp2(-(step-self.previous_step)/self.half)
        self.previous_step = step

    def retrieve(self, step, subjects):
        self.advance(step, subjects)
        local_hits, local_counts = np.moveaxis(self.masses[subjects], -1, 0)
        global_hits, global_counts = self.global_mass.T
        # The one-query global prior distributes a nonzero probability across every registered row.
        global_support = (global_hits + 1/self.nr) / (self.global_days + 1)
        global_extra = (global_counts - global_hits + .25) / (global_hits + 1)
        global_total = (global_counts.sum()+1.5)/(self.global_days+1)
        days = self.exposure[subjects]
        support = (local_hits + 5*global_support) / (days[:, None] + 5)
        extra = (local_counts-local_hits + 3*global_extra) / (local_hits+3)
        total = (local_counts.sum(1) + 5*global_total) / (days+5)
        distinct = (local_hits.sum(1) + 5*global_support.sum()) / (days+5)
        return dict(days=days, hits=local_hits, support=np.clip(support, 1e-9, 1-1e-9),
                    extra=np.maximum(extra, 1e-6), total=total, distinct=distinct,
                    global_support=global_support, global_extra=global_extra)

    def update(self, subjects, rows):
        present = rows > 0
        self.masses[subjects, :, 0] += present
        self.masses[subjects, :, 1] += rows
        self.exposure[subjects] += 1
        self.global_mass[:, 0] += present.sum(0)
        self.global_mass[:, 1] += rows.sum(0)
        self.global_days += len(subjects)


def log_odds(p):
    p = np.clip(p, 1e-9, 1-1e-9)
    return np.log(p) - np.log1p(-p)


def features(recent, slow, qi, ri):
    local = [log_odds(h['support'][qi, ri]) for h in (recent, slow)]
    excess = [np.log(h['extra'][qi, ri]) for h in (recent, slow)]
    return np.column_stack((
        *local, *excess, np.log1p(slow['hits'][qi, ri]), np.log1p(slow['days'][qi]),
        log_odds(slow['global_support'][ri]), np.log(slow['global_extra'][ri]),
        np.log(recent['total'][qi]), np.log(slow['total'][qi]), np.log(slow['distinct'][qi]),
    )).astype(np.float32)


def subject_features(recent, slow):
    return np.column_stack([f(h[field]) for h in (recent, slow)
                            for field, f in [('days', np.log1p), ('total', np.log), ('distinct', np.log)]])


@dataclass
class Regression:
    objective: str
    center: np.ndarray
    scale: np.ndarray
    params: np.ndarray

    def predict(self, X, offset):
        shift = X @ (self.params[1:]/self.scale)
        linear = shift + self.params[0] - self.center @ (self.params[1:]/self.scale) + offset
        if self.objective == 'bernoulli':
            return expit(linear)
        return np.exp(np.minimum(linear, 20))


def _fit_regression(X, y, w, offset, family):
    X = np.asarray(X, dtype=np.float64)
    center = np.average(X, axis=0, weights=w)
    X -= center
    scale = np.maximum(np.sqrt(np.average(X**2, axis=0, weights=w)), .05)
    X /= scale
    # Scaling by positive mass keeps the default ridge comparable for rare and common row targets.
    norm = max((y*w).sum(), 1.)
    def loss(b):
        linear = b[0] + X @ b[1:] + offset
        if family == 'bernoulli':
            values = np.logaddexp(0, linear) - y*linear
            grad = expit(linear) - y
        else:
            mean = np.exp(np.minimum(linear, 20))
            values = mean * (1+np.maximum(linear-20, 0)) - y*linear
            grad = mean - y
        v = np.dot(w, values)/norm + REG/2 * np.dot(b[1:], b[1:])
        grad = grad*w/norm
        return v, np.r_[grad.sum(), grad @ X + REG*b[1:]]
    res = minimize(loss, np.zeros(X.shape[1]+1), method='L-BFGS-B', jac=True,
                   options={'maxiter':150, 'ftol':1e-10, 'gtol':1e-6})
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f'{family} fit failed: {res.message}')
    return Regression(family, center, scale, res.x)


def _append_fields(storage, **fields):
    for name, arr in fields.items():
        storage[name].append(arr)


def count_targets(triples, num_relations):
    """Count distinct objects for each observed subject and relation."""
    facts = np.unique(triples, axis=0)
    subjects, inverse = np.unique(facts[:, 0], return_inverse=True)
    counts = np.zeros((len(subjects), num_relations), dtype=np.int32)
    np.add.at(counts, (inverse, facts[:, 1]), 1)
    return subjects, counts, facts


class RelationEstimator:
    """History-based relation weights and a separate total event-count estimate."""

    def __init__(self, num_entities, num_relations):
        self.num_entities = num_entities
        self.num_relations = num_relations
        self._states = [DecayedHistory(num_entities, num_relations, half) for half in HALVES]
        self._step = 0

    def _history(self, subjects):
        return [state.retrieve(self._step, subjects) for state in self._states]

    def observe(self, subjects, counts):
        for state in self._states:
            state.advance(self._step, subjects)
            state.update(subjects, counts)
        self._step += 1

    def fit(self, observations, seed):
        """Fit on complete training snapshots, using history before each one."""
        samples = defaultdict(list)
        rng = np.random.default_rng(seed)
        for subjects, counts in observations:
            recent, slow = self._history(subjects)
            positive_queries, positive_relations = np.where(counts > 0)
            negative_queries = np.repeat(np.arange(len(subjects)), NEG_DRAWS)
            negative_relations = rng.integers(self.num_relations, size=len(negative_queries))
            absent = counts[negative_queries, negative_relations] == 0
            query_ids = np.r_[positive_queries, negative_queries[absent]]
            relation_ids = np.r_[positive_relations, negative_relations[absent]]
            weights = np.ones(len(query_ids), dtype=np.float32)
            weights[len(positive_queries):] = self.num_relations / NEG_DRAWS
            _append_fields(
                samples,
                row_features=features(recent, slow, query_ids, relation_ids),
                weights=weights,
                row_counts=counts[query_ids, relation_ids],
                subject_features=subject_features(recent, slow),
                subject_counts=counts.sum(axis=1) - 1,
                subject_offset=np.log(np.maximum(slow["total"] - 1, 1e-6)),
            )
            self.observe(subjects, counts)

        if not samples:
            raise ValueError("Relation estimation requires at least one training snapshot.")
        data = {name: np.concatenate(parts) for name, parts in samples.items()}
        del samples
        x, y, weights = data["row_features"], data["row_counts"], data["weights"]
        positive = y > 0
        self.support = _fit_regression(x, positive.astype(float), weights, x[:, 1].astype(float), "bernoulli")
        self.excess = _fit_regression(x[positive], y[positive] - 1, np.ones(positive.sum()),
                                      x[positive, 3].astype(float), "poisson")
        self.total_excess = _fit_regression(data["subject_features"], data["subject_counts"],
                                            np.ones(len(data["subject_counts"])),
                                            data["subject_offset"], "poisson")

    def predict(self, subjects):
        recent, slow = self._history(subjects)
        query_ids = np.repeat(np.arange(len(subjects)), self.num_relations)
        relation_ids = np.tile(np.arange(self.num_relations), len(subjects))
        x = features(recent, slow, query_ids, relation_ids)
        shape = (len(subjects), self.num_relations)
        support = self.support.predict(x, x[:, 1]).reshape(shape)
        # A known-active subject has at least one active relation in expectation.
        support /= np.minimum(1.0, support.sum(axis=1, keepdims=True))
        multiplier = 1 + self.excess.predict(x, x[:, 3]).reshape(shape)
        relation_weights = np.minimum(self.num_entities, support * multiplier)
        expected_count = 1 + self.total_excess.predict(
            subject_features(recent, slow), np.log(np.maximum(slow["total"] - 1, 1e-6)),
        )
        return relation_weights.astype(np.float32).astype(np.float64), expected_count.astype(np.float32)
