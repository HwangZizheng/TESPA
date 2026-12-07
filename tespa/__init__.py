"""TESPA training and prediction over chronologically ordered event snapshots."""

import numpy as np

from .backbone import Backbone, TOP_K, rank_candidates
from .event_selection import EventSelector, prefix_f1
from .relation_estimation import RelationEstimator, count_targets

__all__ = ["Backbone", "TESPA"]


class TESPA:
    """Forecast relation-object sets for subjects known to be active."""

    def __init__(self, backbone: Backbone):
        self._backbone = backbone
        self._num_entities = backbone.num_entities
        self._num_relations = backbone.num_relations
        if (min(self._num_entities, self._num_relations) < 1
                or self._num_entities * self._num_relations < TOP_K):
            raise ValueError("The backbone must provide a vocabulary with at least ten pairs.")
        self._relations = RelationEstimator(self._num_entities, self._num_relations)
        self._selector = None
        self._last_observed = None

    @classmethod
    def fit(cls, backbone: Backbone, train, validation, *, seed=16112026):
        """Fit on training and calibration snapshots with a frozen backbone.

        Each input yields (integer timestamp, nonempty array of integer
        (subject, relation, object) triples). Feed observed snapshots from the
        beginning of training through the end of validation in chronological
        order. Use a backbone whose temporal history starts empty.
        """
        model = cls(backbone)

        def training_observations():
            for timestamp, triples in train:
                triples = model._snapshot(timestamp, triples)
                subjects, counts, _ = count_targets(triples, model._num_relations)
                yield subjects, counts
                model._record_backbone(timestamp, triples)

        model._relations.fit(training_observations(), seed)
        scores, expected_counts, timestamps, utilities = [], [], [], []
        for index, (timestamp, triples) in enumerate(validation):
            triples = model._snapshot(timestamp, triples)
            if index < 10:
                # The query list gives the active subjects. Score before reading their targets.
                subjects = np.unique(triples[:, 0])
                candidates, values, expected = model._rank(timestamp, subjects)
            subjects, counts, facts = count_targets(triples, model._num_relations)
            if index < 10:
                pair_ids = facts[:, 1] * model._num_entities + facts[:, 2]
                boundaries = np.searchsorted(facts[:, 0], subjects[1:])
                utilities.append(prefix_f1(candidates, np.split(pair_ids, boundaries)))
                scores.append(values)
                expected_counts.append(expected)
                timestamps.append(np.full(len(subjects), timestamp))
            model._record_backbone(timestamp, triples)
            model._relations.observe(subjects, counts)
        if len(timestamps) < 2:
            raise ValueError("Fitting requires at least two chronological validation snapshots.")
        model._selector = EventSelector.fit(np.concatenate(scores), np.concatenate(expected_counts),
                                            np.concatenate(timestamps), np.concatenate(utilities))
        return model

    def _check_time(self, timestamp):
        if not isinstance(timestamp, (int, np.integer)):
            raise ValueError("Timestamps must be integer identifiers.")
        if self._last_observed is not None and timestamp <= self._last_observed:
            raise ValueError("The timestamp must follow all previously observed snapshots.")

    def _snapshot(self, timestamp, triples):
        self._check_time(timestamp)
        triples = np.asarray(triples)
        if (triples.ndim != 2 or triples.shape[1] != 3 or not len(triples)
                or triples.dtype.kind not in "iu"):
            raise ValueError("A snapshot must contain integer (subject, relation, object) triples.")
        limits = np.asarray([self._num_entities, self._num_relations, self._num_entities])
        if (triples < 0).any() or (triples >= limits).any():
            raise ValueError("An entity or relation ID is outside the backbone vocabulary.")
        return triples.astype(np.int64, copy=False)

    def _record_backbone(self, timestamp, triples):
        self._backbone.observe(int(timestamp), triples)
        self._last_observed = int(timestamp)

    def _rank(self, timestamp, subjects):
        weights, expected = self._relations.predict(subjects)
        ids, scores = rank_candidates(self._backbone, subjects, int(timestamp), weights)
        return ids, scores, expected

    def predict(self, timestamp, subjects):
        """Return one array of 1-10 (relation, object) pairs per active subject."""
        if self._selector is None:
            raise RuntimeError("Fit TESPA before predicting.")
        self._check_time(timestamp)
        subjects = np.asarray(subjects)
        if subjects.ndim != 1:
            raise ValueError("Supply a one-dimensional array of subject IDs.")
        if not len(subjects):
            return ()
        if (subjects.dtype.kind not in "iu" or (subjects < 0).any()
                or (subjects >= self._num_entities).any()):
            raise ValueError("An active subject ID is outside the backbone vocabulary.")
        ids, scores, expected = self._rank(timestamp, subjects.astype(np.int64, copy=False))
        sizes = self._selector.sizes(scores, expected)
        return tuple(np.column_stack(np.divmod(row[:size], self._num_entities))
                     for row, size in zip(ids, sizes))

    def observe(self, timestamp, triples):
        """Update both histories once the complete snapshot has been observed."""
        triples = self._snapshot(timestamp, triples)
        subjects, counts, _ = count_targets(triples, self._num_relations)
        self._record_backbone(timestamp, triples)
        self._relations.observe(subjects, counts)
