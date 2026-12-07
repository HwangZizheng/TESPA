"""Frozen object-scoring interface and cross-relation candidate ranking."""

from typing import Protocol

import numpy as np

TOP_K = 10


class Backbone(Protocol):
    """Use the native model in evaluation mode with its parameters frozen.

    Subjects, forward relations, and objects use contiguous zero-based IDs.
    The adapter passes snapshots in chronological order. A backbone supplied to
    TESPA.fit should be ready to observe the training history from the start.
    """

    num_entities: int
    num_relations: int

    def start_snapshot(self, timestamp: int) -> None:
        """Prepare scoring with observed snapshots strictly before timestamp."""
        ...

    def object_probabilities(self, queries: np.ndarray) -> np.ndarray:
        """Map rows (subject, relation, timestamp) to full-vocabulary probabilities.

        Apply softmax across objects to the native logits. Return a NumPy array
        of shape (len(queries), num_entities), in object-ID order. Use the
        backbone's normal evaluation precision and the same scores regardless
        of which other queries are batched together.
        """
        ...

    def observe(self, timestamp: int, triples: np.ndarray) -> None:
        """Add a complete observed snapshot of (subject, relation, object) rows."""
        ...


def rank_candidates(backbone, subjects, timestamp, relation_weights):
    """Return exact top-ten encoded pair IDs and scores for each subject."""
    num_queries, num_relations = relation_weights.shape
    num_entities = backbone.num_entities
    if num_relations != backbone.num_relations or len(subjects) != num_queries:
        raise ValueError("Relation weights must match the queries and vocabulary.")
    if num_relations * num_entities < TOP_K:
        raise ValueError("TESPA requires a candidate space of at least ten pairs.")
    if not np.isfinite(relation_weights).all() or (relation_weights <= 0).any():
        raise ValueError("Relation weights must be finite and positive.")

    relation_order = np.argsort(-relation_weights, axis=1, kind="stable")
    ids = np.full((num_queries, TOP_K), -1, dtype=np.int64)
    scores = np.full((num_queries, TOP_K), -np.inf)
    query_index = np.arange(num_queries)[:, None]
    backbone.start_snapshot(timestamp)
    for start in range(0, num_relations, 8):
        relations = relation_order[:, start:start + 8]
        # Since q(o | s, r, t) <= 1, the relation weight bounds each pair score.
        eligible = relation_weights[query_index, relations] >= scores[:, -1, None]
        query_ids, slots = np.where(eligible)
        if not query_ids.size:
            continue
        relation_ids = relations[query_ids, slots]
        row_ids, row_scores = [], []
        for first in range(0, len(query_ids), 128):
            batch = slice(first, first + 128)
            batch_relations = relation_ids[batch]
            batch_queries = query_ids[batch]
            rows = np.column_stack((subjects[batch_queries], batch_relations,
                                    np.full(len(batch_queries), timestamp, dtype=np.int64)))
            probabilities = np.asarray(backbone.object_probabilities(rows), dtype=np.float64)
            if (probabilities.shape != (len(rows), num_entities)
                    or not np.isfinite(probabilities).all()
                    or (probabilities < 0).any() or (probabilities > 1).any()
                    or not np.allclose(probabilities.sum(axis=1), 1, rtol=1e-5, atol=1e-8)):
                raise ValueError("Backbone must supply normalized object probabilities.")
            objects = np.argsort(-probabilities, axis=1, kind="stable")[:, :TOP_K]
            row_ids.append(batch_relations[:, None] * num_entities + objects)
            row_scores.append(relation_weights[batch_queries, batch_relations, None]
                              * np.take_along_axis(probabilities, objects, axis=1))

        row_ids = np.concatenate(row_ids)
        row_scores = np.concatenate(row_scores)
        queries, bounds = np.unique(query_ids, return_index=True)
        for query, first, last in zip(queries, bounds, [*bounds[1:], len(query_ids)]):
            merged_ids = np.concatenate((ids[query], row_ids[first:last].ravel()))
            merged_scores = np.concatenate((scores[query], row_scores[first:last].ravel()))
            top = np.lexsort((merged_ids, -merged_scores))[:TOP_K]
            ids[query], scores[query] = merged_ids[top], merged_scores[top]
    return ids, scores
