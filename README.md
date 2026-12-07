# TESPA supplementary code

This package contains the TESPA adapter and its interface for trained temporal knowledge graph models, the event-set evaluator for RE-NET, EvoKG, and INFER, the local INFER implementation, and the MESH semantic input exporter.

## File inventory

| File | Input, purpose, and output |
| --- | --- |
| `tespa/__init__.py` | Public `TESPA` API. Fits the adapter from chronological snapshots and predicts a set of 1–10 relation–object pairs for each supplied active subject. |
| `tespa/backbone.py` | Defines the `Backbone` interface. Combines the model's object probabilities with TESPA's relation weights and returns the top ten pairs and scores per query. |
| `tespa/relation_estimation.py` | Fits the relation estimator from prior snapshots. Returns one weight per relation and an expected total event count for each active subject. |
| `tespa/event_selection.py` | Learns to estimate the set F1 of each candidate prefix from the ranked scores and expected event count. Returns the selected prefix length for each query. |
| `tespa/baselines.py` | Reads ground-truth facts and per-query rankings from RE-NET, EvoKG, or INFER. Selects or applies a reporting rule and writes query-averaged set F1 and related metrics as JSON. |
| `tespa/infer_model.py` | Runs the local INFER pipeline. Prepares chronological splits, builds a rulebook, exports the ComplEx transition graph, and writes validation or test rankings. |
| `tespa/infer_complex.py` | Fits the auxiliary ComplEx model on the prepared training facts. Saves the weights chosen on the validation split for graph export. |
| `tespa/infer_cpp/score.cpp` | C++ entry point that reads the prepared facts, rules, and transition graph and scores candidate events. |
| `tespa/infer_cpp/projection.cpp` | Implements the temporal rule projection and score aggregation used by `score.cpp`. |
| `tespa/_tr_rules/temporal_walk.py` and `tespa/_tr_rules/rule_learning.py` | Sample temporal walks from training facts and derive rules for the local INFER pipeline. |
| `tespa/_tr_rules/__init__.py` and `tespa/_tr_rules/LICENSE` | Package marker and license for the bundled [TR-Rules source](https://github.com/JasonLee-22/TR-Rules/tree/2a0c4b6f4ae77b9b81ad0f11aa36d346b5875f1e). |
| `tespa/mesh_semantic.py` | Uses a loaded float32 Llama-2-7B model, its tokenizer, and the dataset vocabularies to produce `entity_emb.pth` and `relation_emb.pth` for MESH. |
| `README.md` | File inventory, entry points, and data formats. |

## Attach TESPA to a trained model

Run from the extracted directory with Python 3.10 or later, NumPy, and SciPy. Wrap the trained model in evaluation mode using `Backbone` in `tespa/backbone.py`. The wrapper exposes the entity and relation vocabulary sizes and three methods.

| Method | Contract |
| --- | --- |
| `start_snapshot(timestamp)` | Prepare to score queries using observed snapshots strictly earlier than `timestamp`. |
| `object_probabilities(queries)` | Map each `(subject, relation, timestamp)` row to a normalized probability vector in object-ID order. |
| `observe(timestamp, triples)` | Add the complete observed `(subject, relation, object)` snapshot to the model history. |

```python
from tespa import TESPA

adapter = TESPA.fit(backbone, train_snapshots, validation_snapshots)
predictions = adapter.predict(timestamp, active_subjects)
adapter.observe(timestamp, observed_triples)
```

Start with an empty model history. Supply training and validation as chronological streams of `(timestamp, triples)`, with zero-based IDs and integer triples. `predictions` contains one array of `(relation, object)` pairs per supplied subject, in the input order. Call `observe` once the complete target snapshot becomes available, then move to the next timestamp.

## Evaluate RE-NET, EvoKG, and INFER

Take the fact files from the [common benchmark splits](https://github.com/Lee-zix/RE-GCN/blob/master/data-release.tar.gz). Generate validation and test rankings with [RE-NET](https://github.com/INK-USC/RE-Net), [EvoKG](https://github.com/NamyongPark/EvoKG), or the local INFER pipeline below. Export the rankings in the format specified here.

| Input | Format |
| --- | --- |
| Fact file | Text rows with four leading integer columns `subject relation object timestamp`. The evaluator groups distinct pairs by `(subject, timestamp)`. |
| Ranking file | NumPy `.npz` with `keys` of shape `(Q, 2)` holding `(subject, timestamp)` for each of the `Q` queries, and `ids` and `scores` of shape `(Q, 10)` in descending score order. Use the same IDs and timestamps as the fact file. Encode pairs as `relation_id * num_entities + object_id`. Pad unsupported slots with `-1` in `ids`. The optional `available` array gives the supported prefix length per query. |
| Calibration timestamps | The validation timestamps used to select a fixed output length or score threshold. |

The following command uses the YAGO vocabulary size and calibration timestamps.

```bash
python -m tespa.baselines --num-entities 10623 \
  --valid-facts valid.txt --valid-ranking valid_rankings.npz \
  --calibration-timestamps 178 179 180 181 182 \
  --test-facts test.txt --test-ranking test_rankings.npz
```

The evaluator selects the rule on the supplied validation timestamps and applies it to the test rankings. The JSON `f1` field is the mean of the per-query set F1 scores on a 0–1 scale. To use an existing decision rule, supply `--rule rule.json` in place of the validation arguments. To replay saved output lengths, supply `--decisions decisions.npz` with query `keys` and a one-dimensional `sizes` array.

## Generate local INFER rankings

The local [INFER](https://github.com/JasonLee-22/INFER) implementation uses PyTorch and a C++17 compiler with OpenMP. ComplEx training and graph export use CUDA by default. Install `zstandard` when exporting graphs with at least 20,000 entities.

1. Run `python -m tespa.infer_model WORK prepare DATA` with the split's vocabulary sizes, timestamp origin, and time step. This reads `train.txt`, `valid.txt`, and `test.txt` from `DATA` and writes the prepared facts to `WORK`.
2. Run `python -m tespa.infer_model WORK rules` with the relation vocabulary size to prepare `WORK/rules`. Use `--released-rulebook FILE` to start from a compatible rulebook instead of mining rules.
3. Run `python -m tespa.infer_complex --data-dir WORK --vocab ENTITIES RELATIONS` to fit the auxiliary model. Pass the resulting `best_valid.model` to `python -m tespa.infer_model WORK graph WEIGHTS`. The command prints the graph directory.
4. Compile `tespa/infer_cpp/score.cpp` (for example, `g++ -std=c++17 -O2 -fopenmp -ffp-contract=off tespa/infer_cpp/score.cpp -o infer_score`). Run `python -m tespa.infer_model WORK score EXECUTABLE GRAPH_DIR valid` with the split's timestamp origin, time step, and temporal decay. Run the same command with `test`. Use the resulting `valid_rankings.npz` and `test_rankings.npz` with `tespa.baselines`.

Append `--help` to an INFER stage to see its required arguments.

## Export semantic inputs for MESH

Call `tespa.mesh_semantic.export_semantic_inputs(model, tokenizer, data_dir, output_dir, device)` with PyTorch, a loaded float32 Llama-2-7B model, and its tokenizer. Put `entity2id.txt` and `relation2id.txt` in `data_dir`, with a name and a tab-separated ID on each line. The exporter writes `entity_emb.pth` and `relation_emb.pth` in vocabulary ID order. Supply the tensors and the compatible 100-dimensional [RE-GCN structural weights](https://github.com/Lee-zix/RE-GCN) to the [original MESH implementation](https://github.com/Applied-Machine-Learning-Lab/MESH-TKGR).

## Installation

Python 3.10 or later is required.

```bash
pip install -r requirements.txt
```

The local INFER pipeline additionally needs a C++17 compiler with OpenMP, for example

```bash
g++ -std=c++17 -O2 -fopenmp -ffp-contract=off tespa/infer_cpp/score.cpp -o infer_score
```

The MESH exporter needs a local copy of Llama-2-7B and its tokenizer. No model
weights, datasets, or experiment outputs are redistributed in this repository.

## License and citation

The code in this repository is released under the MIT license; see `LICENSE`.
Bundled third-party components keep their own terms; see
`THIRD_PARTY_NOTICES.md`.

If you use this code, please cite the associated article. A machine-readable
record is provided in `CITATION.cff`.
