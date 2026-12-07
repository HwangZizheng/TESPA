"""Local INFER data preparation, rule selection and scorer interface."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def prepare(data_dir, work_dir, entities, relations, origin, step):
    """Prepare forward facts using the registered origin and clock unit."""
    if not 1 <= entities <= 65536 or relations < 1 or step < 1:
        raise ValueError("Invalid vocabulary or clock unit")
    pieces = []
    for split in ("train", "valid", "test"):
        rows = np.loadtxt(data_dir / f"{split}.txt", dtype=np.int64, usecols=range(4), ndmin=2)
        if (not len(rows) or np.any((rows[:, 3] - origin) % step)
                or np.any((rows[:, [0, 2]] < 0) | (rows[:, [0, 2]] >= entities))
                or np.any((rows[:, 1] < 0) | (rows[:, 1] >= relations))):
            raise ValueError(f"Invalid facts in {split}")
        rows[:, 3] = (rows[:, 3] - origin) // step
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0], rows[:, 3]))]
        if pieces and rows[0, 3] <= pieces[-1][-1, 3]:
            raise ValueError("Expected disjoint chronological splits")
        pieces.append(rows.astype("<i4"))
    work_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in zip(("train", "valid", "test"), pieces, strict=True):
        rows.tofile(work_dir / f"{split}_facts")
    np.concatenate(pieces).tofile(work_dir / "facts")


def export_rulebook(rulebook, output, relations, identity_rules):
    """Retain cyclic unconstrained rules in the archived confidence order."""
    with Path(output).open("w", encoding="ascii") as stream:
        for relation in range(2 * relations):
            if identity_rules:
                print(relation, ".01", 1, relation, file=stream)
            eligible = [rule for rule in rulebook.get(str(relation), [])
                        if not rule["acyclic"] and not rule["var_constraints"]
                        and rule["conf"] > .01 and rule["body_supp"] > 2]
            for rule in eligible[:39 if identity_rules else 40]:
                body = rule["body_rels"]
                print(relation, rule["conf"], len(body), *body, file=stream)


def mine_rules(work_dir, relations, identity_rules):
    """Run the local training-only adaptation of the TR-Rules walk miner."""
    from ._tr_rules import temporal_walk, rule_learning

    train = np.fromfile(work_dir / "train_facts", "<i4").reshape(-1, 4)
    inverse_facts = train[:, [2, 1, 0, 3]].copy()
    inverse_facts[:, 1] += relations
    corpus = np.concatenate((train, inverse_facts))
    inverse = {r: (r + relations) % (2 * relations) for r in range(2 * relations)}
    temporal_walk.freq_mat = None
    walker = temporal_walk.Temporal_Walk(corpus, inverse, "exp", str(work_dir), np.unique(corpus[:, 3]))
    rulebook = {}
    # TR-Rules initializes an output folder relative to its mining directory.
    work_dir = work_dir.resolve()
    mining = work_dir / "mining"
    mining.mkdir(exist_ok=True)
    (work_dir / "output/infer_extension").mkdir(parents=True, exist_ok=True)
    previous = Path.cwd()
    try:
        os.chdir(mining)
        for relation in range(2 * relations):
            np.random.seed(20261116 + relation)
            learner = rule_learning.Rule_Learner(walker.edges, {}, inverse, "infer_extension")
            if relation in walker.edges:
                for length in (1, 2, 3):
                    for _ in range(200):
                        success, walk = walker.sample_walk(length + 1, relation)
                        if success:
                            learner.create_rule(walk)
            learner.sort_rules_dict()
            rulebook[str(relation)] = learner.rules_dict.get(relation, [])
    finally:
        os.chdir(previous)
    export_rulebook(rulebook, work_dir / "rules", relations, identity_rules)


@contextmanager
def graph_stream(path, mode, compression):
    with path.open(mode) as raw:
        if compression == "zstd":
            import zstandard

            if mode == "wb":
                context = zstandard.ZstdCompressor(level=1).stream_writer(raw, closefd=False)
            else:
                context = zstandard.ZstdDecompressor().stream_reader(raw, closefd=False)
            with context as stream:
                yield stream
        else:
            yield raw


def generate_graph(work_dir, weights, device):
    """Export the ComplEx transition graph used by the C++ projection engine."""
    import torch
    from .infer_complex import product

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    state = torch.load(weights, map_location="cpu", weights_only=True)
    entity = state["embeddings.0.weight"].detach().to(device)
    relation = state["embeddings.1.weight"].detach().to(device)
    checksum = digest(weights)
    folder = work_dir / f"graph_{checksum[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    compression = "zstd" if len(entity) >= 20000 else "none"
    config = {"sha256": checksum, "threshold": .0005, "rank": entity.shape[1] // 2,
              "entities": len(entity), "directional_relations": len(relation), "compression": compression}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for index, weights_r in enumerate(relation):
        destination = folder / f"{index:04d}.bin"
        if destination.exists():
            continue
        temporary = destination.with_suffix(".part")
        with graph_stream(temporary, "wb", compression) as stream:
            for block in entity.split(256):
                probability = (product(block, weights_r) @ entity.T).softmax(1)
                rows, tails = torch.where(probability >= .0005)
                lengths = torch.bincount(rows, minlength=len(block)).cpu().numpy().astype("<i4")
                stream.write(lengths.tobytes())
                stream.write(tails.cpu().numpy().astype("<i4").tobytes())
                stream.write(probability[rows, tails].cpu().numpy().astype("<f4").tobytes())
        temporary.replace(destination)
    return folder


def score(executable, work_dir, graph_dir, split, origin, step, tau, threads, mode):
    """Stream the weighted graph and export positive-support top-ten rankings."""
    config = json.loads((graph_dir / "config.json").read_text(encoding="utf-8"))
    entities, relations = config["entities"], config["directional_relations"] // 2
    env = {**os.environ, "INFER_TAU": str(tau), "INFER_PROJECTION_THREADS": str(threads),
           "INFER_BOUND_HEADS": "1", "INFER_BOUND_OBJECTS": "1"}
    with TemporaryDirectory(dir=work_dir) as temporary:
        run_dir = Path(temporary)
        for filename in ("facts", "rules", f"{split}_facts"):
            shutil.copyfile(work_dir / filename, run_dir / filename)
        command = [str(executable.resolve()), str(run_dir.resolve()), str(entities), str(relations), split, mode]
        with subprocess.Popen(command, stdin=subprocess.PIPE, env=env) as child:
            for relation in range(2 * relations):
                with graph_stream(graph_dir / f"{relation:04d}.bin", "rb", config["compression"]) as stream:
                    shutil.copyfileobj(stream, child.stdin)
            child.stdin.close()
            if child.wait():
                raise RuntimeError("INFER projection failed")
        facts = np.fromfile(run_dir / f"{split}_facts", "<i4").reshape(-1, 4)
        days = [run_dir / f"{split}_{mode}" / str(time) for time in np.unique(facts[:, 3])]
        output = run_dir / "result.npz"
        if mode == "native":
            records = np.concatenate([np.fromfile(day / "ranks.bin", "<i4").reshape(-1, 5) for day in days])
            records[:, 3] = records[:, 3] * step + origin
            np.savez_compressed(output, ranks=records)
            output.replace(work_dir / f"{split}_ranks.npz")
            return
        keys = np.concatenate([np.fromfile(day / "keys", "<i4").reshape(-1, 2) for day in days])
        expected = np.unique(facts[:, [3, 0]], axis=0)[:, ::-1]
        np.testing.assert_array_equal(keys, expected)
        ids = np.concatenate([np.fromfile(day / "ids", "<i4").reshape(-1, 10) for day in days])
        scores = np.concatenate([np.fromfile(day / "scores", "<f8").reshape(-1, 10) for day in days])
        keys[:, 1] = keys[:, 1] * step + origin
        np.savez_compressed(output, keys=keys, ids=ids, scores=scores)
        output.replace(work_dir / f"{split}_rankings.npz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    stages = parser.add_subparsers(dest="stage", required=True)
    data = stages.add_parser("prepare")
    data.add_argument("data_dir", type=Path)
    data.add_argument("--entities", type=int, required=True)
    data.add_argument("--relations", type=int, required=True)
    data.add_argument("--origin", type=int, required=True)
    data.add_argument("--step", type=int, required=True)
    rules = stages.add_parser("rules")
    rules.add_argument("--relations", type=int, required=True)
    rules.add_argument("--identity-rules", action="store_true")
    rules.add_argument("--released-rulebook", type=Path)
    graph = stages.add_parser("graph")
    graph.add_argument("weights", type=Path)
    graph.add_argument("--device", default="cuda")
    rank = stages.add_parser("score")
    rank.add_argument("executable", type=Path)
    rank.add_argument("graph_dir", type=Path)
    rank.add_argument("split", choices=("valid", "test"))
    rank.add_argument("--origin", type=int, required=True)
    rank.add_argument("--step", type=int, required=True)
    rank.add_argument("--tau", type=float, required=True)
    rank.add_argument("--threads", type=int, default=2)
    rank.add_argument("--mode", choices=("joint", "native"), default="joint")
    args = parser.parse_args()
    root = args.work_dir
    if args.stage == "prepare":
        prepare(args.data_dir, root, args.entities, args.relations, args.origin, args.step)
    elif args.stage == "rules":
        if args.released_rulebook:
            export_rulebook(json.loads(args.released_rulebook.read_text(encoding="utf-8")),
                            root / "rules", args.relations, args.identity_rules)
        else:
            mine_rules(root, args.relations, args.identity_rules)
    elif args.stage == "graph":
        print(generate_graph(root, args.weights, args.device))
    else:
        score(args.executable, root, args.graph_dir, args.split, args.origin, args.step,
              args.tau, args.threads, args.mode)


if __name__ == "__main__":
    main()
