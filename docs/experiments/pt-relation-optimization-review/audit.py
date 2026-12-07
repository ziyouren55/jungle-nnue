"""2026-12-05：外部方案的有界离线复算；不是正式 v3 编码或训练入口。

在仓库根目录运行：
python3 -B docs/experiments/pt-relation-optimization-review/audit.py \
  --output artifacts/runs/pt-relation-review/audit.json
可加 --games-root artifacts/runs/misty-pt-scale/v1 重放八份既有对局。
仅用标准库和现有 v2 几何，不调用教师、搜索或训练。
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from jungle_nnue.captures import DENS, RIVER, TRAPS
from jungle_nnue.engine.rules import Move, Position, play
from jungle_nnue.pikafish_transfer.features import (board_indices, canonical_board,
                                                    opposite_board, reflect_board)
from jungle_nnue.pikafish_transfer.geometry import (GEOMETRY_SCHEMA, allowed_square,
                                                    relationship_edges)
from jungle_nnue.pikafish_transfer.vocabulary import vocabulary


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def reverse(key):
    return key[3:] + key[:3]


def zone(square):
    if square in RIVER:
        return "water"
    if square in DENS.values():
        return "den"
    if square in TRAPS[1] or square in TRAPS[-1]:
        return "trap"
    return "land"


def category(key):
    distance = abs(key[5] % 7 - key[2] % 7) + abs(key[5] // 7 - key[2] // 7)
    return ("enemy" if key[0] != key[3] else "friendly") + (
        "_adjacent" if distance == 1 else "_jump")


def endpoint_board(key):
    board = [0] * 63
    board[key[2]] = key[1] * (1 if key[0] == 0 else -1)
    board[key[5]] = key[4] * (1 if key[3] == 0 else -1)
    return board


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games-root", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    old = vocabulary("both")
    old_set = set(old.keys)
    assert len(old.keys) == 28176
    assert old.sha256 == "982c9959be407ad4c2ee30260052991b07f76ef14e4c1b8c5e946eed07f8e2a5"

    def canonical(key):
        return min(key, reverse(key)) if reverse(key) in old_set else key

    def shared(key, mode):
        if mode == "dedup":
            return key
        s, r, x, t, q, y = key
        base = (s, r, t, q, int(reverse(key) in old_set))
        if mode == "pair":
            return base
        base += (y % 7 - x % 7, y // 7 - x // 7)
        if mode == "relative":
            return base
        return base + (zone(x), zone(y), int(y in TRAPS[1 if s == 0 else -1]),
                       int(x in TRAPS[1 if t == 0 else -1]))

    dedup = tuple(sorted({canonical(k) for k in old.keys}))
    assert len(dedup) == 18380
    modes, tables, mappings = {}, {}, {}
    expected = {"dedup": (18380, 9684, 8696), "relative": (896, 568, 328),
                "terrain": (2676, 1340, 1336), "pair": (216, 136, 80)}
    for mode, counts in expected.items():
        keys = tuple(sorted({shared(k, mode) for k in dedup}))
        tables[mode] = {k: i for i, k in enumerate(keys)}
        mapping = [tables[mode][shared(canonical(k), mode)] for k in old.keys]
        assert set(mapping) == set(range(len(keys)))
        mappings[mode] = mapping
        dst = 3 if mode == "dedup" else 2
        enemy = sum(k[0] != k[dst] for k in keys)
        assert (len(keys), enemy, len(keys) - enemy) == counts
        payload = {"schema": "jungle-pt-relation-review-keys-v1", "mode": mode,
                   "base_sha256": old.sha256, "geometry": GEOMETRY_SCHEMA, "keys": keys}
        modes[mode] = {"t_rows": len(keys), "enemy": enemy, "friendly": len(keys) - enemy,
                       "p_plus_t": 1008 + len(keys),
                       "parameters_h128": (1008 + len(keys) + 33) * 128 + 3043,
                       "review_keys_sha256": sha(encoded(payload)),
                       "old_to_new_mapping_sha256": sha(encoded(mapping))}

    mutual = [k for k in dedup if reverse(k) in old_set]
    assert len(mutual) == 9796
    blockers = 0
    for key in mutual:
        board = endpoint_board(key)
        active = set(relationship_edges(board))
        assert key in active and reverse(key) in active
        if category(key).endswith("jump"):
            a, b = key[2], key[5]
            step = (1 if b > a else -1) * (1 if a // 7 == b // 7 else 7)
            for square in range(a + step, b, step):
                assert square in RIVER
                for rat in (-1, 1):
                    blocked = list(board)
                    blocked[square] = rat
                    edges = set(relationship_edges(blocked))
                    assert key not in edges and reverse(key) not in edges
                    blockers += 1
    assert blockers == 384

    seed, width = 20261205, 8
    rng = random.Random(seed)
    weights = [tuple(rng.randint(-7, 7) for _ in range(width))
               for _ in range(1008 + len(old.keys))]
    bias = tuple(rng.randint(-7, 7) for _ in range(width))
    folded = [list(v) for v in weights[:1008]] + [[0] * width for _ in dedup]
    for i, new_id in enumerate(mappings["dedup"]):
        for j in range(width):
            folded[1008 + new_id][j] += weights[1008 + i][j]
    old_ids = old.indices
    checked_boards = checked_views = 0
    active_counts = {mode: [] for mode in ("full", *expected)}

    def signature(board):
        nonlocal checked_views
        board, _ = canonical_board(board)
        active = set(relationship_edges(board))
        assert active <= old_set
        assert all(reverse(k) not in old_set or reverse(k) in active for k in active)
        canonical_active = {canonical(k) for k in active}
        p = [((0 if pc > 0 else 8) + abs(pc) - 1) * 63 + square
             for square, pc in enumerate(board) if pc]
        before_ids = p + [1008 + old_ids[k] for k in active]
        after_ids = p + [1008 + tables["dedup"][k] for k in canonical_active]
        assert tuple(sorted(before_ids)) == board_indices(
            board, {"hidden": 128, "relations": "both", "mirror": True})[0]
        before = tuple(bias[j] + sum(weights[i][j] for i in before_ids) for j in range(width))
        after = tuple(bias[j] + sum(folded[i][j] for i in after_ids) for j in range(width))
        assert before == after
        result = [tuple(sorted(before_ids))]
        active_counts["full"].append(len(active))
        for mode in expected:
            keys = [shared(k, mode) for k in canonical_active]
            assert len(keys) == len(set(keys)), (mode, board, keys)
            ids = [1008 + tables[mode][k] for k in keys]
            result.append(tuple(sorted(p + ids)))
            active_counts[mode].append(len(ids))
        checked_views += 1
        return tuple(result)

    def check_board(board):
        nonlocal checked_boards
        first, second = signature(board), signature(opposite_board(board))
        assert first == signature(reflect_board(board))
        assert second == signature(reflect_board(opposite_board(board)))
        assert tuple(opposite_board(opposite_board(board))) == tuple(board)
        checked_boards += 1

    for _ in range(512):
        while True:
            board = [0] * 63
            inventory = rng.sample(tuple(range(-8, 0)) + tuple(range(1, 9)), rng.randrange(17))
            for pc in inventory:
                options = [s for s in range(63) if not board[s] and allowed_square(pc, s)]
                board[rng.choice(options)] = pc
            try:
                Position(tuple(board))
            except ValueError:
                continue
            break
        check_board(board)

    games, saved_states = [], 0
    if args.games_root is not None:
        for tier in ("D1", "D2", "D4", "T100"):
            for condition in ("C10", "C100"):
                name = f"o0-Misty-{tier}-PT-H128-{condition}-L-seed1729-swap0.json"
                path = args.games_root / name
                raw = path.read_bytes()
                document = json.loads(raw)
                assert document["complete"]
                log = document["log"]
                position = Position.from_dict(log["initial"])
                check_board(position.board)
                saved_states += 1
                for entry in log["moves"]:
                    position = play(position, Move(*entry["move"]))
                    check_board(position.board)
                    saved_states += 1
                assert position.to_dict() == log["final"]
                games.append({"file": name, "sha256": sha(raw), "plies": len(log["moves"])})

    sources = ["captures.py", "engine/rules.py", "pikafish_transfer/vocabulary.py",
               "pikafish_transfer/geometry.py", "pikafish_transfer/features.py"]
    result = {
        "schema": "jungle-pt-relation-review-audit-v1", "record_date": "2026-12-05",
        "scope": "proposal audit only; no production v3 implementation or training",
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "audit_script_sha256": sha(Path(__file__).read_bytes()),
        "source_sha256": {"src/jungle_nnue/" + p: sha((ROOT / "src/jungle_nnue" / p).read_bytes())
                          for p in sources},
        "old": {"t_rows": len(old.keys), "enemy": old.enemy_count, "friendly": old.friendly_count,
                "sha256": old.sha256, "parameters_h128": (1008 + len(old.keys) + 33) * 128 + 3043,
                "category_counts": dict(Counter(category(k) for k in old.keys))},
        "modes": modes, "dedup_category_counts": dict(Counter(category(k) for k in dedup)),
        "verification": {"mutual_endpoint_cases": len(mutual), "rat_blocker_cases": blockers,
                         "endpoint_plus_blocker_cases": len(mutual) + blockers,
                         "synthetic_boards": 512, "synthetic_reachability_claimed": False,
                         "seed": seed, "integer_width": width, "integer_weight_range": [-7, 7],
                         "saved_games": games, "saved_replay_states": saved_states,
                         "checked_boards": checked_boards, "checked_view_evaluations": checked_views,
                         "mutual_closure_passed": True, "shared_ids_unique_passed": True,
                         "integer_accumulator_folding_passed": True, "whole_board_mirror_passed": True},
        "active_t_ranges": {m: {"min": min(v), "max": max(v)} for m, v in active_counts.items()},
        "not_verified": ["external 8000-board run", "FP32/FP64 full logits",
                         "trained checkpoint folding", "new schemas/loaders", "training gradients",
                         "data support coverage", "learning/generalization", "speed/chess strength"],
        "elapsed_seconds": time.monotonic() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "modes": modes,
                      "checked_boards": checked_boards, "seconds": result["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
