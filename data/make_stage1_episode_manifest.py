#!/usr/bin/env python3

import argparse
import importlib.util
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_TASK_POLICIES = {
    "open_drawer": {"allowed_clean_counts": [3], "clean_min_keypoint": 10},
    "push_buttons": {"allowed_clean_counts": [2, 4, 6], "clean_min_keypoint": 10},
    "slide_block_to_target": {"allowed_clean_counts": [2], "clean_min_keypoint": 10},
    "turn_tap": {"allowed_clean_counts": [2], "clean_min_keypoint": 10},
    "meat_off_grill": {"allowed_clean_counts": [5], "clean_min_keypoint": 10},
    "put_money_in_safe": {"allowed_clean_counts": [5], "clean_min_keypoint": 10},
    "put_item_in_drawer": {"allowed_clean_counts": [9], "clean_min_keypoint": 10},
}


def generic_task_policy(args):
    return {
        "allowed_clean_counts": list(args.default_allowed_clean_counts)
        if args.default_allowed_clean_counts
        else None,
        "clean_min_keypoint": int(args.default_clean_min_keypoint),
        "min_clean_count": int(args.default_min_clean_count),
        "max_clean_count": (
            int(args.default_max_clean_count)
            if args.default_max_clean_count is not None
            else None
        ),
    }


def load_keypoint_discovery(path):
    spec = importlib.util.spec_from_file_location("stage1_keypoint_discovery", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import keypoint discovery from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.keypoint_discovery


def load_demo(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def episode_sort_key(path):
    variation = path.parents[2].name
    episode = path.parent.name
    return int(variation.replace("variation", "")), int(episode.replace("episode", ""))


def allocation_by_availability(by_variation, total):
    variations = sorted(by_variation)
    available = {variation: len(by_variation[variation]) for variation in variations}
    total_available = sum(available.values())
    if total > total_available:
        raise RuntimeError(f"Need {total} episodes, but only {total_available} available")
    raw = {variation: total * available[variation] / total_available for variation in variations}
    alloc = {variation: int(raw[variation]) for variation in variations}
    remainder = total - sum(alloc.values())
    order = sorted(variations, key=lambda v: (raw[v] - alloc[v], available[v]), reverse=True)
    for variation in order[:remainder]:
        alloc[variation] += 1
    return alloc


def select_proportional(candidates, train_count, val_count):
    by_variation = defaultdict(list)
    for row in candidates:
        by_variation[row["variation"]].append(row)
    for rows in by_variation.values():
        rows.sort(key=lambda r: r["episode_id"])

    train_alloc = allocation_by_availability(by_variation, train_count)
    selected_train = []
    leftovers = {}
    for variation in sorted(by_variation):
        rows = by_variation[variation]
        n_train = train_alloc.get(variation, 0)
        selected_train.extend(rows[:n_train])
        leftovers[variation] = rows[n_train:]

    val_alloc = allocation_by_availability(leftovers, val_count)
    selected_val = []
    for variation in sorted(leftovers):
        selected_val.extend(leftovers[variation][: val_alloc.get(variation, 0)])
    return selected_train, selected_val


def select_push_buttons(candidates, train_count, val_count):
    by_variation = defaultdict(list)
    for row in candidates:
        by_variation[row["variation"]].append(row)
    for rows in by_variation.values():
        rows.sort(key=lambda r: r["episode_id"])

    if train_count != 2 * len(by_variation):
        return select_proportional(candidates, train_count, val_count)
    if any(len(rows) < 2 for rows in by_variation.values()):
        raise RuntimeError("push_buttons needs at least 2 episodes per variation for balanced train split")

    selected_train = []
    selected_val = []
    variations = sorted(by_variation, key=lambda v: int(v.replace("variation", "")))
    for variation in variations:
        selected_train.extend(by_variation[variation][:2])

    val_variations = variations[::2][:val_count]
    if len(val_variations) < val_count:
        raise RuntimeError(f"push_buttons could only assign {len(val_variations)} val variations")
    for variation in val_variations:
        rows = by_variation[variation]
        if len(rows) < 3:
            raise RuntimeError(f"{variation} has no held-out val episode after train split")
        selected_val.append(rows[2])
    return selected_train, selected_val


def parse_task_int_overrides(values):
    overrides = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Expected TASK=COUNT override, got {value!r}")
        task, count = value.split("=", 1)
        task = task.strip()
        if not task:
            raise ValueError(f"Empty task name in override {value!r}")
        overrides[task] = int(count)
    return overrides


def parse_variation_spec(spec):
    variations = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        part = part.replace("variation", "")
        if "-" in part:
            start, end = part.split("-", 1)
            start = int(start)
            end = int(end)
            if end < start:
                raise ValueError(f"Variation range must be increasing, got {part!r}")
            variations.update(range(start, end + 1))
        else:
            variations.add(int(part))
    if not variations:
        raise ValueError(f"Empty variation filter spec: {spec!r}")
    return variations


def parse_task_variation_filters(values):
    filters = {}
    for value in values or []:
        if ":" not in value:
            raise ValueError(f"Expected TASK:VAR_SPEC filter, got {value!r}")
        task, spec = value.split(":", 1)
        task = task.strip()
        if not task:
            raise ValueError(f"Empty task name in variation filter {value!r}")
        filters[task] = parse_variation_spec(spec)
    return filters


def collect_candidates(data_root, task, policy, keypoint_discovery):
    candidates = []
    raw_dist = Counter()
    clean_dist = Counter()
    allowed_clean_counts = policy.get("allowed_clean_counts")
    allowed_clean_counts = set(allowed_clean_counts) if allowed_clean_counts is not None else None
    min_clean_count = int(policy.get("min_clean_count", 1))
    max_clean_count = policy.get("max_clean_count")
    max_clean_count = int(max_clean_count) if max_clean_count is not None else None
    for low_dim_path in sorted((data_root / task).glob("variation*/episodes/episode*/low_dim_obs.pkl"), key=episode_sort_key):
        demo = load_demo(low_dim_path)
        raw_keypoints = [int(x) for x in keypoint_discovery(demo, method="heuristic")]
        clean_keypoints = [int(x) for x in raw_keypoints if int(x) > int(policy["clean_min_keypoint"])]
        raw_dist[len(raw_keypoints)] += 1
        clean_dist[len(clean_keypoints)] += 1
        if allowed_clean_counts is not None and len(clean_keypoints) not in allowed_clean_counts:
            continue
        if len(clean_keypoints) < min_clean_count:
            continue
        if max_clean_count is not None and len(clean_keypoints) > max_clean_count:
            continue
        variation = low_dim_path.parents[2].name
        episode = low_dim_path.parent.name
        intervals = [b - a for a, b in zip([0] + clean_keypoints[:-1], clean_keypoints)]
        candidates.append(
            {
                "task": task,
                "variation": variation,
                "episode": episode,
                "variation_id": int(variation.replace("variation", "")),
                "episode_id": int(episode.replace("episode", "")),
                "episode_dir": str(low_dim_path.parent),
                "low_dim_obs": str(low_dim_path),
                "raw_keypoints": raw_keypoints,
                "clean_keypoints": clean_keypoints,
                "raw_keypoint_count": len(raw_keypoints),
                "clean_keypoint_count": len(clean_keypoints),
                "clean_intervals": intervals,
                "min_clean_interval": min(intervals) if intervals else None,
            }
        )
    return candidates, raw_dist, clean_dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--keypoint-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--train-per-task", type=int, default=100)
    parser.add_argument("--val-per-task", type=int, default=25)
    parser.add_argument(
        "--train-per-task-override",
        action="append",
        default=[],
        help="Optional TASK=COUNT override. Can be passed multiple times.",
    )
    parser.add_argument(
        "--val-per-task-override",
        action="append",
        default=[],
        help="Optional TASK=COUNT override. Can be passed multiple times.",
    )
    parser.add_argument(
        "--task-variation-filter",
        action="append",
        default=[],
        help="Optional TASK:VAR_SPEC filter, e.g. push_buttons:0-23 or task:0,2,4.",
    )
    parser.add_argument(
        "--allow-unknown-tasks",
        action="store_true",
        help="Use a generic clean-keypoint-count policy for tasks not listed in DEFAULT_TASK_POLICIES.",
    )
    parser.add_argument("--default-clean-min-keypoint", type=int, default=10)
    parser.add_argument("--default-min-clean-count", type=int, default=1)
    parser.add_argument("--default-max-clean-count", type=int, default=None)
    parser.add_argument("--default-allowed-clean-counts", type=int, nargs="*", default=None)
    args = parser.parse_args()

    policies = dict(DEFAULT_TASK_POLICIES)
    missing = [task for task in args.task if task not in policies]
    if missing:
        if not args.allow_unknown_tasks:
            raise ValueError(f"No default task policy for: {missing}")
        policy = generic_task_policy(args)
        for task in missing:
            policies[task] = dict(policy)

    keypoint_discovery = load_keypoint_discovery(args.keypoint_source.resolve())
    train_overrides = parse_task_int_overrides(args.train_per_task_override)
    val_overrides = parse_task_int_overrides(args.val_per_task_override)
    variation_filters = parse_task_variation_filters(args.task_variation_filter)
    all_rows = []
    summary = {
        "data_root": str(args.data_root.resolve()),
        "keypoint_source": str(args.keypoint_source.resolve()),
        "train_per_task": int(args.train_per_task),
        "val_per_task": int(args.val_per_task),
        "train_per_task_override": dict(sorted(train_overrides.items())),
        "val_per_task_override": dict(sorted(val_overrides.items())),
        "task_variation_filter": {
            task: sorted(int(v) for v in variations)
            for task, variations in sorted(variation_filters.items())
        },
        "task_policy": {task: policies[task] for task in args.task},
        "tasks": {},
    }

    for task in args.task:
        candidates, raw_dist, clean_dist = collect_candidates(
            args.data_root.resolve(),
            task,
            policies[task],
            keypoint_discovery,
        )
        variation_filter = variation_filters.get(task)
        if variation_filter is not None:
            candidates = [row for row in candidates if int(row["variation_id"]) in variation_filter]
        train_count = int(train_overrides.get(task, args.train_per_task))
        val_count = int(val_overrides.get(task, args.val_per_task))
        if task == "push_buttons":
            train_rows, val_rows = select_push_buttons(candidates, train_count, val_count)
        else:
            train_rows, val_rows = select_proportional(candidates, train_count, val_count)

        selected_keys = set()
        for split, rows in (("train", train_rows), ("val", val_rows)):
            for row in rows:
                key = (row["task"], row["variation"], row["episode"])
                if key in selected_keys:
                    raise RuntimeError(f"Episode selected twice: {key}")
                selected_keys.add(key)
                row = dict(row)
                row["split"] = split
                row["selected_index_in_task_split"] = sum(
                    1 for existing in all_rows if existing["task"] == task and existing["split"] == split
                )
                all_rows.append(row)

        by_split = Counter(row["split"] for row in all_rows if row["task"] == task)
        by_variation_split = defaultdict(Counter)
        for row in all_rows:
            if row["task"] == task:
                by_variation_split[row["variation"]][row["split"]] += 1
        summary["tasks"][task] = {
            "raw_count_dist": dict(sorted(raw_dist.items())),
            "clean_count_dist": dict(sorted(clean_dist.items())),
            "available_after_filter": len(candidates),
            "train_count_requested": train_count,
            "val_count_requested": val_count,
            "split_counts": dict(sorted(by_split.items())),
            "variation_split_counts": {
                variation: dict(sorted(counts.items()))
                for variation, counts in sorted(
                    by_variation_split.items(),
                    key=lambda item: int(item[0].replace("variation", "")),
                )
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
