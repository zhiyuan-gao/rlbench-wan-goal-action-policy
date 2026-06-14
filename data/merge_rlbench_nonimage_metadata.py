#!/usr/bin/env python3

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path


def find_payload_root(metadata_root):
    metadata_root = Path(metadata_root).resolve()
    if not metadata_root.exists():
        raise FileNotFoundError(metadata_root)
    matches = sorted(metadata_root.glob("**/variation*/episodes/episode*/low_dim_obs.pkl"))
    if not matches:
        raise RuntimeError(f"No low_dim_obs.pkl found under {metadata_root}")
    candidates = defaultdict(int)
    for path in matches:
        # <payload>/<task>/variation*/episodes/episode*/low_dim_obs.pkl
        try:
            candidates[path.parents[4]] += 1
        except IndexError as exc:
            raise RuntimeError(f"Unexpected low_dim_obs path depth: {path}") from exc
    return max(candidates.items(), key=lambda item: item[1])[0]


def selected_tasks(payload_root, include_tasks, exclude_tasks):
    include_tasks = set(include_tasks or [])
    exclude_tasks = set(exclude_tasks or [])
    for task_dir in sorted(p for p in payload_root.iterdir() if p.is_dir()):
        if task_dir.name in exclude_tasks:
            continue
        if include_tasks and task_dir.name not in include_tasks:
            continue
        yield task_dir


def copy_file(src, dst, dry_run, overwrite):
    if dst.exists() and not overwrite:
        return "exists"
    if dry_run:
        return "dry_run"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "copied"


def merge(args):
    rgb_root = Path(args.rgb_root).resolve()
    metadata_root = Path(args.metadata_root).resolve()
    if not rgb_root.exists():
        raise FileNotFoundError(rgb_root)
    payload_root = find_payload_root(metadata_root)

    copied = 0
    existed = 0
    dry = 0
    missing_episode_dirs = []
    per_task = defaultdict(int)
    episode_seen = 0

    for task_dir in selected_tasks(payload_root, args.task, args.exclude_task):
        if args.copy_variation_descriptions:
            for desc_path in sorted(task_dir.glob("variation*/variation_descriptions.pkl")):
                rel = desc_path.relative_to(payload_root)
                status = copy_file(desc_path, rgb_root / rel, args.dry_run, args.overwrite)
                copied += int(status == "copied")
                existed += int(status == "exists")
                dry += int(status == "dry_run")

        task_episode_count = 0
        for low_dim_path in sorted(task_dir.glob("variation*/episodes/episode*/low_dim_obs.pkl")):
            if args.max_episodes is not None and episode_seen >= args.max_episodes:
                break
            if args.max_episodes_per_task is not None and task_episode_count >= args.max_episodes_per_task:
                break
            rel = low_dim_path.relative_to(payload_root)
            episode_dir = rgb_root / rel.parent
            if not episode_dir.exists():
                missing_episode_dirs.append(str(episode_dir))
                if not args.allow_missing_episode_dirs:
                    raise FileNotFoundError(
                        f"RGB episode directory does not exist for {rel}. "
                        "Pass --allow-missing-episode-dirs to skip/report instead."
                    )
                continue
            status = copy_file(low_dim_path, rgb_root / rel, args.dry_run, args.overwrite)
            copied += int(status == "copied")
            existed += int(status == "exists")
            dry += int(status == "dry_run")
            per_task[task_dir.name] += 1
            episode_seen += 1
            task_episode_count += 1
        if args.max_episodes is not None and episode_seen >= args.max_episodes:
            break

    summary = {
        "rgb_root": str(rgb_root),
        "metadata_root": str(metadata_root),
        "payload_root": str(payload_root),
        "dry_run": bool(args.dry_run),
        "overwrite": bool(args.overwrite),
        "copied": copied,
        "already_exists": existed,
        "would_copy": dry,
        "episodes_merged": int(sum(per_task.values())),
        "per_task": dict(sorted(per_task.items())),
        "missing_episode_dirs_count": len(missing_episode_dirs),
        "missing_episode_dirs_preview": missing_episode_dirs[:20],
    }
    if args.summary_path:
        path = Path(args.summary_path).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-root", required=True, help="Extracted RGB/keyframe interval dataset root.")
    parser.add_argument("--metadata-root", required=True, help="Extracted nonimage metadata package root or payload root.")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--exclude-task", nargs="*", default=[])
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument("--copy-variation-descriptions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-missing-episode-dirs", action="store_true")
    parser.add_argument("--summary-path", default=None)
    args = parser.parse_args()
    merge(args)


if __name__ == "__main__":
    main()
