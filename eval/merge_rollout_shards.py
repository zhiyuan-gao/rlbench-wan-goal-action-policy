#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def summarize(results):
    per_task = defaultdict(
        lambda: {
            "episodes": 0,
            "successes": 0,
            "invalid_actions": 0,
            "executed_actions": 0,
            "skipped_plan_rows": 0,
        }
    )
    for result in results:
        task = result["task"]
        item = per_task[task]
        item["episodes"] += 1
        item["successes"] += int(result.get("success", False))
        item["invalid_actions"] += int(result.get("invalid_actions", 0))
        item["executed_actions"] += int(result.get("executed_actions", 0))
        item["skipped_plan_rows"] += int(result.get("skipped_plan_rows", 0))
    per_task_out = {}
    for task, item in sorted(per_task.items()):
        item = dict(item)
        item["success_rate"] = item["successes"] / max(item["episodes"], 1)
        per_task_out[task] = item
    successes = sum(int(r.get("success", False)) for r in results)
    return {
        "episodes": len(results),
        "successes": int(successes),
        "success_rate": successes / max(len(results), 1),
        "invalid_actions": int(sum(int(r.get("invalid_actions", 0)) for r in results)),
        "executed_actions": int(sum(int(r.get("executed_actions", 0)) for r in results)),
        "skipped_plan_rows": int(sum(int(r.get("skipped_plan_rows", 0)) for r in results)),
        "per_task": per_task_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-root", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    shard_root = Path(args.shard_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    shard_summaries = []
    for result_path in sorted(shard_root.glob("shard_*/results.json")):
        shard_dir = result_path.parent
        results.extend(read_json(result_path))
        summary_path = shard_dir / "summary.json"
        if summary_path.exists():
            shard_summaries.append(read_json(summary_path))

    if not results:
        raise RuntimeError(f"No shard results found under {shard_root}")

    summary = summarize(results)
    summary["num_shards_found"] = len(shard_summaries)
    summary["shard_root"] = str(shard_root)
    summary["shard_summaries"] = shard_summaries

    write_json(out_dir / "results.json", results)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
