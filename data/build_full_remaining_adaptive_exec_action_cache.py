#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from build_adaptive_action_cache_from_event_cache import (
    RULE_VERSION,
    action_stats,
    adaptive_chunks,
    chunk_for_remaining,
    copy_proprio_files,
    find_action_file,
    is_adaptive_plan_step,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


CACHE_VERSION = "full_remaining_target_adaptive_exec_20260611_v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-action-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src_dir = args.source_action_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_action_file = find_action_file(src_dir)
    source_records = read_jsonl(src_dir / "sample_index.jsonl")
    source_npz = np.load(source_action_file)
    action = np.asarray(source_npz["action"], dtype=np.float32)
    action_7d = np.asarray(source_npz["action_7d"], dtype=np.float32)
    action_mask = np.asarray(source_npz["action_mask"], dtype=np.float32)
    if action.shape != action_7d.shape:
        raise ValueError(f"action shape {action.shape} != action_7d shape {action_7d.shape}")
    if action.shape[:2] != action_mask.shape:
        raise ValueError(f"action shape {action.shape} incompatible with mask {action_mask.shape}")
    if len(source_records) != action.shape[0]:
        raise ValueError(f"sample_index rows {len(source_records)} != action rows {action.shape[0]}")

    horizon = int(action.shape[1])
    if horizon != 3:
        raise ValueError(f"Selected10 adaptive rules expect action horizon 3, got {horizon}")

    execute_mask = np.zeros_like(action_mask)
    new_records = []
    target_valid_counter = Counter()
    execute_valid_counter = Counter()
    target_valid_by_task = defaultdict(Counter)
    execute_valid_by_task = defaultdict(Counter)
    eval_plan_by_task = Counter()
    chunk_patterns = defaultdict(Counter)
    sample_kind_counter = Counter()

    for row_idx, record in enumerate(source_records):
        if int(record.get("row_idx", row_idx)) != row_idx:
            raise ValueError(f"Non-contiguous row_idx at row {row_idx}: {record.get('row_idx')}")
        event_wps = list(record.get("event_heuristic_waypoints") or [])
        remaining = list(record.get("event_remaining_heuristic_waypoints") or [])
        chunks = adaptive_chunks(record["task"], int(record.get("event_idx", 0)), len(event_wps))
        selected_indices, chunk_id = chunk_for_remaining(record, chunks)
        selected_wps = [event_wps[idx] for idx in selected_indices]
        selected_len = len(selected_indices)
        if selected_len > horizon:
            raise ValueError(f"{record.get('sample_id')}: selected chunk too long: {selected_wps}")

        if selected_len:
            rem_to_action_idx = {int(wp): idx for idx, wp in enumerate(remaining)}
            selected_action_indices = []
            for wp in selected_wps:
                if int(wp) not in rem_to_action_idx:
                    raise ValueError(f"{record.get('sample_id')}: selected wp {wp} not in remaining {remaining}")
                selected_action_indices.append(rem_to_action_idx[int(wp)])
            for action_idx in selected_action_indices:
                if action_idx >= horizon or action_mask[row_idx, action_idx] <= 0.5:
                    raise ValueError(
                        f"{record.get('sample_id')}: selected action index {action_idx} invalid for mask "
                        f"{action_mask[row_idx].tolist()}"
                    )
                execute_mask[row_idx, action_idx] = 1.0

        target_valid = int((action_mask[row_idx] > 0.5).sum())
        execute_valid = int((execute_mask[row_idx] > 0.5).sum())

        new_record = dict(record)
        new_record["cache_version"] = CACHE_VERSION
        new_record["adaptive_rule_version"] = RULE_VERSION
        new_record["target_semantics"] = "full_remaining_event_chunk"
        new_record["execute_semantics"] = "adaptive_prefix_of_remaining_event_chunk"
        new_record["execute_mask_key"] = "execute_mask"
        new_record["event_remaining_heuristic_waypoints_full"] = remaining
        new_record["adaptive_event_chunks"] = [[event_wps[idx] for idx in chunk] for chunk in chunks]
        new_record["adaptive_event_chunk_indices"] = chunks
        new_record["adaptive_chunk_id"] = int(chunk_id)
        new_record["adaptive_chunk_waypoints"] = selected_wps
        new_record["adaptive_chunk_event_indices"] = selected_indices
        new_record["target_valid_action_steps"] = target_valid
        new_record["execute_valid_action_steps"] = execute_valid
        new_record["adaptive_valid_action_steps"] = execute_valid
        new_record["adaptive_chunk_start_frame_idx"] = int(selected_wps[0]) if selected_wps else None
        new_record["adaptive_chunk_end_frame_idx"] = int(selected_wps[-1]) if selected_wps else None
        new_record["adaptive_next_replan_frame_idx"] = int(selected_wps[-1]) if selected_wps else None
        new_record["adaptive_previous_is_eval_plan_step"] = bool(record.get("is_eval_plan_step", True))
        new_record["is_eval_plan_step"] = bool(is_adaptive_plan_step(record, chunks, selected_indices))
        new_record["action_target_keypoint_frame_indices_full"] = list(
            record.get("action_target_keypoint_frame_indices") or []
        )
        new_record["execute_target_keypoint_frame_indices"] = selected_wps
        new_records.append(new_record)

        target_valid_counter[target_valid] += 1
        execute_valid_counter[execute_valid] += 1
        target_valid_by_task[record["task"]][target_valid] += 1
        execute_valid_by_task[record["task"]][execute_valid] += 1
        if new_record["is_eval_plan_step"]:
            eval_plan_by_task[record["task"]] += 1
        chunk_patterns[record["task"]][tuple(len(chunk) for chunk in chunks)] += 1
        sample_kind_counter[record.get("sample_kind", "")] += 1

    out_npz = out_dir / source_action_file.name
    arrays = {key: source_npz[key] for key in source_npz.files}
    arrays["action"] = action
    arrays["action_7d"] = action_7d
    arrays["action_mask"] = action_mask
    arrays["execute_mask"] = execute_mask
    np.savez_compressed(out_npz, **arrays)
    write_jsonl(out_dir / "sample_index.jsonl", new_records)
    copy_proprio_files(src_dir, out_dir)

    source_summary_path = src_dir / "summary.json"
    source_summary = read_json(source_summary_path) if source_summary_path.exists() else {}
    adaptive_eval_plan_rows = int(sum(eval_plan_by_task.values()))
    summary = dict(source_summary)
    summary.update(
        {
            "action": action_stats(action, action_mask, new_records),
            "execute_mask_stats": {
                "shape": [int(x) for x in execute_mask.shape],
                "valid_execute_steps": {str(k): int(v) for k, v in sorted(execute_valid_counter.items())},
                "valid_execute_steps_by_task": {
                    task: {str(k): int(v) for k, v in sorted(counter.items())}
                    for task, counter in sorted(execute_valid_by_task.items())
                },
            },
            "cache_version": CACHE_VERSION,
            "adaptive_rule_version": RULE_VERSION,
            "source_action_dir": str(src_dir),
            "source_action_file": str(source_action_file),
            "out_dir": str(out_dir),
            "action_horizon": horizon,
            "execute_horizon": horizon,
            "num_eval_plan_samples": adaptive_eval_plan_rows,
            "adaptive_num_eval_plan_samples": adaptive_eval_plan_rows,
            "cache_semantics": (
                "Training target remains the full current-to-event-end remaining action chunk from the "
                "source event cache. Rollout uses execute_mask to execute only the task-specific adaptive "
                "prefix. Rows/current/future schedule is unchanged."
            ),
            "row_count": int(len(new_records)),
            "sample_kind_counts": dict(sample_kind_counter),
            "target_valid_action_steps": {str(k): int(v) for k, v in sorted(target_valid_counter.items())},
            "target_valid_action_steps_by_task": {
                task: {str(k): int(v) for k, v in sorted(counter.items())}
                for task, counter in sorted(target_valid_by_task.items())
            },
            "adaptive_eval_plan_rows_by_task": dict(sorted(eval_plan_by_task.items())),
            "adaptive_chunk_patterns_by_task": {
                task: {str(list(pattern)): int(count) for pattern, count in sorted(counter.items())}
                for task, counter in sorted(chunk_patterns.items())
            },
            "files": {
                "actions_npz": str(out_npz),
                "sample_index": str(out_dir / "sample_index.jsonl"),
            },
        }
    )
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
