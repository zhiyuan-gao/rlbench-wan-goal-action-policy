#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


RULE_VERSION = "selected10_adaptive_chunks_20260602_v1"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def find_action_file(action_dir: Path) -> Path:
    matches = sorted(action_dir.glob("stage1_actions_h*_exec*.npz"))
    if not matches:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    if len(matches) > 1:
        raise ValueError(f"Expected one action npz in {action_dir}, found {matches}")
    return matches[0]


def validate_chunks(chunks: list[list[int]], n: int, task: str, event_idx: int) -> list[list[int]]:
    flat = [item for chunk in chunks for item in chunk]
    expected = list(range(n))
    if flat != expected:
        raise ValueError(f"{task} event {event_idx}: chunks {chunks} do not cover {expected}")
    if any(not chunk for chunk in chunks):
        raise ValueError(f"{task} event {event_idx}: empty chunk in {chunks}")
    if any(len(chunk) > 3 for chunk in chunks):
        raise ValueError(f"{task} event {event_idx}: chunk longer than horizon: {chunks}")
    return chunks


def singletons(n: int) -> list[list[int]]:
    return [[idx] for idx in range(n)]


def all_together(n: int) -> list[list[int]]:
    return [list(range(n))] if n > 0 else []


def adaptive_chunks(task: str, event_idx: int, n: int) -> list[list[int]]:
    if n <= 1:
        return singletons(n)

    if task == "meat_off_grill":
        if event_idx == 0:
            chunks = all_together(n)
        elif event_idx == 1 and n >= 3:
            chunks = [[0], list(range(1, n))]
        else:
            chunks = singletons(n)
    elif task == "open_drawer":
        chunks = all_together(n) if event_idx == 0 else singletons(n)
    elif task == "push_buttons":
        chunks = all_together(n)
    elif task == "put_money_in_safe":
        if event_idx == 0:
            chunks = all_together(n)
        elif event_idx == 1 and n >= 3:
            chunks = [[0], list(range(1, n))]
        else:
            chunks = singletons(n)
    elif task == "reach_and_drag":
        if event_idx == 0:
            chunks = all_together(n)
        elif event_idx == 1 and n >= 3:
            chunks = [[0], list(range(1, n))]
        else:
            chunks = singletons(n)
    elif task == "slide_block_to_target":
        chunks = all_together(n) if n == 2 else singletons(n)
    elif task == "stack_cups":
        if event_idx in (0, 2):
            chunks = all_together(n)
        elif event_idx in (1, 3) and n >= 3:
            chunks = [[0], list(range(1, n))]
        else:
            chunks = singletons(n)
    elif task == "stack_wine":
        if event_idx == 0 and n >= 3:
            chunks = [[0], list(range(1, n))]
        elif event_idx == 0 and n == 2:
            chunks = all_together(n)
        elif event_idx == 1:
            chunks = singletons(n)
        else:
            chunks = singletons(n)
    elif task == "sweep_to_dustpan":
        chunks = all_together(n)
    elif task == "turn_tap":
        chunks = singletons(n)
    else:
        raise ValueError(f"Unexpected task for selected10 adaptive rules: {task}")

    return validate_chunks(chunks, n, task, event_idx)


def chunk_for_remaining(record: dict, chunks: list[list[int]]) -> tuple[list[int], int]:
    event_wps = list(record.get("event_heuristic_waypoints") or [])
    remaining = list(record.get("event_remaining_heuristic_waypoints") or [])
    if not remaining:
        return [], -1
    try:
        first_idx = event_wps.index(remaining[0])
    except ValueError as exc:
        raise ValueError(
            f"{record.get('sample_id')}: first remaining waypoint {remaining[0]} not in event waypoints {event_wps}"
        ) from exc

    for chunk_id, chunk in enumerate(chunks):
        if first_idx in chunk:
            selected_indices = [idx for idx in chunk if idx >= first_idx and event_wps[idx] in remaining]
            return selected_indices, chunk_id
    raise ValueError(f"{record.get('sample_id')}: waypoint index {first_idx} not covered by chunks {chunks}")


def is_adaptive_plan_step(record: dict, chunks: list[list[int]], selected_indices: list[int]) -> bool:
    if record.get("sample_kind") == "adjusted_event":
        return True
    if record.get("sample_kind") != "event_replan_keypoint":
        return False
    event_wps = list(record.get("event_heuristic_waypoints") or [])
    remaining = list(record.get("event_remaining_heuristic_waypoints") or [])
    if not remaining:
        return False
    first_idx = event_wps.index(remaining[0])
    previous_idx = first_idx - 1
    if previous_idx < 0:
        return False
    return any(chunk[-1] == previous_idx for chunk in chunks)


def copy_proprio_files(src_dir: Path, out_dir: Path) -> None:
    for path in src_dir.glob("current_proprio_state_*"):
        if path.is_file():
            shutil.copy2(path, out_dir / path.name)


def action_stats(actions: np.ndarray, masks: np.ndarray, records: list[dict]) -> dict:
    valid = masks > 0.5
    train_rows = np.asarray([row.get("split") == "train" for row in records], dtype=np.bool_)
    train_valid = valid & train_rows[:, None]

    def stats_for(mask: np.ndarray) -> tuple[list[float], list[float]]:
        values = actions[mask]
        if values.size == 0:
            return [], []
        return (
            values.mean(axis=0).astype(float).tolist(),
            values.std(axis=0).astype(float).tolist(),
        )

    mean_all, std_all = stats_for(valid)
    mean_train, std_train = stats_for(train_valid)
    valid_values = actions[valid]
    return {
        "shape": [int(x) for x in actions.shape],
        "finite": bool(np.isfinite(actions).all()),
        "min_valid_all": valid_values.min(axis=0).astype(float).tolist(),
        "max_valid_all": valid_values.max(axis=0).astype(float).tolist(),
        "mean_valid_all": mean_all,
        "std_valid_all": std_all,
        "mean_valid_train": mean_train,
        "std_valid_train": std_train,
    }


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
    mask = np.asarray(source_npz["action_mask"], dtype=np.float32)
    if action.shape != action_7d.shape:
        raise ValueError(f"action shape {action.shape} != action_7d shape {action_7d.shape}")
    if action.shape[:2] != mask.shape:
        raise ValueError(f"action shape {action.shape} incompatible with mask {mask.shape}")
    if len(source_records) != action.shape[0]:
        raise ValueError(f"sample_index rows {len(source_records)} != action rows {action.shape[0]}")

    horizon = int(action.shape[1])
    if horizon != 3:
        raise ValueError(f"Selected10 adaptive rules expect action horizon 3, got {horizon}")

    new_action = np.zeros_like(action)
    new_action_7d = np.zeros_like(action_7d)
    new_mask = np.zeros_like(mask)
    new_records = []
    valid_counter = Counter()
    valid_by_task = defaultdict(Counter)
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
            for dst, src in enumerate(selected_action_indices):
                new_action[row_idx, dst] = action[row_idx, src]
                new_action_7d[row_idx, dst] = action_7d[row_idx, src]
                new_mask[row_idx, dst] = 1.0
            for dst in range(selected_len, horizon):
                new_action[row_idx, dst] = new_action[row_idx, selected_len - 1]
                new_action_7d[row_idx, dst] = new_action_7d[row_idx, selected_len - 1]

        new_record = dict(record)
        new_record["adaptive_rule_version"] = RULE_VERSION
        new_record["event_remaining_heuristic_waypoints_full"] = remaining
        new_record["adaptive_event_chunks"] = [[event_wps[idx] for idx in chunk] for chunk in chunks]
        new_record["adaptive_event_chunk_indices"] = chunks
        new_record["adaptive_chunk_id"] = int(chunk_id)
        new_record["adaptive_chunk_waypoints"] = selected_wps
        new_record["adaptive_chunk_event_indices"] = selected_indices
        new_record["adaptive_valid_action_steps"] = int(selected_len)
        new_record["valid_action_steps"] = int(selected_len)
        new_record["adaptive_chunk_start_frame_idx"] = int(selected_wps[0]) if selected_wps else None
        new_record["adaptive_chunk_end_frame_idx"] = int(selected_wps[-1]) if selected_wps else None
        new_record["adaptive_next_replan_frame_idx"] = int(selected_wps[-1]) if selected_wps else None
        new_record["adaptive_previous_is_eval_plan_step"] = bool(record.get("is_eval_plan_step", True))
        new_record["is_eval_plan_step"] = bool(is_adaptive_plan_step(record, chunks, selected_indices))
        new_record["action_target_keypoint_frame_indices_full"] = list(
            record.get("action_target_keypoint_frame_indices") or []
        )
        new_record["action_target_keypoint_frame_indices"] = selected_wps
        new_record["event_remaining_waypoint_count_full"] = int(record.get("event_remaining_waypoint_count") or 0)
        new_record["event_remaining_waypoint_count"] = int(selected_len)
        new_records.append(new_record)

        valid_counter[selected_len] += 1
        valid_by_task[record["task"]][selected_len] += 1
        if new_record["is_eval_plan_step"]:
            eval_plan_by_task[record["task"]] += 1
        chunk_patterns[record["task"]][tuple(len(chunk) for chunk in chunks)] += 1
        sample_kind_counter[record.get("sample_kind", "")] += 1

    out_npz = out_dir / source_action_file.name
    np.savez_compressed(
        out_npz,
        action=new_action,
        action_7d=new_action_7d,
        action_mask=new_mask,
        split=source_npz["split"],
        task_id=source_npz["task_id"],
        action_format=source_npz["action_format"],
        interval_length=source_npz["interval_length"],
        current_frame_idx=source_npz["current_frame_idx"],
        subgoal_frame_idx=source_npz["subgoal_frame_idx"],
        residual_video_frame_indices=source_npz["residual_video_frame_indices"],
        future_interval_length=source_npz["future_interval_length"],
        unique_future_frame_count=source_npz["unique_future_frame_count"],
        duplicate_future_frame_count=source_npz["duplicate_future_frame_count"],
        use_for_training=source_npz["use_for_training"],
    )
    write_jsonl(out_dir / "sample_index.jsonl", new_records)
    copy_proprio_files(src_dir, out_dir)

    source_summary_path = src_dir / "summary.json"
    source_summary = read_json(source_summary_path) if source_summary_path.exists() else {}
    adaptive_eval_plan_rows = int(sum(eval_plan_by_task.values()))
    summary = dict(source_summary)
    summary.update(
        {
            "action": action_stats(new_action, new_mask, new_records),
            "adaptive_rule_version": RULE_VERSION,
            "source_action_dir": str(src_dir),
            "source_action_file": str(source_action_file),
            "out_dir": str(out_dir),
            "action_horizon": horizon,
            "execute_horizon": horizon,
            "num_eval_plan_samples": adaptive_eval_plan_rows,
            "adaptive_num_eval_plan_samples": adaptive_eval_plan_rows,
            "adaptive_cache_semantics": (
                "Same row/current/future schedule as source event+ordinary cache, but action targets "
                "are truncated to task-specific adaptive chunks. Eval plan rows include event starts "
                "and adaptive chunk-boundary replan rows."
            ),
            "time_sampling": (
                "Source event-start, replan-keypoint, and ordinary rows are preserved. Each row targets "
                "the next task-specific adaptive chunk from current_frame_idx to event end; future pooled "
                "latents still end at the event boundary."
            ),
            "row_count": int(len(new_records)),
            "sample_kind_counts": dict(sample_kind_counter),
            "valid_action_steps": {str(k): int(v) for k, v in sorted(valid_counter.items())},
            "valid_action_steps_by_task": {
                task: {str(k): int(v) for k, v in sorted(counter.items())}
                for task, counter in sorted(valid_by_task.items())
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
