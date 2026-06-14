#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def infer_method(path: Path, summary: dict) -> str:
    text = path.as_posix()
    if "generic_vpp" in text:
        return "generic_vpp_full_remaining_adaptive_exec"
    if "full_remaining_adaptive_exec" in text:
        adapter = summary.get("policy_dir", "")
        if "generic_vpp" in adapter:
            return "generic_vpp_full_remaining_adaptive_exec"
        return "view_router_full_remaining_adaptive_exec"
    if "replan_adaptive" in text:
        return "view_router_replan_adaptive"
    if "full_event_no_replan" in text or "full_event" in text:
        return "view_router_full_event_no_replan"
    return "unknown"


def infer_ckpt(path: Path, summary: dict) -> str:
    name = path.parent.name
    match = re.search(r"ckpt(\d+|latest|last|best)", name)
    if match:
        return match.group(1)
    ckpt = str(summary.get("checkpoint", ""))
    match = re.search(r"checkpoint_step_(\d+)", ckpt)
    if match:
        return match.group(1)
    return Path(ckpt).name or "unknown"


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    rows = []
    for path in sorted(root.rglob("summary.json")):
        if "eval_" not in path.parent.name:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        episodes = int(summary.get("episodes", 0))
        successes = int(summary.get("successes", 0))
        rows.append(
            {
                "method": infer_method(path, summary),
                "ckpt": infer_ckpt(path, summary),
                "split": summary.get("split", "?"),
                "successes": successes,
                "episodes": episodes,
                "rate": float(summary.get("success_rate", 0.0)),
                "invalid": int(summary.get("invalid_actions", 0)),
                "path": path.parent.as_posix(),
            }
        )

    rows.sort(key=lambda row: (row["method"], row["split"], str(row["ckpt"])))
    print("method\tckpt\tsplit\tsuccess\tinvalid\tpath")
    for row in rows:
        print(
            f"{row['method']}\t{row['ckpt']}\t{row['split']}\t"
            f"{row['successes']}/{row['episodes']} ({row['rate']:.3f})\t"
            f"{row['invalid']}\t{row['path']}"
        )


if __name__ == "__main__":
    main()

