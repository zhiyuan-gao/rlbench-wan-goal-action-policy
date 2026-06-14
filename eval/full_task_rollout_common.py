import argparse
import importlib.util
import json
import math
import pickle
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
DATA_DIR = REPO_ROOT / "data"
if str(DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_DIR))

from action_model_inference import ActionPolicyRunner, as_latent_dict


VIEW_TO_ATTR = {
    "front": "front_rgb",
    "left_shoulder": "left_shoulder_rgb",
    "right_shoulder": "right_shoulder_rgb",
    "overhead": "overhead_rgb",
    "wrist": "wrist_rgb",
}


def normalize_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)


def rotvec_to_quat(rotvec):
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-8:
        quat = np.asarray([0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2], 1.0], dtype=np.float64)
    else:
        axis = rotvec / angle
        quat = np.concatenate([axis * math.sin(0.5 * angle), [math.cos(0.5 * angle)]])
    return normalize_quat(quat)


def rpy_to_quat(rpy):
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return normalize_quat(
        np.asarray(
            [
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ],
            dtype=np.float64,
        )
    )


def quat_mul(q1, q2):
    q1 = normalize_quat(q1)
    q2 = normalize_quat(q2)
    x1, y1, z1, w1 = np.moveaxis(q1, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(q2, -1, 0)
    return normalize_quat(
        np.stack(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            axis=-1,
        )
    )


def maybe_clip_delta(action_7d, max_translation, max_rotation_deg):
    action = np.asarray(action_7d, dtype=np.float64).copy()
    if max_translation is not None:
        norm = float(np.linalg.norm(action[:3]))
        if norm > max_translation:
            action[:3] *= max_translation / max(norm, 1e-12)
    if max_rotation_deg is not None:
        max_rot = math.radians(max_rotation_deg)
        norm = float(np.linalg.norm(action[3:6]))
        if norm > max_rot:
            action[3:6] *= max_rot / max(norm, 1e-12)
    return action


def delta_action_to_rlbench(action_7d, max_translation, max_rotation_deg):
    action_7d = maybe_clip_delta(action_7d, max_translation, max_rotation_deg)
    quat = rotvec_to_quat(action_7d[3:6])
    return np.concatenate([action_7d[:3], quat, [float(action_7d[6])]]).astype(np.float64)


def delta_action_to_absolute(action_7d, current_pose, max_translation, max_rotation_deg):
    action_7d = maybe_clip_delta(action_7d, max_translation, max_rotation_deg)
    current_pose = np.asarray(current_pose, dtype=np.float64)
    target_pos = current_pose[:3] + action_7d[:3]
    target_quat = quat_mul(rotvec_to_quat(action_7d[3:6]), current_pose[3:7])
    return np.concatenate([target_pos, target_quat, [float(action_7d[6])]]).astype(np.float64)


def lift3d_delta_action_to_absolute(action_7d, current_pose, max_translation):
    action_7d = np.asarray(action_7d, dtype=np.float64).copy()
    if max_translation is not None:
        norm = float(np.linalg.norm(action_7d[:3]))
        if norm > max_translation:
            action_7d[:3] *= max_translation / max(norm, 1e-12)
    current_pose = np.asarray(current_pose, dtype=np.float64)
    target_pos = current_pose[:3] + action_7d[:3]
    target_quat = rpy_to_quat(action_7d[3:6])
    return np.concatenate([target_pos, target_quat, [float(action_7d[6])]]).astype(np.float64)


def delta_rpy_action_to_absolute(action_7d, current_pose, max_translation, max_rotation_deg):
    action_7d = maybe_clip_delta(action_7d, max_translation, max_rotation_deg)
    current_pose = np.asarray(current_pose, dtype=np.float64)
    target_pos = current_pose[:3] + action_7d[:3]
    target_quat = quat_mul(rpy_to_quat(action_7d[3:6]), current_pose[3:7])
    return np.concatenate([target_pos, target_quat, [float(action_7d[6])]]).astype(np.float64)


def delta_rpy_action_to_rlbench(action_7d, max_translation, max_rotation_deg):
    action_7d = maybe_clip_delta(action_7d, max_translation, max_rotation_deg)
    quat = rpy_to_quat(action_7d[3:6])
    return np.concatenate([action_7d[:3], quat, [float(action_7d[6])]]).astype(np.float64)


def absolute_rotvec_action_to_rlbench(action_7d):
    action_7d = np.asarray(action_7d, dtype=np.float64)
    quat = rotvec_to_quat(action_7d[3:6])
    return np.concatenate([action_7d[:3], quat, [float(action_7d[6])]]).astype(np.float64)


def absolute_rpy_action_to_rlbench(action_7d):
    action_7d = np.asarray(action_7d, dtype=np.float64)
    quat = rpy_to_quat(action_7d[3:6])
    return np.concatenate([action_7d[:3], quat, [float(action_7d[6])]]).astype(np.float64)


def absolute8_action_to_rlbench(action_8d):
    action_8d = np.asarray(action_8d, dtype=np.float64)
    quat = normalize_quat(action_8d[3:7])
    return np.concatenate([action_8d[:3], quat, [float(action_8d[7])]]).astype(np.float64)


def normalize_action_format_name(action_format):
    action_format = str(action_format)
    if action_format == "tgm_abs_pose_bins_v1":
        return "absolute8"
    return action_format


def model_action_to_rlbench(action, action_format, max_translation, max_rotation_deg, obs=None, delta_execution_mode="relative"):
    action_format = normalize_action_format_name(action_format)
    if action_format == "absolute8":
        return absolute8_action_to_rlbench(action)
    if action_format == "absolute7":
        return absolute_rotvec_action_to_rlbench(action)
    if action_format == "absolute_rpy7":
        return absolute_rpy_action_to_rlbench(action)
    if action_format == "lift3d_delta7":
        if obs is None or not hasattr(obs, "gripper_pose"):
            raise ValueError("action_format=lift3d_delta7 requires obs.gripper_pose.")
        return lift3d_delta_action_to_absolute(action, obs.gripper_pose, max_translation)
    if action_format == "mole_delta_rpy7":
        if delta_execution_mode == "absolute_from_obs":
            if obs is None or not hasattr(obs, "gripper_pose"):
                raise ValueError("delta_execution_mode=absolute_from_obs requires obs.gripper_pose.")
            return delta_rpy_action_to_absolute(action, obs.gripper_pose, max_translation, max_rotation_deg)
        return delta_rpy_action_to_rlbench(action, max_translation, max_rotation_deg)
    if delta_execution_mode == "absolute_from_obs":
        if obs is None or not hasattr(obs, "gripper_pose"):
            raise ValueError("delta_execution_mode=absolute_from_obs requires obs.gripper_pose.")
        return delta_action_to_absolute(action, obs.gripper_pose, max_translation, max_rotation_deg)
    return delta_action_to_rlbench(action, max_translation, max_rotation_deg)


def read_records(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def selected_episode_rows(
    records,
    split,
    tasks,
    episode_contains,
    max_episodes,
    max_episodes_per_task,
    num_shards=1,
    shard_index=0,
    include_replan_plan_steps=False,
    replan_stride=1,
):
    tasks = set(tasks or [])
    episode_contains = episode_contains or []
    grouped = defaultdict(list)
    selected = []
    per_task = defaultdict(int)

    for record in records:
        if split and record.get("split") != split:
            continue
        if tasks and record.get("task") not in tasks:
            continue
        if episode_contains and not any(token in record.get("episode_dir", "") for token in episode_contains):
            continue
        is_plan_step = bool(record.get("is_eval_plan_step", True))
        if (
            not is_plan_step
            and include_replan_plan_steps
            and record.get("sample_kind") == "event_replan_keypoint"
        ):
            event_count = int(record.get("event_waypoint_count") or 0)
            remaining_count = int(record.get("event_remaining_waypoint_count") or 0)
            progressed = event_count - remaining_count
            is_plan_step = progressed > 0 and progressed % max(int(replan_stride), 1) == 0
        if not is_plan_step:
            continue
        grouped[record["episode_dir"]].append(record)

    for episode_dir, rows in grouped.items():
        task = rows[0]["task"]
        if max_episodes is not None and len(selected) >= max_episodes:
            break
        if max_episodes_per_task is not None and per_task[task] >= max_episodes_per_task:
            continue
        selected.append((episode_dir, sort_episode_rows(rows)))
        per_task[task] += 1

    if not selected:
        raise RuntimeError("No evaluation episodes matched the requested filters.")
    num_shards = max(int(num_shards), 1)
    shard_index = int(shard_index)
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"shard_index={shard_index} must be in [0, {num_shards})")
    if num_shards > 1:
        selected = [item for idx, item in enumerate(selected) if idx % num_shards == shard_index]
    if not selected:
        raise RuntimeError(
            f"No evaluation episodes matched shard {shard_index}/{num_shards}. "
            "Use fewer shards or a broader episode filter."
        )
    return selected


def sort_episode_rows(rows):
    return sorted(
        rows,
        key=lambda r: (
            int(r["segment_idx"]),
            int(r["interval_start_frame_idx"]),
            int(r["subgoal_frame_idx"]),
            int(r["current_frame_idx"]),
        ),
    )


def load_demo(record_or_episode_dir):
    if isinstance(record_or_episode_dir, dict):
        demo_path = record_or_episode_dir.get("low_dim_obs_path")
        if demo_path:
            demo_path = Path(demo_path)
        else:
            demo_path = Path(record_or_episode_dir["episode_dir"]) / "low_dim_obs.pkl"
    else:
        demo_path = Path(record_or_episode_dir) / "low_dim_obs.pkl"
    with demo_path.open("rb") as f:
        return pickle.load(f)


def load_action_cache(action_dir):
    files = sorted(Path(action_dir).glob("stage1_actions_h*_exec*.npz"))
    if not files:
        raise FileNotFoundError(f"No stage1_actions_h*_exec*.npz in {action_dir}")
    return files[0], np.load(files[0], mmap_mode="r")


def mask_array(action_npz, key):
    if key not in action_npz:
        raise KeyError(f"Action cache does not contain mask key '{key}'. Available keys: {list(action_npz.files)}")
    return action_npz[key]


def action_array(action_npz):
    return action_npz["action"] if "action" in action_npz else action_npz["action_7d"]


def camera_config(enabled, image_size):
    from rlbench.observation_config import CameraConfig

    return CameraConfig(
        rgb=enabled,
        depth=False,
        point_cloud=False,
        mask=False,
        image_size=(image_size, image_size),
    )


def make_obs_config(enabled_views, image_size):
    from rlbench.observation_config import ObservationConfig

    views = set(enabled_views)
    return ObservationConfig(
        left_shoulder_camera=camera_config("left_shoulder" in views, image_size),
        right_shoulder_camera=camera_config("right_shoulder" in views, image_size),
        overhead_camera=camera_config("overhead" in views, image_size),
        wrist_camera=camera_config("wrist" in views, image_size),
        front_camera=camera_config("front" in views, image_size),
        joint_velocities=True,
        joint_positions=True,
        joint_forces=False,
        gripper_open=True,
        gripper_pose=True,
        gripper_matrix=False,
        gripper_joint_positions=True,
        gripper_touch_forces=False,
        task_low_dim_state=True,
    )


def make_action_mode(
    arm_mode,
    collision_checking,
    absolute_mode=False,
    gripper_open_threshold=0.95,
    stop_on_success=True,
):
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import (
        EndEffectorPoseViaIK,
        EndEffectorPoseViaPlanning,
        assert_action_shape,
        assert_unit_quaternion,
        calculate_delta_pose,
    )
    try:
        from rlbench.action_modes.arm_action_modes import RelativeFrame
    except ImportError:
        class RelativeFrame:
            WORLD = "world"
            EE = "end effector"
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.action_modes.gripper_action_modes import Discrete
    from pyrep.const import ConfigurationPathAlgorithms as Algos, ObjectType
    from pyrep.errors import ConfigurationPathError

    class EndEffectorPoseViaPlanningWithSuccessStop(EndEffectorPoseViaPlanning):
        def __init__(self, *args, stop_on_success=True, **kwargs):
            super().__init__(*args, **kwargs)
            self._stop_on_success = bool(stop_on_success)

        def action(self, scene, action, ignore_collisions=None):
            assert_action_shape(action, (7,))
            assert_unit_quaternion(action[3:])
            frame = getattr(self, "_frame", RelativeFrame.WORLD)
            world_frame = getattr(RelativeFrame, "WORLD", "world")
            ee_frame = getattr(RelativeFrame, "EE", "end effector")
            if not self._absolute_mode and frame != ee_frame:
                action = calculate_delta_pose(scene.robot, action)
            relative_to = None if frame == world_frame or frame == "world" else scene.robot.arm.get_tip()
            self._quick_boundary_check(scene, action)

            if ignore_collisions is None:
                ignore_collisions = not self._collision_checking
            ignore_collisions = bool(ignore_collisions)

            colliding_shapes = []
            if not ignore_collisions:
                if self._robot_shapes is None:
                    self._robot_shapes = scene.robot.arm.get_objects_in_tree(
                        object_type=ObjectType.SHAPE
                    )
                if scene.robot.arm.check_arm_collision():
                    grasped_objects = scene.robot.gripper.get_grasped_objects()
                    colliding_shapes = [
                        shape
                        for shape in scene.pyrep.get_objects_in_tree(object_type=ObjectType.SHAPE)
                        if (
                            shape.is_collidable()
                            and shape not in self._robot_shapes
                            and shape not in grasped_objects
                            and scene.robot.arm.check_arm_collision(shape)
                        )
                    ]
                    [shape.set_collidable(False) for shape in colliding_shapes]

            try:
                try:
                    path = scene.robot.arm.get_path(
                        action[:3],
                        quaternion=action[3:],
                        ignore_collisions=ignore_collisions,
                        relative_to=relative_to,
                        trials=100,
                        max_configs=10,
                        max_time_ms=10,
                        trials_per_goal=5,
                        algorithm=Algos.RRTConnect,
                    )
                except ConfigurationPathError as exc:
                    if ignore_collisions:
                        raise InvalidActionError(
                            "A path could not be found. Most likely due to the target "
                            "being inaccessible or a collision was detected."
                        ) from exc
                    path = scene.robot.arm.get_path(
                        action[:3],
                        quaternion=action[3:],
                        ignore_collisions=True,
                        relative_to=relative_to,
                        trials=100,
                        max_configs=10,
                        max_time_ms=10,
                        trials_per_goal=5,
                        algorithm=Algos.RRTConnect,
                    )
            finally:
                [shape.set_collidable(True) for shape in colliding_shapes]

            done = False
            while not done:
                done = path.step()
                scene.step()
                callable_each_step = getattr(self, "_callable_each_step", None)
                if callable_each_step is not None:
                    callable_each_step(scene.get_observation())
                if self._stop_on_success and callable_each_step is None:
                    success, _ = scene.task.success()
                    if success:
                        break

    class DiscreteWithOpenThreshold(Discrete):
        def __init__(self, open_threshold, attach_grasped_objects=True, detach_before_open=True):
            super().__init__(attach_grasped_objects, detach_before_open)
            self._open_threshold = float(open_threshold)

        def action(self, scene, action):
            assert_action_shape(action, self.action_shape(scene.robot))
            if 0.0 > action[0] > 1.0:
                raise InvalidActionError("Gripper action expected to be within 0 and 1.")
            open_condition = all(
                x > self._open_threshold for x in scene.robot.gripper.get_open_amount()
            )
            current_ee = 1.0 if open_condition else 0.0
            action = float(action[0] > 0.5)

            if current_ee != action:
                if not self._detach_before_open:
                    self._actuate(action, scene)
                if action == 0.0 and self._attach_grasped_objects:
                    for g_obj in scene.task.get_graspable_objects():
                        scene.robot.gripper.grasp(g_obj)
                else:
                    scene.robot.gripper.release()
                if self._detach_before_open:
                    self._actuate(action, scene)
                if action == 1.0:
                    for _ in range(10):
                        scene.pyrep.step()
                        scene.task.step()

    if arm_mode == "planning":
        arm = EndEffectorPoseViaPlanningWithSuccessStop(
            absolute_mode=absolute_mode,
            collision_checking=collision_checking,
            stop_on_success=stop_on_success,
        )
    elif arm_mode == "ik":
        arm = EndEffectorPoseViaIK(absolute_mode=absolute_mode, collision_checking=collision_checking)
    else:
        raise ValueError(f"Unknown arm mode: {arm_mode}")
    return MoveArmThenGripper(arm, DiscreteWithOpenThreshold(gripper_open_threshold))


def observation_images(obs, views):
    images = {}
    for view in views:
        attr = VIEW_TO_ATTR[view]
        frame = getattr(obs, attr, None)
        if frame is None:
            continue
        if frame.dtype != np.uint8:
            if np.nanmax(frame) <= 1.0:
                frame = frame * 255.0
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        images[view] = frame
    return images


def observation_frame(obs, views):
    images = observation_images(obs, views)
    frames = [images[v] for v in views if v in images]
    if not frames:
        return None
    return np.concatenate(frames, axis=1)


def obs_gripper_open_095(obs):
    gripper_joint_positions = getattr(obs, "gripper_joint_positions", None)
    if gripper_joint_positions is None:
        return float(obs.gripper_open)
    gripper_joint_positions = np.asarray(gripper_joint_positions, dtype=np.float32)
    if gripper_joint_positions.size == 0:
        return float(obs.gripper_open)
    return float(float(gripper_joint_positions[0]) / 0.04 > 0.95)


def demo_absolute_action_chunk(demo, record, horizon):
    observations = getattr(demo, "_observations", demo)
    t = int(record["current_frame_idx"])
    end = int(record["subgoal_frame_idx"])
    action = np.zeros((horizon, 8), dtype=np.float32)
    mask = np.zeros((horizon,), dtype=np.float32)
    for i in range(horizon):
        dst = t + i + 1
        if dst > end or dst >= len(observations):
            continue
        obs = observations[dst]
        pose = np.asarray(obs.gripper_pose, dtype=np.float32)
        if pose.shape != (7,):
            raise ValueError(f"Expected gripper_pose shape (7,), got {pose.shape}")
        action[i, :7] = pose
        action[i, 7] = obs_gripper_open_095(obs)
        mask[i] = 1.0
    return action, mask


def infer_policy_action_format(policy):
    if policy is None:
        return "delta7"
    cfg = getattr(policy, "cfg", {}) or {}
    if "action_format" in cfg:
        return normalize_action_format_name(cfg["action_format"])
    if int(cfg.get("action_dim", 7)) == 8:
        return "absolute8"
    return "delta7"


def infer_target_action_format(action_npz, args):
    if args.target_source == "demo_absolute":
        return "absolute8"
    if "action_format" in action_npz:
        value = action_npz["action_format"]
        if getattr(value, "shape", ()) == ():
            return normalize_action_format_name(value.item())
        return normalize_action_format_name(value)
    arr = action_array(action_npz)
    if int(arr.shape[-1]) == 8:
        return "absolute8"
    return "delta7"


class CachedVideoLatentProvider:
    def __init__(self, latent_dir):
        self.latent_dir = Path(latent_dir).resolve()
        latent_path = self.latent_dir / "video_latents.npy"
        if not latent_path.exists():
            raise FileNotFoundError(latent_path)
        self.video_latents = np.load(latent_path, mmap_mode="r")
        if self.video_latents.ndim == 2:
            self.num_tokens = 1
        elif self.video_latents.ndim == 3:
            self.num_tokens = int(self.video_latents.shape[1])
        else:
            raise ValueError(f"{latent_path} must have shape [N,D] or [N,L,D], got {self.video_latents.shape}")

        row_idx_path = self.latent_dir / "row_idx.npy"
        self.row_to_local = None
        if row_idx_path.exists():
            row_idx = np.load(row_idx_path)
            self.row_to_local = {int(row): int(i) for i, row in enumerate(row_idx)}
        self.type_ids = self._load_ids("video_latent_type_ids.npy")
        self.view_ids = self._load_ids("video_latent_view_ids.npy")
        self.time_ids = self._load_ids("video_latent_time_ids.npy")
        schema_path = self.latent_dir / "token_schema.json"
        self.token_schema = {}
        if schema_path.exists():
            self.token_schema = json.loads(schema_path.read_text(encoding="utf-8"))

    def _load_ids(self, filename):
        path = self.latent_dir / filename
        if not path.exists():
            return None
        return np.load(path, mmap_mode="r")

    def _local_idx(self, row_idx):
        if self.row_to_local is None:
            return int(row_idx)
        return self.row_to_local[int(row_idx)]

    def has_row(self, row_idx):
        if self.row_to_local is None:
            return 0 <= int(row_idx) < len(self.video_latents)
        return int(row_idx) in self.row_to_local

    def _ids_for_row(self, ids, local_idx):
        if ids is None:
            return None
        if ids.ndim == 1:
            return np.asarray(ids, dtype=np.int64)
        return np.asarray(ids[local_idx], dtype=np.int64)

    def get(self, obs, record):
        local_idx = self._local_idx(int(record["row_idx"]))
        tokens = self.video_latents[local_idx]
        if tokens.ndim == 1:
            tokens = tokens[None, :]
        out = {"tokens": np.asarray(tokens, dtype=np.float32)}
        type_ids = self._ids_for_row(self.type_ids, local_idx)
        view_ids = self._ids_for_row(self.view_ids, local_idx)
        time_ids = self._ids_for_row(self.time_ids, local_idx)
        if type_ids is not None:
            out["type_ids"] = type_ids
        if view_ids is not None:
            out["view_ids"] = view_ids
        if time_ids is not None:
            out["time_ids"] = time_ids
        return out


class OnlineCurrentFrameCachedResidualProvider(CachedVideoLatentProvider):
    def __init__(
        self,
        latent_dir,
        encoder="dinov2",
        dinov2_model="facebook/dinov2-base",
        dinov2_cache_dir=None,
        dinov2_local_files_only=False,
        dinov2_batch_size=16,
        pixel_size=16,
        device="cuda",
    ):
        super().__init__(latent_dir)
        schema_name = str(self.token_schema.get("schema") or "")
        self.view_names = list(self.token_schema.get("view_names") or ["front", "left_shoulder", "right_shoulder"])
        self.num_current_tokens = int(self.token_schema.get("num_current_tokens") or len(self.view_names))

        current_token_mode = self.token_schema.get("current_token_mode")
        if current_token_mode is None:
            if "patches_per_view" in self.token_schema or schema_name.startswith("current_patch"):
                current_token_mode = "patch"
            else:
                current_token_mode = "pooled"
        self.current_token_mode = str(current_token_mode)

        current_tokens_per_view = self.token_schema.get("current_tokens_per_view")
        if current_tokens_per_view is None:
            if self.current_token_mode == "patch" and "patches_per_view" in self.token_schema:
                current_tokens_per_view = self.token_schema["patches_per_view"]
            elif self.view_names and self.num_current_tokens % len(self.view_names) == 0:
                current_tokens_per_view = self.num_current_tokens // len(self.view_names)
            else:
                current_tokens_per_view = 1
        self.current_tokens_per_view = int(current_tokens_per_view)

        include_current_frames = self.token_schema.get("include_current_frames")
        if include_current_frames is None:
            include_current_frames = bool(
                self.num_current_tokens > 0
                and (
                    schema_name.startswith("current_")
                    or "num_current_tokens" in self.token_schema
                    or "patches_per_view" in self.token_schema
                )
            )
        if not include_current_frames or self.num_current_tokens <= 0:
            raise ValueError(
                "Online current-frame replacement requires a latent cache exported with current RGB tokens."
            )
        if self.num_current_tokens != len(self.view_names) * self.current_tokens_per_view:
            raise ValueError(
                f"Current-token schema mismatch: num_current_tokens={self.num_current_tokens}, "
                f"views={self.view_names}, current_tokens_per_view={self.current_tokens_per_view}."
            )
        if encoder == "dinov2":
            from export_video_latent_cache import DinoV2Encoder

            self.encoder = DinoV2Encoder(
                dinov2_model,
                device,
                Path(dinov2_cache_dir).resolve() if dinov2_cache_dir else None,
                dinov2_local_files_only,
                dinov2_batch_size,
            )
        elif encoder == "pixel":
            from export_video_latent_cache import PixelEncoder

            self.encoder = PixelEncoder(pixel_size)
        else:
            raise ValueError(f"Unknown online current encoder: {encoder}")
        self.required_obs_views = tuple(self.view_names)

    def _current_tokens(self, obs):
        images = observation_images(obs, self.view_names)
        missing = [view for view in self.view_names if view not in images]
        if missing:
            raise ValueError(f"Current observation is missing RGB views required for online current latents: {missing}")
        frames = [images[view] for view in self.view_names]
        if self.current_token_mode == "patch":
            tokens = self.encoder.encode_many_patch_tokens(frames)
            tokens = tokens.reshape(self.num_current_tokens, -1)
        elif self.current_token_mode == "pooled":
            tokens = self.encoder.encode_many(frames)
        else:
            raise ValueError(f"Unsupported online current token mode: {self.current_token_mode}")
        tokens = tokens.astype(np.float32)
        if tokens.shape[0] != self.num_current_tokens:
            raise ValueError(f"Encoded {tokens.shape[0]} current tokens, expected {self.num_current_tokens}")
        return tokens

    def get(self, obs, record):
        out = super().get(obs, record)
        tokens = np.asarray(out["tokens"], dtype=np.float32).copy()
        current_tokens = self._current_tokens(obs)
        if current_tokens.shape[-1] != tokens.shape[-1]:
            raise ValueError(
                f"Online current latent dim {current_tokens.shape[-1]} does not match cached latent dim {tokens.shape[-1]}"
            )
        tokens[: self.num_current_tokens] = current_tokens
        out["tokens"] = tokens
        return out


class ExternalVideoLatentProvider:
    def __init__(self, provider_path, provider_args, obs_views):
        provider_path = Path(provider_path).resolve()
        if not provider_path.exists():
            raise FileNotFoundError(provider_path)
        spec = importlib.util.spec_from_file_location("external_video_latent_provider", provider_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, "create_provider"):
            self.provider = module.create_provider(provider_args)
        elif hasattr(module, "VideoLatentProvider"):
            self.provider = module.VideoLatentProvider(**provider_args)
        else:
            raise ValueError(f"{provider_path} must define create_provider(args) or VideoLatentProvider.")
        self.obs_views = obs_views

    def get(self, obs, record):
        images = observation_images(obs, self.obs_views)
        if hasattr(self.provider, "encode"):
            output = self.provider.encode(obs=obs, images=images, record=record)
        elif callable(self.provider):
            output = self.provider(obs=obs, images=images, record=record)
        else:
            raise TypeError("Video latent provider must be callable or expose encode(obs, images, record).")
        return as_latent_dict(output)


def parse_provider_args(items):
    args = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Provider args must use key=value format, got {item}")
        key, value = item.split("=", 1)
        args[key] = value
    return args


def summarize_results(results):
    per_task = {}
    for result in results:
        task = result["task"]
        item = per_task.setdefault(
            task,
            {
                "episodes": 0,
                "successes": 0,
                "invalid_actions": 0,
                "executed_actions": 0,
                "skipped_plan_rows": 0,
            },
        )
        item["episodes"] += 1
        item["successes"] += int(result["success"])
        item["invalid_actions"] += int(result["invalid_actions"])
        item["executed_actions"] += int(result["executed_actions"])
        item["skipped_plan_rows"] += int(result.get("skipped_plan_rows", 0))
    for item in per_task.values():
        item["success_rate"] = item["successes"] / max(item["episodes"], 1)
    successes = sum(int(r["success"]) for r in results)
    return {
        "episodes": len(results),
        "successes": int(successes),
        "success_rate": successes / max(len(results), 1),
        "invalid_actions": int(sum(r["invalid_actions"] for r in results)),
        "executed_actions": int(sum(r["executed_actions"] for r in results)),
        "skipped_plan_rows": int(sum(r.get("skipped_plan_rows", 0) for r in results)),
        "per_task": dict(sorted(per_task.items())),
    }


def run_episode(task_env, policy, latent_provider, action_npz, episode_rows, args, out_dir, invalid_action_error):
    first = episode_rows[0]
    demo = load_demo(first)
    descriptions, obs = task_env.reset_to_demo(demo)

    writer = None
    mp4_path = None
    if args.record_video:
        import imageio.v2 as imageio

        safe_id = f"{first['task']}__{first['variation']}__{first['episode']}__{args.eval_mode}"
        mp4_path = out_dir / "videos" / f"{safe_id}.mp4"
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(mp4_path), fps=args.video_fps)
        frame = observation_frame(obs, args.record_view)
        if frame is not None:
            writer.append_data(frame)

    success = False
    terminate = False
    last_reward = 0.0
    executed_actions = 0
    invalid_actions = 0
    skipped_plan_rows = 0
    error = None
    step_logs = []
    action_format = infer_policy_action_format(policy) if args.action_source == "pred" else infer_target_action_format(action_npz, args)

    try:
        for record in episode_rows:
            row_idx = int(record["row_idx"])
            if args.action_source != "target" and hasattr(latent_provider, "has_row") and not latent_provider.has_row(row_idx):
                skipped_plan_rows += 1
                continue
            if args.action_source == "target" and args.target_source == "demo_absolute":
                target_action_chunk, target_mask = demo_absolute_action_chunk(demo, record, args.execute_horizon)
                mask = target_mask
            else:
                target_action_chunk = None
                mask = np.asarray(mask_array(action_npz, args.execute_mask_key)[row_idx], dtype=np.float32)
            valid_count = int((mask > 0.5).sum())
            execute_count = min(args.execute_horizon, valid_count)
            if execute_count <= 0:
                continue

            if args.action_source == "target":
                if args.target_source == "demo_absolute":
                    action_chunk = target_action_chunk
                else:
                    action_chunk = np.asarray(action_array(action_npz)[row_idx], dtype=np.float32)
                action_format = infer_target_action_format(action_npz, args)
            else:
                latent_output = latent_provider.get(obs, record)
                action_chunk = policy.sample_action_chunk(row_idx, obs, latent_output)
                action_format = infer_policy_action_format(policy)

            for action_step in range(execute_count):
                target_for_log = None
                action_error_for_log = None
                if args.save_step_logs and args.action_source != "target" and args.target_source == "cache_delta":
                    target_chunk_for_log = np.asarray(action_array(action_npz)[row_idx], dtype=np.float32)
                    if action_step < len(target_chunk_for_log):
                        target_for_log = target_chunk_for_log[action_step]
                        pred_for_log = np.asarray(action_chunk[action_step], dtype=np.float32)
                        action_error_for_log = pred_for_log - target_for_log
                rlbench_action = model_action_to_rlbench(
                    action_chunk[action_step],
                    action_format,
                    args.max_translation,
                    args.max_rotation_deg,
                    obs=obs,
                    delta_execution_mode=args.delta_execution_mode,
                )
                log_item = None
                if args.save_step_logs:
                    log_item = {
                        "sample_id": record["sample_id"],
                        "row_idx": row_idx,
                        "action_step": int(action_step),
                        "action": np.asarray(action_chunk[action_step], dtype=np.float32).tolist(),
                        "rlbench_action": np.asarray(rlbench_action, dtype=np.float64).tolist(),
                    }
                    if target_for_log is not None and action_error_for_log is not None:
                        log_item["target_action"] = np.asarray(target_for_log, dtype=np.float32).tolist()
                        log_item["action_error"] = np.asarray(action_error_for_log, dtype=np.float32).tolist()
                        log_item["xyz_l2_error"] = float(np.linalg.norm(action_error_for_log[:3]))
                        log_item["rpy_l2_error"] = float(np.linalg.norm(action_error_for_log[3:6]))
                        log_item["mae6_error"] = float(np.mean(np.abs(action_error_for_log[:6])))
                        log_item["gripper_abs_error"] = float(abs(action_error_for_log[6]))
                try:
                    obs, reward, terminate = task_env.step(rlbench_action)
                    last_reward = float(reward)
                    executed_actions += 1
                    success = bool(reward >= 1.0)
                except invalid_action_error as exc:
                    invalid_actions += 1
                    error = f"{type(exc).__name__}: {exc}"
                    if log_item is not None:
                        log_item.update(
                            {
                                "status": "invalid_action",
                                "reward": float(last_reward),
                                "terminate": bool(terminate),
                                "error": error,
                            }
                        )
                        step_logs.append(log_item)
                    if not args.continue_after_invalid:
                        raise
                    continue

                if writer is not None:
                    frame = observation_frame(obs, args.record_view)
                    if frame is not None:
                        writer.append_data(frame)
                if log_item is not None:
                    log_item.update(
                        {
                            "status": "ok",
                            "reward": float(reward),
                            "terminate": bool(terminate),
                        }
                    )
                    step_logs.append(log_item)
                if success or terminate:
                    break
            if success or terminate:
                break
    except Exception as exc:
        if error is None:
            error = f"{type(exc).__name__}: {exc}"
        if args.verbose_errors:
            traceback.print_exc()
    finally:
        if writer is not None:
            writer.close()

    return {
        "task": first["task"],
        "variation": first["variation"],
        "episode": first["episode"],
        "episode_dir": first["episode_dir"],
        "descriptions": descriptions,
        "eval_mode": args.eval_mode,
        "action_source": args.action_source,
        "target_source": args.target_source,
        "arm_mode": args.arm_mode,
        "arm_success_stop": getattr(args, "current_arm_success_stop", "break"),
        "gripper_exec_open_threshold": float(args.gripper_exec_open_threshold),
        "arm_absolute_mode": bool(
            args.arm_absolute_mode or action_format in ("absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7")
        ),
        "action_format": action_format,
        "success": bool(success),
        "terminate": bool(terminate),
        "last_reward": float(last_reward),
        "executed_actions": int(executed_actions),
        "invalid_actions": int(invalid_actions),
        "skipped_plan_rows": int(skipped_plan_rows),
        "num_plan_rows": int(len(episode_rows)),
        "error": error,
        "video_path": str(mp4_path) if mp4_path is not None else None,
        "step_logs": step_logs,
    }


def run_full_task_rollout(args, latent_provider):
    from rlbench.backend.exceptions import InvalidActionError
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    action_dir = Path(args.action_dir).resolve()
    feature_dir = Path(args.feature_dir).resolve()
    records = read_records(action_dir / "sample_index.jsonl")
    action_file, action_npz = load_action_cache(action_dir)
    episode_items = selected_episode_rows(
        records,
        args.split,
        args.task,
        args.episode_contains,
        args.max_episodes,
        args.max_episodes_per_task,
        args.num_shards,
        args.shard_index,
        args.include_replan_plan_steps,
        args.execute_horizon,
    )

    policy = None
    if args.action_source == "pred":
        policy = ActionPolicyRunner(
            args.policy_dir,
            checkpoint=args.checkpoint,
            action_dir=action_dir,
            feature_dir=feature_dir,
            sample_steps=args.sample_steps,
            device=args.device,
            amp=args.amp,
            amp_dtype=args.amp_dtype,
            seed=args.seed,
        )
    action_format = infer_policy_action_format(policy) if policy is not None else infer_target_action_format(action_npz, args)
    arm_absolute_mode = bool(
        args.arm_absolute_mode
        or action_format in ("absolute7", "absolute8", "absolute_rpy7", "lift3d_delta7")
        or args.delta_execution_mode == "absolute_from_obs"
    )

    enabled_views = set(args.obs_view)
    if hasattr(latent_provider, "required_obs_views"):
        enabled_views.update(getattr(latent_provider, "required_obs_views"))
    if args.record_video:
        enabled_views.update(args.record_view)
    obs_config = make_obs_config(enabled_views, args.image_size)
    action_mode = make_action_mode(
        args.arm_mode,
        args.collision_checking,
        absolute_mode=arm_absolute_mode,
        gripper_open_threshold=args.gripper_exec_open_threshold,
        stop_on_success=True,
    )
    continue_arm_on_success_tasks = set(args.continue_arm_on_success_task or [])
    env = Environment(
        action_mode,
        dataset_root="",
        obs_config=obs_config,
        headless=(not bool(args.record_video)) or bool(args.record_video_headless),
        static_positions=False,
        arm_max_velocity=args.arm_max_velocity,
        arm_max_acceleration=args.arm_max_acceleration,
    )

    results = []
    current_task = None
    task_env = None
    try:
        env.launch()
        for episode_i, (_, rows) in enumerate(episode_items, start=1):
            task_name = rows[0]["task"]
            if current_task != task_name:
                arm_success_stop = "continue" if task_name in continue_arm_on_success_tasks else "break"
                arm_action_mode = getattr(action_mode, "arm_action_mode", None)
                if hasattr(arm_action_mode, "_stop_on_success"):
                    arm_action_mode._stop_on_success = arm_success_stop == "break"
                args.current_arm_success_stop = arm_success_stop
                task_env = env.get_task(name_to_task_class(task_name))
                current_task = task_name
            result = run_episode(task_env, policy, latent_provider, action_npz, rows, args, out_dir, InvalidActionError)
            results.append(result)
            status = "SUCCESS" if result["success"] else "FAIL"
            print(
                f"episode={episode_i}/{len(episode_items)} task={task_name} "
                f"{rows[0]['variation']}/{rows[0]['episode']} {status} "
                f"actions={result['executed_actions']} invalid={result['invalid_actions']} error={result['error']}",
                flush=True,
            )
            if args.write_every and episode_i % args.write_every == 0:
                write_json(out_dir / "results.json", results)
                write_json(out_dir / "summary.json", summarize_results(results))
    finally:
        env.shutdown()

    summary = summarize_results(results)
    summary.update(
        {
            "eval_mode": args.eval_mode,
            "action_source": args.action_source,
            "target_source": args.target_source,
            "policy_dir": str(Path(args.policy_dir).resolve()) if args.policy_dir else None,
            "checkpoint": args.checkpoint,
            "action_dir": str(action_dir),
            "feature_dir": str(feature_dir),
            "action_file": str(Path(action_file).resolve()),
            "split": args.split,
            "num_shards": int(args.num_shards),
            "shard_index": int(args.shard_index),
            "execute_horizon": int(args.execute_horizon),
            "execute_mask_key": args.execute_mask_key,
            "include_replan_plan_steps": bool(args.include_replan_plan_steps),
            "sample_steps": int(args.sample_steps),
            "arm_mode": args.arm_mode,
            "continue_arm_on_success_tasks": sorted(continue_arm_on_success_tasks),
            "gripper_exec_open_threshold": float(args.gripper_exec_open_threshold),
            "arm_absolute_mode": bool(arm_absolute_mode),
            "action_format": action_format,
            "delta_execution_mode": args.delta_execution_mode,
            "max_translation": args.max_translation,
            "max_rotation_deg": args.max_rotation_deg,
            "record_video": bool(args.record_video),
        }
    )
    write_json(out_dir / "results.json", results)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def add_common_rollout_args(parser):
    parser.add_argument("--policy-dir", required=True)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--action-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--episode-contains", action="append", default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-episodes-per-task", type=int, default=None)
    parser.add_argument(
        "--include-replan-plan-steps",
        action="store_true",
        help=(
            "Also evaluate event_replan_keypoint rows as oracle plan steps. "
            "Rows are subsampled by --execute-horizon so horizon=2 resumes after every two event waypoints."
        ),
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--action-source", choices=("pred", "target"), default="pred")
    parser.add_argument(
        "--target-source",
        choices=("cache_delta", "demo_absolute"),
        default="cache_delta",
        help="For --action-source target: replay cached actions or demo absolute quaternion gripper poses.",
    )
    parser.add_argument("--execute-horizon", type=int, default=8)
    parser.add_argument(
        "--execute-mask-key",
        default="action_mask",
        help="Mask array in the action cache used to decide how many chunk steps to execute.",
    )
    parser.add_argument("--sample-steps", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arm-mode", choices=("ik", "planning"), default="ik")
    parser.add_argument("--arm-absolute-mode", action="store_true")
    parser.add_argument(
        "--continue-arm-on-success-task",
        action="append",
        default=["stack_wine"],
        help=(
            "Tasks whose planning action should continue to the target pose even if "
            "RLBench reports success before the gripper command. Defaults to stack_wine."
        ),
    )
    parser.add_argument("--gripper-exec-open-threshold", type=float, default=0.95)
    parser.add_argument(
        "--delta-execution-mode",
        choices=("relative", "absolute_from_obs"),
        default="relative",
        help="For delta7 actions, either use RLBench relative IK directly or compose delta with obs.gripper_pose and execute absolute IK.",
    )
    parser.add_argument("--collision-checking", action="store_true")
    parser.add_argument("--arm-max-velocity", type=float, default=1.0)
    parser.add_argument("--arm-max-acceleration", type=float, default=4.0)
    parser.add_argument("--max-translation", type=float, default=None)
    parser.add_argument("--max-rotation-deg", type=float, default=None)
    parser.add_argument("--continue-after-invalid", action="store_true")
    parser.add_argument("--verbose-errors", action="store_true")
    parser.add_argument("--obs-view", choices=sorted(VIEW_TO_ATTR), action="append", default=[])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument(
        "--record-video-headless",
        action="store_true",
        help="Keep CoppeliaSim headless while recording observation RGB frames.",
    )
    parser.add_argument("--record-view", choices=sorted(VIEW_TO_ATTR), action="append", default=["front"])
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--save-step-logs", action="store_true")
    parser.add_argument("--write-every", type=int, default=1)
    return parser
