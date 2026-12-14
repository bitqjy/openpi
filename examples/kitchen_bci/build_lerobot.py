"""Assemble the BCI kitchen staging directory into a LeRobot v2.1 dataset.

The staging directory is produced by the BCI repository
(``integration/kitchen/vla/openpi_export.py``): one directory per qualified
expert episode with H.264 videos for camera1/2/3, ``policy.npz`` (25 Hz measured
state, absolute action, ticks) and ``episode.json`` (case, seed, coarse
instruction and fine stage ranges). Videos are linked (or copied), never
re-encoded. Extra per-frame columns: ``fine_task_index``, ``frames_to_stage_end``
and ``task_type_index``; ``meta/kitchen_bci.json`` holds the episode table and the
per-episode sampling repeats.

Usage (OpenPI environment):
    uv run examples/kitchen_bci/build_lerobot.py --staging <staging dir> --output <dataset dir>
"""

import dataclasses
import hashlib
import json
import math
import multiprocessing
import os
import pathlib
import shutil

import numpy as np
import tyro

FPS = 25
CHUNK = 1000
CAMERAS = ("camera1", "camera2", "camera3")
JOINTS = [f"{side}_q{i}" for side in ("left", "right") for i in range(1, 8)]
STATE_NAMES = JOINTS[:7] + ["left_gripper_width_m"] + JOINTS[7:] + ["right_gripper_width_m"]
ACTION_NAMES = JOINTS[:7] + ["left_gripper_opening_ratio"] + JOINTS[7:] + ["right_gripper_opening_ratio"]
SCALARS = (
    "timestamp",
    "frame_index",
    "episode_index",
    "index",
    "task_index",
    "seq_coarse_task_index",
    "fine_task_index",
    "frames_to_stage_end",
    "atomic_task_index",
    "frames_to_atomic_end",
    "rem_subgoal_task_index",
    "rem_atomic_task_index",
    "task_type_index",
)


def features() -> dict:
    video = {"video.height": 224, "video.width": 224, "video.codec": "h264", "video.pix_fmt": "yuv420p",
             "video.is_depth_map": False, "video.fps": FPS, "video.channels": 3, "has_audio": False}
    result = {
        f"observation.images.{c}": {"dtype": "video", "shape": [224, 224, 3],
                                    "names": ["height", "width", "channels"], "info": dict(video)}
        for c in CAMERAS
    }
    result["observation.state"] = {"dtype": "float32", "shape": [16], "names": STATE_NAMES}
    result["action"] = {"dtype": "float32", "shape": [16], "names": ACTION_NAMES}
    result["timestamp"] = {"dtype": "float32", "shape": [1], "names": None}
    for name in SCALARS[1:]:
        result[name] = {"dtype": "int64", "shape": [1], "names": None}
    return result


def sha256(path: pathlib.Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stats(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values.reshape(len(values), -1)
    return {"min": values.min(0).tolist(), "max": values.max(0).tolist(), "mean": values.mean(0).tolist(),
            "std": values.std(0).tolist(), "count": [len(values)]}


def _tile_segments(
    segments: list[dict], count: int, task_ids: dict[str, int], index: int, label: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inst = np.empty(count, np.int64)
    rem = np.empty(count, np.int64)
    to_end = np.empty(count, np.int64)
    cursor = 0
    for segment in segments:
        if segment["start"] != cursor or segment["end"] <= segment["start"]:
            raise ValueError(f"episode {index}: {label} segments do not tile the episode")
        frames = np.arange(segment["start"], segment["end"])
        inst[frames] = task_ids[segment["instruction"]]
        rem[frames] = task_ids[segment.get("remaining_instruction", segment["instruction"])]
        to_end[frames] = segment["end"] - frames
        cursor = segment["end"]
    if cursor != count:
        raise ValueError(f"episode {index}: {label} segments do not cover the episode")
    return inst, rem, to_end


def _register_task(
    task_ids: dict[str, int], task_variants: dict[str, list[str]], text: str, variants: list[str] | tuple[str, ...] = ()
) -> int:
    tid = task_ids.setdefault(text, len(task_ids))
    bucket = task_variants.setdefault(str(tid), [text])
    for variant in variants:
        if variant and variant not in bucket:
            bucket.append(variant)
    return tid


def write_episode(job) -> dict:
    """Write one episode's parquet and videos; returns its episodes/stats rows."""
    import datasets
    from lerobot.common.datasets.utils import get_hf_features_from_features

    item, staging_dir, output, offset, task_ids, type_id, verify = job
    staging_dir, output = pathlib.Path(staging_dir), pathlib.Path(output)
    index = item["episode_index"]
    chunk = index // CHUNK
    with np.load(staging_dir / "policy.npz", allow_pickle=False) as arrays:
        state, action = arrays["state"].astype(np.float32), arrays["action"].astype(np.float32)
    count = item["frames"]
    if state.shape != (count, 16) or action.shape != (count, 16):
        raise ValueError(f"episode {index}: policy arrays do not match {count} frames")
    if verify and sha256(staging_dir / "policy.npz") != item["policy_data"]["sha256"]:
        raise ValueError(f"episode {index}: policy.npz hash mismatch")
    coarse = task_ids[item["coarse_instruction"]]
    seq_coarse = task_ids[item.get("sequenced_coarse_instruction", item["coarse_instruction"])]
    fine, rem_subgoal, to_end = _tile_segments(item["segments"], count, task_ids, index, "fine")
    atomic_segs = item.get("atomic_segments", item["segments"])
    atomic, rem_atomic, to_atomic_end = _tile_segments(atomic_segs, count, task_ids, index, "atomic")
    frame = np.arange(count, dtype=np.int64)
    columns = {
        "observation.state": state,
        "action": action,
        "timestamp": (frame / FPS).astype(np.float32),
        "frame_index": frame,
        "episode_index": np.full(count, index, np.int64),
        "index": offset + frame,
        "task_index": np.full(count, coarse, np.int64),
        "seq_coarse_task_index": np.full(count, seq_coarse, np.int64),
        "fine_task_index": fine,
        "frames_to_stage_end": to_end,
        "atomic_task_index": atomic,
        "frames_to_atomic_end": to_atomic_end,
        "rem_subgoal_task_index": rem_subgoal,
        "rem_atomic_task_index": rem_atomic,
        "task_type_index": np.full(count, type_id, np.int64),
    }
    parquet = output / f"data/chunk-{chunk:03d}/episode_{index:06d}.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    # LeRobot keeps shapes as tuples in memory (load_info converts the JSON lists).
    hf_features = get_hf_features_from_features(
        {k: {**v, "shape": tuple(v["shape"])} for k, v in features().items() if v["dtype"] != "video"}
    )
    datasets.Dataset.from_dict({k: list(v) for k, v in columns.items()}, features=hf_features).to_parquet(parquet)
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        source = staging_dir / item["videos"][key]["file"]
        if verify and sha256(source) != item["videos"][key]["sha256"]:
            raise ValueError(f"episode {index}: {source.name} hash mismatch")
        target = output / f"videos/chunk-{chunk:03d}/{key}/episode_{index:06d}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
    episode_stats = {k: stats(v) for k, v in columns.items()}
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        episode_stats[key] = item["image_stats"][key]
    tasks = [
        item["coarse_instruction"],
        item.get("sequenced_coarse_instruction", item["coarse_instruction"]),
        *(s["instruction"] for s in item["segments"]),
        *(s["instruction"] for s in item.get("atomic_segments", ())),
    ]
    return {
        "episode": {"episode_index": index, "tasks": list(dict.fromkeys(tasks)), "length": count},
        "stats": {"episode_index": index, "stats": episode_stats},
    }


def sampling_repeats(items: list[dict], rule: str) -> tuple[list[int], dict]:
    """Integer per-episode repeats. 'sqrt': each task type's sampled frames ∝ sqrt(its frames)."""
    frames = {}
    for item in items:
        frames[item["task_type"]] = frames.get(item["task_type"], 0) + item["frames"]
    if rule == "none":
        per_type = {t: 1 for t in frames}
    elif rule == "sqrt":
        largest = max(frames.values())
        per_type = {t: max(1, round(math.sqrt(largest / f))) for t, f in frames.items()}
    else:
        raise ValueError(f"unknown repeat rule {rule}")
    sampled = {t: frames[t] * per_type[t] for t in frames}
    total = sum(sampled.values())
    summary = {t: {"frames": frames[t], "repeat": per_type[t], "share": round(sampled[t] / total, 4)} for t in frames}
    return [per_type[item["task_type"]] for item in items], summary


@dataclasses.dataclass
class Args:
    staging: pathlib.Path
    output: pathlib.Path
    repeat_rule: str = "sqrt"
    workers: int = 32
    verify_hashes: bool = True
    robot_type: str = "fr3_umi_bimanual_kitchen_sim"


def main(args: Args) -> None:
    staging, output = args.staging.resolve(), args.output.resolve()
    summary = json.loads((staging / "staging.json").read_text())
    if not summary.get("complete"):
        raise ValueError("Staging is incomplete; finish or resume the BCI export first")
    if output.exists():
        raise FileExistsError(f"{output} exists; use a new dataset directory")
    directories = sorted(p for p in staging.iterdir() if p.is_dir() and not p.name.endswith(".partial"))
    items = [json.loads((d / "episode.json").read_text()) for d in directories]
    if [i["episode_index"] for i in items] != list(range(len(items))) or len(items) != summary["episodes"]:
        raise ValueError("Staging episodes are not a complete 0..N-1 range")
    task_ids: dict[str, int] = {}
    task_variants: dict[str, list[str]] = {}
    for item in items:
        coarse_text = item["coarse_instruction"]
        seq_coarse_text = item.get("sequenced_coarse_instruction", coarse_text)
        coarse_vars = list(item.get("coarse_instruction_variants", ()))
        _register_task(task_ids, task_variants, coarse_text, coarse_vars)
        _register_task(task_ids, task_variants, seq_coarse_text, [*coarse_vars, coarse_text])
        for seg_list in (item["segments"], item.get("atomic_segments", item["segments"])):
            for seg in seg_list:
                _register_task(task_ids, task_variants, seg["instruction"], seg.get("instruction_variants", ()))
                rem_text = seg.get("remaining_instruction", seg["instruction"])
                _register_task(task_ids, task_variants, rem_text, seg.get("remaining_instruction_variants", ()))
    task_types = list(dict.fromkeys(item["task_type"] for item in items))
    offsets = np.concatenate([[0], np.cumsum([item["frames"] for item in items])[:-1]]).astype(int)
    output.mkdir(parents=True)
    jobs = [(item, str(d), str(output), int(o), task_ids, task_types.index(item["task_type"]), args.verify_hashes)
            for item, d, o in zip(items, directories, offsets, strict=True)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = []
        for n, row in enumerate(pool.imap(write_episode, jobs, chunksize=4), 1):
            rows.append(row)
            if n % 250 == 0 or n == len(jobs):
                print(json.dumps({"written": n, "total": len(jobs)}), flush=True)
    meta = output / "meta"
    meta.mkdir()
    total_frames = int(sum(item["frames"] for item in items))
    info = {
        "codebase_version": "v2.1", "robot_type": args.robot_type, "total_episodes": len(items),
        "total_frames": total_frames, "total_tasks": len(task_ids), "total_videos": len(items) * len(CAMERAS),
        "total_chunks": (len(items) - 1) // CHUNK + 1, "chunks_size": CHUNK, "fps": FPS,
        "splits": {"train": f"0:{len(items)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features(),
    }
    (meta / "info.json").write_text(json.dumps(info, indent=4) + "\n")
    (meta / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in task_ids.items())
    )
    (meta / "episodes.jsonl").write_text("".join(json.dumps(r["episode"]) + "\n" for r in rows))
    (meta / "episodes_stats.jsonl").write_text("".join(json.dumps(r["stats"]) + "\n" for r in rows))
    repeats, shares = sampling_repeats(items, args.repeat_rule)
    fine_tasks = sorted({s["instruction"] for i in items for s in i["segments"]})
    atomic_tasks = sorted({s["instruction"] for i in items for s in i.get("atomic_segments", i["segments"])})
    seq_coarse_tasks = sorted({i.get("sequenced_coarse_instruction", i["coarse_instruction"]) for i in items})
    extra = {
        "schema": "kitchen_bci_lerobot_v2", "staging": str(staging), "staging_plan": json.loads(
            (staging / "plan.json").read_text()),
        "task_types": task_types,
        "coarse_tasks": sorted({i["coarse_instruction"] for i in items}),
        "sequenced_coarse_tasks": seq_coarse_tasks,
        "fine_tasks": fine_tasks,
        "atomic_tasks": atomic_tasks,
        "task_variants": task_variants,
        "repeat_rule": args.repeat_rule, "task_type_sampling": shares,
        "episode_repeats": repeats,
        "episodes": [{k: item[k] for k in ("episode_index", "frames", "task_type", "seed", "source_sha256",
                                           "source_group", "postprocessing_status")}
                     | {"case_id": item["case"]["case_id"]} for item in items],
    }
    (meta / "kitchen_bci.json").write_text(json.dumps(extra, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"episodes": len(items), "frames": total_frames, "tasks": len(task_ids),
                      "task_type_sampling": shares}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(tyro.cli(Args))
