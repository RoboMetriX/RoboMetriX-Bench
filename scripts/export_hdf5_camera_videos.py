"""Export individual RGB-D cameras or a synchronized three-camera episode video."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import cv2
import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Input HDF5 recording")
    parser.add_argument("--demo", default="demo_0", help="Episode group name")
    parser.add_argument(
        "--camera",
        choices=("left_robot", "right_robot", "overhead", "all"),
        default="right_robot",
        help="Select one RGB-D camera, or 'all' for a three-camera RGB overview.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory (default: <recording_stem>_videos)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        help="Output frame rate (default: derive from recording metadata)",
    )
    parser.add_argument("--depth-min-m", type=float)
    parser.add_argument("--depth-max-m", type=float)
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC for individual-camera exports (default: mp4v); 'all' uses H.264.",
    )
    args = parser.parse_args()

    if args.fps is not None and args.fps <= 0.0:
        parser.error("--fps must be positive")
    if args.depth_min_m is not None and args.depth_min_m < 0.0:
        parser.error("--depth-min-m must be non-negative")
    if args.depth_max_m is not None and args.depth_max_m <= 0.0:
        parser.error("--depth-max-m must be positive")
    if (
        args.depth_min_m is not None
        and args.depth_max_m is not None
        and args.depth_min_m >= args.depth_max_m
    ):
        parser.error("--depth-min-m must be smaller than --depth-max-m")
    if len(args.codec) != 4:
        parser.error("--codec must contain exactly four characters")
    return args


def _recording_fps(data_group: h5py.Group) -> float:
    raw_env_args = data_group.attrs.get("env_args")
    if isinstance(raw_env_args, bytes):
        raw_env_args = raw_env_args.decode("utf-8")
    if isinstance(raw_env_args, str):
        try:
            sim_args = json.loads(raw_env_args).get("sim_args", {})
            dt = float(sim_args["dt"])
            decimation = int(sim_args["decimation"])
            if dt > 0.0 and decimation > 0:
                return 1.0 / (dt * decimation)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return 30.0


def _sample_depth_values(depth_frames: h5py.Dataset) -> np.ndarray:
    samples: list[np.ndarray] = []
    for start in range(0, depth_frames.shape[0], 32):
        chunk = np.asarray(depth_frames[start : start + 32]).reshape(-1)
        valid = chunk[np.isfinite(chunk) & (chunk > 0.0)]
        if valid.size:
            stride = max(1, valid.size // 100_000)
            samples.append(valid[::stride])
    if not samples:
        raise ValueError("the depth dataset contains no positive finite values")
    return np.concatenate(samples)


def _depth_range(
    depth_frames: h5py.Dataset,
    minimum_m: float | None,
    maximum_m: float | None,
) -> tuple[float, float]:
    samples = _sample_depth_values(depth_frames)
    detected_min, detected_max = np.percentile(samples, (1.0, 99.0))
    minimum = float(detected_min) if minimum_m is None else minimum_m
    maximum = float(detected_max) if maximum_m is None else maximum_m
    if minimum >= maximum:
        raise ValueError(
            f"invalid depth visualization range: {minimum:g} m to {maximum:g} m"
        )
    return minimum, maximum


def _video_writer(
    path: Path,
    *,
    codec: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*codec),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"could not open video writer for {path}")
    return writer


def _episode_result(recording_path: Path, demo: str) -> dict:
    segments_path = recording_path.with_suffix(".segments.jsonl")
    if not segments_path.is_file():
        return {}
    with segments_path.open(encoding="utf-8") as events:
        for line in events:
            event = json.loads(line)
            if event.get("event") == "EPISODE" and f"demo_{event['episode_id']}" == demo:
                return event
    return {}


def _overview_video(
    episode: h5py.Group, *, recording_path: Path, output_path: Path, fps: float,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("three-camera export requires ffmpeg on PATH")
    cameras = (
        ("overhead_camera_rgb", "External overview"),
        ("left_robot_camera_rgb", "Left wrist camera"),
        ("right_robot_camera_rgb", "Right wrist camera"),
    )
    observations = episode["obs"]
    frames = [observations[key] for key, _ in cameras]
    shape = frames[0].shape
    if len(shape) != 4 or shape[-1] != 3 or shape[0] == 0:
        raise ValueError(f"expected nonempty RGB frames, got {shape}")
    for dataset in frames:
        if dataset.shape != shape or dataset.dtype != np.uint8:
            raise ValueError(f"camera frames must have matching uint8 RGB shapes: {dataset.name}")
    frame_count, height, width, _ = shape
    semantics = episode["semantic"] if "semantic" in episode else {}
    for field in semantics.values():
        if len(field) != frame_count:
            raise ValueError(f"semantic frames do not match cameras: {field.name}")
    demo = episode.name.rsplit("/", 1)[-1]
    result = _episode_result(recording_path, demo)
    scale = width / 640
    caption_height = round(32 * scale)
    header_height = round(56 * scale)
    cell_height = height + caption_height
    output_width = 2 * width
    output_height = header_height + 2 * cell_height
    output_height += output_height % 2
    row_height = max(1, round(30 * scale))

    def draw(frame: np.ndarray, value: str, x: int, y: int, *, heading: bool = False) -> None:
        cv2.putText(
            frame, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
            (0.72 if heading else 0.58) * scale,
            (235, 239, 244), max(1, round(scale)), cv2.LINE_AA,
        )

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{output_width}x{output_height}",
        "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output_path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for index in range(frame_count):
                frame = np.full((output_height, output_width, 3), (19, 24, 32), dtype=np.uint8)
                draw(frame, f"Episode | {demo}", round(16 * scale), round(34 * scale), heading=True)
                for camera_index, (dataset, (_, title)) in enumerate(zip(frames, cameras, strict=True)):
                    x = (camera_index % 2) * width
                    y = header_height + (camera_index // 2) * cell_height
                    draw(frame, title, x + round(16 * scale), y + round(23 * scale))
                    frame[y + caption_height:y + cell_height, x:x + width] = dataset[index]
                panel_x = width + round(20 * scale)
                panel_y = header_height + cell_height + row_height
                lines = [
                    f"Time: {index / fps:.2f} / {frame_count / fps:.2f} s",
                    f"Frame: {index + 1} / {frame_count} | {fps:g} FPS",
                ]
                for key in ("skill", "command_label", "subgoal"):
                    if key in semantics:
                        value = bytes(semantics[key][index]).split(b"\0", 1)[0].decode("utf-8")
                        if value:
                            title = "Action" if key == "command_label" else key.title()
                            lines.append(f"{title}: {value.replace('_', ' ')}")
                if "seed" in episode.attrs:
                    lines.append(f"Seed: {episode.attrs['seed']}")
                if "success" in episode.attrs:
                    outcome = "SUCCESS" if episode.attrs["success"] else "UNSUCCESSFUL"
                    lines.extend(("", f"Recorded result: {outcome}"))
                lines.extend(
                    f"{key}: {value:.6g}" if isinstance(value, (int, float)) else f"{key}: {value}"
                    for key, value in result.get("metrics", {}).items()
                )
                for line in lines:
                    for wrapped in textwrap.wrap(line, width=47) or [""]:
                        if panel_y < output_height - round(10 * scale):
                            draw(frame, wrapped, panel_x, panel_y)
                            panel_y += row_height
                encoder.stdin.write(frame.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed while exporting {output_path}")
    print(f"exported {frame_count} synchronized frames at {fps:g} FPS\nRGB: {output_path}")


def main() -> None:
    args = parse_args()
    recording_path = args.recording.expanduser().resolve()
    if not recording_path.is_file():
        raise FileNotFoundError(f"recording does not exist: {recording_path}")

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else recording_path.parent / f"{recording_path.stem}_videos"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb_path = output_dir / f"{args.demo}_{args.camera}_rgb.mp4"
    depth_path = output_dir / f"{args.demo}_{args.camera}_depth.mp4"

    with h5py.File(recording_path, "r") as recording:
        episode_path = f"data/{args.demo}"
        if episode_path not in recording:
            available = ", ".join(recording.get("data", {}).keys()) or "none"
            raise KeyError(
                f"episode {args.demo!r} not found; available episodes: {available}"
            )
        observations = recording[episode_path].get("obs")
        if observations is None:
            raise KeyError(f"{episode_path} contains no observation data")

        if args.camera == "all":
            _overview_video(
                recording[episode_path], recording_path=recording_path,
                output_path=output_dir / f"{args.demo}_all_rgb.mp4",
                fps=args.fps or _recording_fps(recording["data"]),
            )
            return

        rgb_key = f"{args.camera}_camera_rgb"
        depth_key = f"{args.camera}_camera_depth"
        if rgb_key not in observations or depth_key not in observations:
            raise KeyError(
                f"{episode_path}/obs does not contain {rgb_key!r} and {depth_key!r}"
            )
        rgb_frames = observations[rgb_key]
        depth_frames = observations[depth_key]
        if rgb_frames.ndim != 4 or rgb_frames.shape[-1] != 3:
            raise ValueError(f"unexpected RGB shape: {rgb_frames.shape}")
        if depth_frames.ndim not in (3, 4) or (
            depth_frames.ndim == 4 and depth_frames.shape[-1] != 1
        ):
            raise ValueError(f"unexpected depth shape: {depth_frames.shape}")
        if rgb_frames.shape[:3] != depth_frames.shape[:3]:
            raise ValueError(
                "RGB and depth frame counts or resolutions do not match: "
                f"{rgb_frames.shape} versus {depth_frames.shape}"
            )

        frame_count, height, width = rgb_frames.shape[:3]
        fps = args.fps or _recording_fps(recording["data"])
        depth_min_m, depth_max_m = _depth_range(
            depth_frames,
            args.depth_min_m,
            args.depth_max_m,
        )
        rgb_writer = _video_writer(
            rgb_path,
            codec=args.codec,
            fps=fps,
            width=width,
            height=height,
        )
        depth_writer = _video_writer(
            depth_path,
            codec=args.codec,
            fps=fps,
            width=width,
            height=height,
        )
        try:
            for index in range(frame_count):
                rgb = np.asarray(rgb_frames[index])
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                rgb_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

                depth = np.asarray(depth_frames[index])
                if depth.ndim == 3:
                    depth = depth[..., 0]
                valid = np.isfinite(depth) & (depth > 0.0)
                depth_for_vis = np.where(valid, depth, depth_max_m)
                normalized = np.clip(
                    (depth_for_vis - depth_min_m)
                    / (depth_max_m - depth_min_m),
                    0.0,
                    1.0,
                )
                depth_u8 = np.round((1.0 - normalized) * 255.0).astype(
                    np.uint8
                )
                depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
                depth_color[~valid] = 0
                depth_writer.write(depth_color)
        finally:
            rgb_writer.release()
            depth_writer.release()

    print(
        f"exported {frame_count} frames at {fps:g} FPS\n"
        f"RGB: {rgb_path}\n"
        f"Depth: {depth_path}\n"
        f"Depth visualization range: {depth_min_m:g} m to {depth_max_m:g} m"
    )


if __name__ == "__main__":
    main()
