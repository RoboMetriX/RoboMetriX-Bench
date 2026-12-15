"""Render all recorded control frames as one three-view episode video."""

from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import suppress
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


def render_episode_video(directory: Path, control_dt_s: float) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("agent trajectory video requires ffmpeg on PATH")
    width, height = 1280, 720
    output = directory / "video.mp4"
    temporary = directory / "video.part.mp4"
    font = ImageFont.load_default(size=20)
    count = 0
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(1.0 / control_dt_s), "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
    ]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with (directory / "events.jsonl").open("rb") as stream:
                    for line in stream:
                        if not line.endswith(b"\n"):
                            break
                        event = json.loads(line)
                        if event["kind"] not in ("observation", "step"):
                            continue
                        canvas = Image.new("RGB", (width, height), "#101718")
                        draw = ImageDraw.Draw(canvas)
                        step = event["control_step"]
                        draw.text(
                            (22, 12),
                            f"RoboMetricX  |  {directory.name}  |  STEP {step}  |  {step * control_dt_s:.2f}s",
                            font=font, fill="#edf3ef",
                        )
                        images = list(event["images"].items())
                        for index, (name, relative) in enumerate(images):
                            if index == 0:
                                x, y, cell_width, cell_height = 0, 48, 854, 672
                            else:
                                cell_height = 672 // (len(images) - 1)
                                x, y, cell_width = 854, 48 + (index - 1) * cell_height, 426
                            draw.text((x + 12, y + 8), name, font=font, fill="#c6ec83")
                            with Image.open(directory / relative) as image:
                                fitted = ImageOps.contain(image, (cell_width, cell_height - 36))
                                canvas.paste(
                                    fitted,
                                    (x + (cell_width - fitted.width) // 2,
                                     y + 36 + (cell_height - 36 - fitted.height) // 2),
                                )
                        encoder.stdin.write(canvas.tobytes())
                        count += 1
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError(f"ffmpeg failed while writing {output}")
            except BaseException:
                encoder.kill()
                with suppress(BrokenPipeError):
                    encoder.stdin.close()
                raise
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": output.name, "frames": count, "duration_s": count * control_dt_s}
