from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SampledFrame:
    frame_number: int
    timestamp_sec: float
    image_b64: str
    width: int
    height: int

    def metadata(self) -> dict[str, int | float]:
        return {
            "frame_number": self.frame_number,
            "timestamp_sec": round(self.timestamp_sec, 3),
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class VideoSample:
    video_path: Path
    duration_sec: float
    fps: float
    frame_count: int
    frames: list[SampledFrame]

    def metadata(self) -> dict[str, object]:
        return {
            "duration_sec": round(self.duration_sec, 3),
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "sampled_frame_count": len(self.frames),
            "frames": [frame.metadata() for frame in self.frames],
        }


def sample_video_frames(
    video_path: str | Path,
    *,
    seconds_per_frame: float = 2.0,
    max_frames: int = 24,
    jpeg_quality: int = 80,
    max_width: int = 960,
) -> VideoSample:
    """Sample a video into timestamped JPEG frames encoded as base64.

    Tries the cv2 (opencv-python) backend first; automatically falls back to
    the ffmpeg+Pillow backend when cv2 is not installed.
    """
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video file does not exist: {path}")
    if seconds_per_frame <= 0:
        raise ValueError("seconds_per_frame must be greater than 0")
    if max_frames <= 0:
        raise ValueError("max_frames must be greater than 0")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 1 and 100")
    if max_width <= 0:
        raise ValueError("max_width must be greater than 0")

    # ------------------------------------------------------------------
    # Backend 1: cv2 (opencv-python)
    # ------------------------------------------------------------------
    cv2 = _try_load_cv2()
    if cv2 is not None:
        return _sample_with_cv2(cv2, path, seconds_per_frame, max_frames, jpeg_quality, max_width)

    # ------------------------------------------------------------------
    # Backend 2: ffmpeg + Pillow
    # ------------------------------------------------------------------
    ffmpeg_exe, ffprobe_exe = _find_ffmpeg_executables()
    if ffmpeg_exe and ffprobe_exe:
        return _sample_with_ffmpeg(ffmpeg_exe, ffprobe_exe, path, seconds_per_frame, max_frames, jpeg_quality, max_width)

    raise RuntimeError(
        "No video backend is available. Install one of:\n"
        "  • opencv-python  →  pip install opencv-python\n"
        "  • ffmpeg         →  winget install Gyan.FFmpeg  "
        "(then restart your terminal / web server)"
    )


def save_sampled_frames(sample: VideoSample, output_dir: str | Path) -> list[Path]:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for sequence, frame in enumerate(sample.frames, start=1):
        image_bytes = base64.b64decode(frame.image_b64)
        file_path = output_path / f"frame_{sequence:03d}_{frame.timestamp_sec:.2f}s.jpg"
        file_path.write_bytes(image_bytes)
        saved_paths.append(file_path)

    return saved_paths


def _try_load_cv2():
    """Return the cv2 module if opencv-python is installed, else None."""
    try:
        import cv2
        return cv2
    except ImportError:
        return None


# Keep the old name as an alias so any external callers still work.
def _load_cv2():
    cv2 = _try_load_cv2()
    if cv2 is None:
        raise RuntimeError(
            "opencv-python is not installed. "
            "Run `pip install opencv-python` or install ffmpeg as a fallback."
        )
    return cv2


# ---------------------------------------------------------------------------
# cv2 backend helpers
# ---------------------------------------------------------------------------

def _sample_with_cv2(cv2, path: Path, seconds_per_frame: float, max_frames: int,
                     jpeg_quality: int, max_width: int) -> VideoSample:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video file: {path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = frame_count / fps if fps > 0 and frame_count > 0 else 0.0

        frames: list[SampledFrame] = []
        if fps > 0 and frame_count > 0:
            target_indices = _target_frame_indices(frame_count, fps, seconds_per_frame, max_frames)
            frames = [
                _read_frame_at(capture, cv2, index, fps, jpeg_quality, max_width)
                for index in target_indices
            ]
        else:
            frames = _read_sequential_frames(capture, cv2, max_frames, jpeg_quality, max_width)

        frames = [frame for frame in frames if frame is not None]
        if not frames:
            raise ValueError(f"No frames could be sampled from video: {path}")

        return VideoSample(
            video_path=path,
            duration_sec=duration_sec,
            fps=fps,
            frame_count=frame_count,
            frames=frames,
        )
    finally:
        capture.release()


def _target_frame_indices(
    frame_count: int,
    fps: float,
    seconds_per_frame: float,
    max_frames: int,
) -> list[int]:
    step = max(1, round(seconds_per_frame * fps))
    candidates = list(range(0, frame_count, step))
    if not candidates:
        candidates = [0]
    return _evenly_limit(candidates, max_frames)


def _evenly_limit(indices: list[int], max_count: int) -> list[int]:
    if len(indices) <= max_count:
        return indices
    if max_count == 1:
        return [indices[0]]

    last = len(indices) - 1
    positions = [round(i * last / (max_count - 1)) for i in range(max_count)]
    limited = [indices[position] for position in positions]
    return list(dict.fromkeys(limited))


def _read_frame_at(capture, cv2, frame_number: int, fps: float, jpeg_quality: int, max_width: int):
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = capture.read()
    if not success:
        return None
    timestamp = frame_number / fps if fps > 0 else 0.0
    return _encode_frame(cv2, frame, frame_number, timestamp, jpeg_quality, max_width)


def _read_sequential_frames(capture, cv2, max_frames: int, jpeg_quality: int, max_width: int) -> list[SampledFrame]:
    frames: list[SampledFrame] = []
    frame_number = 0

    while len(frames) < max_frames:
        success, frame = capture.read()
        if not success:
            break
        timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        frames.append(_encode_frame(cv2, frame, frame_number, timestamp_ms / 1000.0, jpeg_quality, max_width))
        frame_number += 1

    return frames


def _encode_frame(cv2, frame, frame_number: int, timestamp_sec: float, jpeg_quality: int, max_width: int) -> SampledFrame:
    resized = _resize_frame(cv2, frame, max_width)
    height, width = resized.shape[:2]
    success, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not success:
        raise ValueError(f"Could not encode frame {frame_number} as JPEG")
    image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return SampledFrame(
        frame_number=frame_number,
        timestamp_sec=timestamp_sec,
        image_b64=image_b64,
        width=width,
        height=height,
    )


def _resize_frame(cv2, frame, max_width: int):
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / width
    new_size = (max_width, max(1, round(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# ffmpeg + Pillow backend
# ---------------------------------------------------------------------------

def _find_ffmpeg_executables() -> tuple[str | None, str | None]:
    """Return (ffmpeg_exe, ffprobe_exe) paths, searching PATH then WinGet."""
    ffmpeg = shutil.which("ffmpeg") or os.environ.get("FFMPEG_EXE")
    ffprobe = shutil.which("ffprobe") or os.environ.get("FFPROBE_EXE")

    if ffmpeg and ffprobe:
        return ffmpeg, ffprobe

    # Scan WinGet packages directory (Windows)
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        for gyan_dir in winget_packages.glob("Gyan.FFmpeg_*"):
            for ff in gyan_dir.rglob("ffmpeg.exe"):
                ffmpeg = ffmpeg or str(ff)
            for fp in gyan_dir.rglob("ffprobe.exe"):
                ffprobe = ffprobe or str(fp)
            if ffmpeg and ffprobe:
                break

    return ffmpeg, ffprobe


def _ffprobe_video_info(ffprobe_exe: str, video_path: Path) -> tuple[float, float, int]:
    """Return (fps, duration_sec, frame_count) via ffprobe JSON output."""
    result = subprocess.run(
        [
            ffprobe_exe, "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-show_format",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    data: dict = json.loads(result.stdout or "{}")

    video_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
        {},
    )

    # FPS is stored as a fraction string e.g. "30000/1001"
    fps_str = video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "0/1"
    try:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0

    duration = float((data.get("format") or {}).get("duration") or 0)
    nb_frames = int(video_stream.get("nb_frames") or 0)
    if nb_frames == 0 and fps > 0 and duration > 0:
        nb_frames = round(duration * fps)

    return fps, duration, nb_frames


def _sample_with_ffmpeg(
    ffmpeg_exe: str,
    ffprobe_exe: str,
    path: Path,
    seconds_per_frame: float,
    max_frames: int,
    jpeg_quality: int,
    max_width: int,
) -> VideoSample:
    fps, duration_sec, frame_count = _ffprobe_video_info(ffprobe_exe, path)

    if fps > 0 and frame_count > 0:
        target_indices = _target_frame_indices(frame_count, fps, seconds_per_frame, max_frames)
        timestamps = [(idx, idx / fps) for idx in target_indices]
    elif duration_sec > 0:
        step = max(0.1, seconds_per_frame)
        ts_list: list[float] = []
        t = 0.0
        while t < duration_sec and len(ts_list) < max_frames * 4:
            ts_list.append(t)
            t += step
        ts_list = _evenly_limit(ts_list, max_frames)
        fallback_fps = fps or 25.0
        timestamps = [(round(t * fallback_fps), t) for t in ts_list]
    else:
        raise ValueError(f"Could not read video metadata from: {path}")

    frames: list[SampledFrame] = []
    for frame_number, timestamp_sec in timestamps:
        frame = _read_frame_ffmpeg(ffmpeg_exe, path, frame_number, timestamp_sec, jpeg_quality, max_width)
        if frame is not None:
            frames.append(frame)

    if not frames:
        raise ValueError(f"No frames could be sampled from video: {path}")

    return VideoSample(
        video_path=path,
        duration_sec=duration_sec,
        fps=fps,
        frame_count=frame_count,
        frames=frames,
    )


def _read_frame_ffmpeg(
    ffmpeg_exe: str,
    video_path: Path,
    frame_number: int,
    timestamp_sec: float,
    jpeg_quality: int,
    max_width: int,
) -> SampledFrame | None:
    """Extract one frame at *timestamp_sec* using ffmpeg, encode as JPEG via Pillow."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required for the ffmpeg backend. Run `pip install Pillow`."
        ) from exc

    # Use fast stream-copy seek (-ss before -i) for speed; acceptable for
    # surveillance footage where keyframe accuracy is sufficient.
    result = subprocess.run(
        [
            ffmpeg_exe,
            "-ss", f"{timestamp_sec:.3f}",
            "-i", str(video_path),
            "-vframes", "1",
            "-vf", f"scale='min({max_width},iw):-2'",
            "-q:v", "2",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )

    if not result.stdout:
        return None

    try:
        img = Image.open(io.BytesIO(result.stdout))
        img.load()
    except Exception:
        return None

    # Ensure the resize filter produced the correct width
    if img.width > max_width:
        new_height = max(1, round(img.height * max_width / img.width))
        img = img.resize((max_width, new_height), Image.LANCZOS)

    width, height = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    return SampledFrame(
        frame_number=frame_number,
        timestamp_sec=timestamp_sec,
        image_b64=image_b64,
        width=width,
        height=height,
    )


def frame_prompt_lines(frames: Iterable[SampledFrame]) -> str:
    return "\n".join(
        f"- Frame {index}: video frame {frame.frame_number}, timestamp {frame.timestamp_sec:.2f}s, "
        f"{frame.width}x{frame.height}px"
        for index, frame in enumerate(frames, start=1)
    )
