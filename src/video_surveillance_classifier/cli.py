from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from .openai_agent import ALLOWED_IMAGE_DETAILS, DEFAULT_IMAGE_DETAIL, DEFAULT_MODEL, VideoSafetyAgent
from .video import sample_video_frames, save_sampled_frames


def main(argv: Sequence[str] | None = None) -> int:
    _load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = run(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output_text, encoding="utf-8")
        print(f"Wrote report to {args.output}")
    else:
        print(output_text)

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-safety-agent",
        description="Analyze a video for offensive content and suspicious activity using OpenAI multimodal models.",
    )
    parser.add_argument("video", type=Path, help="Path to the input video file.")
    parser.add_argument("-o", "--output", type=Path, help="Write the JSON report to this file.")
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", DEFAULT_MODEL),
        help=f"OpenAI model to use. Defaults to OPENAI_MODEL or {DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--seconds-per-frame",
        type=float,
        default=float(os.getenv("FRAME_INTERVAL_SECONDS", "2.0")),
        help="Sampling interval in seconds before max-frame downsampling.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=int(os.getenv("MAX_FRAMES", "24")),
        help="Maximum number of frames sent to OpenAI.",
    )
    parser.add_argument(
        "--image-detail",
        choices=ALLOWED_IMAGE_DETAILS,
        default=os.getenv("IMAGE_DETAIL", DEFAULT_IMAGE_DETAIL),
        help="OpenAI image detail level.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for sampled frames, 1-100.")
    parser.add_argument("--max-width", type=int, default=960, help="Resize frames wider than this many pixels.")
    parser.add_argument("--context", default="", help="Optional camera/site context to improve interpretation.")
    parser.add_argument("--save-frames", type=Path, help="Optional directory for sampled JPEG frames.")
    parser.add_argument("--dry-run", action="store_true", help="Sample video and write metadata without calling OpenAI.")
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    sample = sample_video_frames(
        args.video,
        seconds_per_frame=args.seconds_per_frame,
        max_frames=args.max_frames,
        jpeg_quality=args.jpeg_quality,
        max_width=args.max_width,
    )

    saved_frames: list[str] = []
    if args.save_frames:
        saved_frames = [str(path) for path in save_sampled_frames(sample, args.save_frames)]

    if args.dry_run:
        analysis: dict[str, object] = {
            "dry_run": True,
            "message": "Video was sampled successfully. No OpenAI request was made.",
        }
        model: str | None = None
    else:
        agent = VideoSafetyAgent(model=args.model, image_detail=args.image_detail)
        analysis = agent.analyze(sample, context=args.context)
        model = args.model

    return {
        "source_video": str(sample.video_path),
        "model": model,
        "sample": sample.metadata(),
        "saved_frames": saved_frames,
        "analysis": analysis,
    }


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
