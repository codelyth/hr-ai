from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Iterable
from pathlib import Path

from .media import iter_camera_frames, iter_video_frames
from .pipeline import inspect_frames
from .schemas import FrameObservation, SourceMode


def _write_jsonl(observations: Iterable[FrameObservation], output: Path | None) -> int:
    handle = output.open("w", encoding="utf-8") if output else sys.stdout
    count = 0
    try:
        for observation in observations:
            handle.write(json.dumps(observation.model_dump(mode="json"), ensure_ascii=False) + "\n")
            count += 1
    finally:
        if output:
            handle.close()
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vision-module")
    subparsers = parser.add_subparsers(dest="command", required=True)

    video = subparsers.add_parser("inspect-video", help="Inspect video frames and quality")
    video.add_argument("--input", required=True, type=Path)
    video.add_argument("--output", type=Path)
    video.add_argument("--session-id")
    video.add_argument("--frame-stride", type=int, default=1)
    video.add_argument("--max-frames", type=int)

    camera = subparsers.add_parser("inspect-camera", help="Inspect live camera frames")
    camera.add_argument("--camera", type=int, default=0)
    camera.add_argument("--output", type=Path)
    camera.add_argument("--session-id")
    camera.add_argument("--max-frames", type=int, default=300)

    preview = subparsers.add_parser(
        "preview-camera", help="Show live MediaPipe face landmarks and blendshapes"
    )
    preview.add_argument("--camera", type=int, default=0)
    preview.add_argument(
        "--model",
        type=Path,
        default=Path("assets/face_landmarker.task"),
    )
    preview.add_argument(
        "--pose-model",
        type=Path,
        default=Path("assets/pose_landmarker_lite.task"),
    )
    preview.add_argument(
        "--hand-model",
        type=Path,
        default=Path("assets/hand_landmarker.task"),
    )
    preview.add_argument("--max-faces", type=int, default=2)
    return parser


def _limit(items: Iterable, maximum: int | None):
    for index, item in enumerate(items):
        if maximum is not None and index >= maximum:
            break
        yield item


def main() -> None:
    args = _parser().parse_args()

    if args.command == "preview-camera":
        from .preview import run_camera_preview

        run_camera_preview(
            model_path=args.model,
            pose_model_path=args.pose_model,
            hand_model_path=args.hand_model,
            camera_index=args.camera,
            max_faces=args.max_faces,
        )
        return

    session_id = args.session_id or f"VIS_{uuid.uuid4().hex[:12]}"

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.command == "inspect-video":
        frames = iter_video_frames(args.input, frame_stride=args.frame_stride)
        mode = SourceMode.VIDEO
    else:
        frames = iter_camera_frames(args.camera)
        mode = SourceMode.LIVE

    observations = inspect_frames(
        _limit(frames, args.max_frames),
        session_id=session_id,
        source_mode=mode,
    )
    count = _write_jsonl(observations, args.output)
    print(f"processed_frames={count}", file=sys.stderr)


if __name__ == "__main__":
    main()
