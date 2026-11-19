from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2

from .kinematics import HandMotionTracker, associate_hand_to_pose, associate_pose_to_face
from .mediapipe_body import BodyDetectionResult, DetectedHand, DetectedPose, MediaPipeBodyDetector
from .mediapipe_face import DetectedFace, MediaPipeFaceDetector
from .motion import FaceMotionAnalyzer, FaceMotionMetrics
from .quality import analyze_frame_quality
from .spotting import AdaptiveMotionSpotter, SpottingUpdate
from .tracking import CentroidTracker

COLORS = [
    (57, 255, 20),
    (255, 160, 40),
    (255, 80, 210),
    (40, 220, 255),
]

POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23), (12, 24),
    (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _color_for_track(track_id: str) -> tuple[int, int, int]:
    return COLORS[sum(ord(character) for character in track_id) % len(COLORS)]


def _draw_face(
    frame,
    face: DetectedFace,
    track_id: str,
    role: str,
    fps: float,
    motion: FaceMotionMetrics | None,
    spotting: SpottingUpdate | None,
) -> None:
    height, width = frame.shape[:2]
    color = _color_for_track(track_id)
    x1 = int(face.box.x1 * width)
    y1 = int(face.box.y1 * height)
    x2 = int(face.box.x2 * width)
    y2 = int(face.box.y2 * height)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Drawing every second landmark keeps the live preview readable and fast.
    for x, y, _ in face.landmarks[::2]:
        px = min(width - 1, max(0, int(x * width)))
        py = min(height - 1, max(0, int(y * height)))
        cv2.circle(frame, (px, py), 1, color, -1, cv2.LINE_AA)

    cv2.putText(
        frame,
        f"{track_id} | {role}",
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )

    top_shapes = sorted(face.blendshapes.items(), key=lambda item: item[1], reverse=True)[:3]
    for index, (name, score) in enumerate(top_shapes):
        cv2.putText(
            frame,
            f"{name}: {score:.2f}",
            (x1, min(height - 10, y2 + 22 + index * 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    if motion is not None:
        cv2.putText(
            frame,
            (
                f"motion={motion.mean_residual_motion:.4f} "
                f"p95={motion.p95_residual_motion:.4f} "
                f"strain={motion.mean_optical_strain:.4f}"
            ),
            (x1, min(height - 10, y2 + 86)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    if spotting is not None:
        event_text = "ACTIVE" if spotting.active else "baseline"
        if spotting.completed_event is not None:
            event_text = (
                f"{spotting.completed_event.event_kind} "
                f"{spotting.completed_event.duration_ms}ms"
            )
        cv2.putText(
            frame,
            f"spot={spotting.normalized_score:.2f} {event_text}",
            (x1, min(height - 10, y2 + 106)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 80, 255) if spotting.active else color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        f"landmarks={len(face.landmarks)} fps={fps:.1f}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def _draw_pose(frame, pose: DetectedPose, color: tuple[int, int, int]) -> None:
    height, width = frame.shape[:2]
    points = [
        (int(x * width), int(y * height), visibility)
        for x, y, _z, visibility in pose.landmarks
    ]
    for start, end in POSE_CONNECTIONS:
        if start >= len(points) or end >= len(points):
            continue
        x1, y1, v1 = points[start]
        x2, y2, v2 = points[end]
        if min(v1, v2) >= 0.35:
            cv2.line(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    for x, y, visibility in points:
        if visibility >= 0.35:
            cv2.circle(frame, (x, y), 3, color, -1, cv2.LINE_AA)


def _draw_hand(
    frame,
    hand: DetectedHand,
    color: tuple[int, int, int],
    label: str,
    metrics_text: str,
) -> None:
    height, width = frame.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y, _z in hand.landmarks]
    for start, end in HAND_CONNECTIONS:
        if start < len(points) and end < len(points):
            cv2.line(frame, points[start], points[end], color, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)
    if points:
        x, y = points[0]
        cv2.putText(
            frame,
            f"{label} {metrics_text}",
            (x + 8, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

def run_camera_preview(
    *,
    model_path: str | Path,
    pose_model_path: str | Path,
    hand_model_path: str | Path,
    camera_index: int = 0,
    max_faces: int = 2,
) -> None:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Camera {camera_index} could not be opened")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    tracker = CentroidTracker()
    hand_motion = HandMotionTracker()
    face_motion = FaceMotionAnalyzer()
    motion_spotter = AdaptiveMotionSpotter()
    counters: dict[str, int] = defaultdict(int)
    started_at = perf_counter()
    previous_time = started_at
    fps = 0.0

    try:
        with (
            MediaPipeFaceDetector(model_path, max_faces=max_faces) as detector,
            MediaPipeBodyDetector(
                pose_model_path,
                hand_model_path,
                max_poses=max_faces,
                max_hands=max_faces * 2,
            ) as body_detector,
        ):
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera frame could not be read")

                now = perf_counter()
                timestamp_ms = max(0, round((now - started_at) * 1000.0))
                faces = detector.detect(frame, timestamp_ms)
                body: BodyDetectionResult = body_detector.detect(frame, timestamp_ms)
                track_ids = tracker.update([face.box for face in faces])
                quality = analyze_frame_quality(frame)

                delta = max(1e-6, now - previous_time)
                instant_fps = 1.0 / delta
                fps = instant_fps if fps == 0.0 else 0.9 * fps + 0.1 * instant_fps
                previous_time = now

                largest_index = None
                if faces:
                    largest_index = max(range(len(faces)), key=lambda index: faces[index].box.area)

                for index, (face, track_id) in enumerate(zip(faces, track_ids, strict=True)):
                    counters[track_id] += 1
                    role = "candidate" if index == largest_index else "interviewer"
                    motion_metrics = face_motion.update(track_id, frame, face, timestamp_ms)
                    spotting_update = (
                        motion_spotter.update(track_id, timestamp_ms, motion_metrics)
                        if motion_metrics is not None
                        else None
                    )
                    _draw_face(
                        frame,
                        face,
                        track_id,
                        role,
                        fps,
                        motion_metrics,
                        spotting_update,
                    )

                pose_face_mapping = associate_pose_to_face(body.poses, faces)
                hand_pose_mapping = associate_hand_to_pose(body.hands, body.poses)
                for pose_index, pose in enumerate(body.poses):
                    face_index = pose_face_mapping.get(pose_index)
                    color = (
                        _color_for_track(track_ids[face_index])
                        if face_index is not None and face_index < len(track_ids)
                        else (180, 180, 180)
                    )
                    _draw_pose(frame, pose, color)

                for hand_index, hand in enumerate(body.hands):
                    pose_assignment = hand_pose_mapping.get(hand_index)
                    pose_index = pose_assignment[0] if pose_assignment else None
                    face_index = pose_face_mapping.get(pose_index) if pose_index is not None else None
                    face = faces[face_index] if face_index is not None and face_index < len(faces) else None
                    track_id = (
                        track_ids[face_index]
                        if face_index is not None and face_index < len(track_ids)
                        else "UNASSIGNED"
                    )
                    metrics = hand_motion.update(
                        f"{track_id}:{hand.handedness}",
                        hand,
                        timestamp_ms,
                        face,
                    )
                    speed_text = (
                        "v=?" if metrics.wrist_speed_per_second is None
                        else f"v={metrics.wrist_speed_per_second:.2f}"
                    )
                    face_text = (
                        "dFace=?" if metrics.face_distance is None
                        else f"dFace={metrics.face_distance:.2f}"
                    )
                    color = _color_for_track(track_id)
                    _draw_hand(
                        frame,
                        hand,
                        color,
                        f"{track_id}:{hand.handedness}",
                        f"{speed_text} {face_text}",
                    )

                status_color = (30, 220, 30) if quality.valid else (30, 80, 255)
                quality_text = "quality=OK" if quality.valid else "quality=" + ",".join(quality.warnings)
                cv2.putText(
                    frame,
                    f"faces={len(faces)} poses={len(body.poses)} hands={len(body.hands)} {quality_text}",
                    (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "Q/ESC: close | This test detects face geometry, not identity",
                    (10, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow("Micro-Expression Vision | Face Test", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        capture.release()
        cv2.destroyAllWindows()
