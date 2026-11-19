from vision_module.tracking import CentroidTracker, FaceBox


def test_nearby_face_keeps_track_id() -> None:
    tracker = CentroidTracker(max_distance=0.3)
    first = tracker.update([FaceBox(0.1, 0.1, 0.3, 0.4)])
    second = tracker.update([FaceBox(0.12, 0.1, 0.32, 0.4)])

    assert first == ["FACE_000"]
    assert second == first


def test_two_faces_get_different_track_ids() -> None:
    tracker = CentroidTracker()
    tracks = tracker.update(
        [
            FaceBox(0.05, 0.1, 0.3, 0.5),
            FaceBox(0.65, 0.1, 0.9, 0.5),
        ]
    )

    assert tracks == ["FACE_000", "FACE_001"]
