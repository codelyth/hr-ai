from vision_module.motion import FaceMotionMetrics
from vision_module.spotting import AdaptiveMotionSpotter


def _metrics(value: float) -> FaceMotionMetrics:
    return FaceMotionMetrics(
        elapsed_ms=40,
        global_shift=0.0,
        mean_residual_motion=value / 2.0,
        p95_residual_motion=value,
        mean_optical_strain=0.0,
        upper_face_motion=value,
        lower_face_motion=value,
    )


def test_spotter_emits_micro_candidate_after_spike() -> None:
    spotter = AdaptiveMotionSpotter(
        min_history_samples=5,
        minimum_delta=0.001,
        end_frames=2,
    )
    track_id = "FACE_000"
    timestamp = 0
    for _ in range(6):
        spotter.update(track_id, timestamp, _metrics(0.0001))
        timestamp += 40

    started = spotter.update(track_id, timestamp, _metrics(0.01))
    assert started.active is True

    timestamp += 40
    spotter.update(track_id, timestamp, _metrics(0.0001))
    timestamp += 40
    finished = spotter.update(track_id, timestamp, _metrics(0.0001))

    assert finished.active is False
    assert finished.completed_event is not None
    assert finished.completed_event.event_kind == "micro_candidate"
    assert finished.completed_event.apex_ms == 240
