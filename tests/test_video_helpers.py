from video_surveillance_classifier.video import _evenly_limit, _target_frame_indices


def test_evenly_limit_preserves_coverage():
    assert _evenly_limit(list(range(10)), 3) == [0, 4, 9]


def test_target_frame_indices_obeys_max_frames():
    indices = _target_frame_indices(frame_count=300, fps=30.0, seconds_per_frame=1.0, max_frames=4)

    assert indices == [0, 90, 180, 270]
