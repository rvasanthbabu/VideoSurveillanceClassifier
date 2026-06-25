from video_surveillance_classifier.web import parse_float, parse_int, sanitize_filename


def test_sanitize_filename_removes_paths_and_unsafe_chars():
    assert sanitize_filename(r"C:\temp\camera clip (1).mp4") == "camera_clip_1.mp4"


def test_parse_numeric_helpers_apply_defaults_and_bounds():
    assert parse_float("", default=2.0, minimum=0.1) == 2.0
    assert parse_int("24", default=10, minimum=1, maximum=100) == 24
