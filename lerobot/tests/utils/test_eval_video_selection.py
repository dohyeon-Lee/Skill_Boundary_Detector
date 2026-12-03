import json

from lerobot.utils.eval_video_selection import episode_index, retain_failure_first_videos


def test_late_failures_replace_early_successes_and_keep_metrics(tmp_path):
    successes = [True, True, True, True, True, False, False, False, True, True]
    original = successes.copy()
    for i in range(10):
        for folder in (tmp_path, tmp_path / "raw", tmp_path / "presentation"):
            folder.mkdir(exist_ok=True)
            (folder / f"eval_episode_{i}.mp4").write_bytes(b"clip")
        metadata = tmp_path / "episode_metadata"
        metadata.mkdir(exist_ok=True)
        (metadata / f"eval_episode_{i}.json").write_text(json.dumps(
            {"success": successes[i], "seed": 1000+i, "raw_video": {}, "annotated_video": {}}))
    assert retain_failure_first_videos(tmp_path, successes, 5) == {0, 1, 5, 6, 7}
    assert successes == original
    assert {episode_index(p) for p in tmp_path.glob("*.mp4")} == {0, 1, 5, 6, 7}
    assert len(list((tmp_path / "raw").glob("*.mp4"))) == 5
    assert len(list((tmp_path / "presentation").glob("*.mp4"))) == 5
    for i in range(10):
        record = json.loads((metadata / f"eval_episode_{i}.json").read_text())
        assert record["success"] == original[i] and record["seed"] == 1000+i
        if i not in {0, 1, 5, 6, 7}:
            assert record["raw_video"] is None and record["annotated_video"] is None


def test_more_failures_than_limit_and_missing_capture(tmp_path):
    for i in (0, 1, 2, 3, 4, 5, 6, 8):
        (tmp_path / f"eval_episode_{i}.mp4").write_bytes(b"clip")
    assert retain_failure_first_videos(tmp_path, [False]*10, 5) == {0, 1, 2, 3, 4}
    manifest = json.loads((tmp_path / "video_selection.json").read_text())
    assert manifest["selected_successes"] == [False]*5
    assert manifest["missing_capture_indices"] == [7, 9]
