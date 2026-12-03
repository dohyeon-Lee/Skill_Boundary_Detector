"""Keep a bounded, failure-first subset of an evaluation's episode videos."""
import json
import re
import shutil
from pathlib import Path


def episode_index(path):
    match = re.fullmatch(r"eval_episode_(\d+)\.mp4", Path(path).name)
    return int(match[1]) if match else None


def retain_failure_first_videos(videos_dir, successes, limit):
    """Select existing clips without modifying any rollout outcomes or seeds.

    Selection is deterministic: failures first, then successes, in episode order.
    A task temporarily captures every rollout so later failures can be selected.
    """
    videos_dir = Path(videos_dir)
    successes = [bool(value) for value in successes]
    if limit < 0:
        raise ValueError("Video retention limit must be nonnegative")
    available = [i for i in range(len(successes))
                 if (videos_dir / f"eval_episode_{i}.mp4").is_file()]
    selected = sorted(sorted(available, key=lambda i: (successes[i], i))[:limit])
    keep = set(selected)
    for i in available:
        if i in keep:
            continue
        name = f"eval_episode_{i}"
        for sub in (Path(), Path("raw"), Path("presentation")):
            (videos_dir / sub / (name + ".mp4")).unlink(missing_ok=True)
        skill_dir = videos_dir / "skill_videos" / name
        if skill_dir.is_dir():
            shutil.rmtree(skill_dir)
    for i in range(len(successes)):
        metadata = videos_dir / "episode_metadata" / f"eval_episode_{i}.json"
        if not metadata.is_file():
            continue
        record = json.loads(metadata.read_text())
        if i not in keep:
            record["raw_video"] = None
            record["annotated_video"] = None
        record["video_selection"] = {"policy": "failure_first", "retained": i in keep}
        temporary = metadata.with_suffix(".selection.tmp")
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(metadata)
    manifest = {"policy": "failure_first", "limit": limit,
                "selected_episode_indices": selected,
                "selected_successes": [successes[i] for i in selected],
                "evaluated_episodes": len(successes),
                "missing_capture_indices": [i for i in range(len(successes)) if i not in available]}
    videos_dir.mkdir(parents=True, exist_ok=True)
    (videos_dir / "video_selection.json").write_text(json.dumps(manifest, indent=2))
    return keep
