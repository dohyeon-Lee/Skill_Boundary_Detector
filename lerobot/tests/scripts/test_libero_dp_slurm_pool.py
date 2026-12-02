"""Multi-GPU cache shards must preserve provenance and full-corpus calibration."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "lerobot/skillVLA/libero/configs/train_skills/DP/eval/src"
spec = importlib.util.spec_from_file_location("libero_slurm_pool_test", SRC / "slurm_pool.py")
MOD = importlib.util.module_from_spec(spec)
# Other script tests use a module named config too; bind the native wrapper.
config_spec = importlib.util.spec_from_file_location("config", SRC / "config.py")
config = importlib.util.module_from_spec(config_spec)
config_spec.loader.exec_module(config)
previous = sys.modules.get("config")
sys.modules["config"] = config
spec.loader.exec_module(MOD)
if previous is None:
    del sys.modules["config"]
else:
    sys.modules["config"] = previous


def test_resume_preserves_completed_caches_and_rejects_other_source(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    manifest = {"dataset": "libero", "checkpoint": "010000"}
    (old / "source").mkdir(parents=True)
    (old / "source/skillset_manifest.json").write_text(json.dumps(manifest))
    for name in ["pca/std_h24.npz", "raw/probe/ep0000123.npz", "clusters/probe/k5/ep0000123.npz"]:
        path = old / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    (old / "raw/probe/ep0000124.tmp.npz").write_bytes(b"interrupted writer")
    settings = dict(resume_artifact_dir=str(old), artifact_dir=str(new), source_manifest=manifest)
    assert MOD.restore_caches(settings) == 3
    assert not (new / "raw/probe/ep0000124.tmp.npz").exists()
    assert (new / "raw/probe/ep0000123.npz").read_bytes() == (old / "raw/probe/ep0000123.npz").read_bytes()
    assert MOD.restore_caches(settings) == 0  # Repeating preparation preserves restored files.
    with pytest.raises(ValueError, match="different dataset"):
        MOD.restore_caches(dict(settings, source_manifest={"checkpoint": "100000"}))


def test_four_shards_cover_cached_and_uncached_episodes_exactly_once(tmp_path):
    raw = tmp_path / "raw/probe"
    raw.mkdir(parents=True)
    (raw / "ep0000001.npz").touch()
    rows = [dict(episode_index=i, length=100 + 10 * i) for i in range(20)]
    shards = MOD.balanced_shards(rows, 4, tmp_path)
    assert len(shards) == 4
    assert sorted(ep for shard in shards for ep in shard) == list(range(20))
    assert all(shard == sorted(shard) and shard for shard in shards)
    assert MOD.balanced_shards(rows, 4, tmp_path) == shards


def test_merge_waits_for_every_shard_and_rejects_modified_settings(tmp_path):
    import hashlib
    settings = tmp_path / "settings.json"
    settings.write_text('{}')
    plan = dict(episodes=[1, 2, 3, 4], shards=[[1, 3], [2, 4]],
                settings_sha256=hashlib.sha256(settings.read_bytes()).hexdigest())
    (tmp_path / "pool.json").write_text(json.dumps(plan))
    (tmp_path / "worker_000_complete.json").write_text(json.dumps(dict(state="CACHES_READY", episodes=[1, 3])))
    with pytest.raises(FileNotFoundError):
        MOD.validate_completion(tmp_path)
    second = tmp_path / "worker_001_complete.json"
    second.write_text(json.dumps(dict(state="CACHES_READY", episodes=[2, 3])))
    with pytest.raises(ValueError, match="mismatched GPU shard"):
        MOD.validate_completion(tmp_path)
    second.write_text(json.dumps(dict(state="CACHES_READY", episodes=[2, 4])))
    assert MOD.validate_completion(tmp_path) == 4
    settings.write_text('{"threshold_calibration": "changed"}')
    with pytest.raises(ValueError, match="settings changed"):
        MOD.validate_completion(tmp_path)
