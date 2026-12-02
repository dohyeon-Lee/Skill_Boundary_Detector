"""Opt-in bridges to native checkpoint archive and HF backup workers."""
import json
import logging
from pathlib import Path
import subprocess
import sys


def _command(cfg, operation, checkpoint=None):
    if not getattr(cfg, "checkpoint_archive", ""):
        return
    script = Path(__file__).resolve().parents[4] / "tools/server_sync/checkpoint_archive.py"
    command = [sys.executable, str(script), operation]
    if operation == "register":
        command += ["--checkpoint", str(checkpoint), "--keep", str(cfg.keep_checkpoints),
                    "--destination", cfg.checkpoint_archive]
    else:
        state = Path(cfg.output_dir) / ".checkpoint_archive/config.json"
        if not state.is_file():
            return
        command += ["--run", str(cfg.output_dir)]
    subprocess.run(command, check=True)


def queue_checkpoint_archive(cfg, checkpoint):
    if getattr(cfg, "checkpoint_hf_repo", ""):
        _hf_command(cfg, "register")
        return
    _command(cfg, "register", checkpoint)


def finish_checkpoint_archive(cfg):
    if getattr(cfg, "checkpoint_hf_repo", ""):
        state = Path(cfg.output_dir) / ".hf_checkpoint_sync/config.json"
        if state.is_file():
            logging.info("Training updates finished; flushing HF checkpoint backup.")
            _hf_command(cfg, "drain")
        return
    if getattr(cfg, "checkpoint_archive", ""):
        logging.info("Training updates finished; flushing checkpoint archive before releasing the job.")
        _command(cfg, "drain")


def _hf_command(cfg, operation):
    script = Path(__file__).resolve().parents[4] / "tools/server_sync/hf_training_checkpoints.py"
    command = [sys.executable, str(script), operation, "--run", str(cfg.output_dir)]
    if operation == "register":
        command += ["--repo", cfg.checkpoint_hf_repo, "--keep", str(cfg.keep_checkpoints),
                    "--protect", json.dumps(cfg.protect_checkpoints)]
    subprocess.run(command, check=True)
