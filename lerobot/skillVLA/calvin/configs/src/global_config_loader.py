"""Reuse the common server profiles; keep CALVIN roots/selection independent."""
from pathlib import Path
import runpy

SHARED = Path(__file__).resolve().parents[3] / 'libero/configs/src/global_config_loader.py'
load_global_config = runpy.run_path(str(SHARED))['load_global_config']
