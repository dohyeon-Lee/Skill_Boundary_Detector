"""Parallel FT must compare actual joint commands, not raw absolute targets."""
from pathlib import Path
import json
import runpy

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
RUNNER = runpy.run_path(str(ROOT/'lerobot/skillVLA/droid/configs/train_skillVLA/FT/src/run_parallel.py'))


def test_shared_signal_verification_uses_derived_velocity_and_selected_frames(tmp_path):
    raw, built = tmp_path/'raw', tmp_path/'built'
    rows = pd.DataFrame(dict(episode_index=[0,0,1,1],frame_index=[0,1,0,1],task_index=[0]*4,
        **{'action':[[50.]*8]*4, 'derived.action.joint_velocity':[[float(i)]*7 for i in range(4)],
           'source.action.gripper_position':[[.2]]*4,
           'observation.states.joint_state':[[.3]*7]*4,
           'observation.states.gripper_state':[[.4]]*4}))
    labels=rows.copy()
    labels['action']=[[float(i)]*7+[.2] for i in range(4)]
    labels['observation.state']=[[.3]*7+[.4]]*4
    for folder, frame in ((raw,rows),(built,labels)):
        (folder/'meta').mkdir(parents=True);(folder/'data').mkdir()
        (folder/'meta/info.json').write_text(json.dumps(dict(fps=15,droid={'commanded_joint_velocity_available':False})))
        frame.to_parquet(folder/'data/file.parquet')
    expected=RUNNER['signals'](raw,[1],raw=True)
    assert expected==RUNNER['signals'](built,[1])
    labels.at[0,'action']=[100.]*8
    labels.to_parquet(built/'data/file.parquet')
    assert expected==RUNNER['signals'](built,[1])
    labels.at[2,'action']=[100.]*8
    labels.to_parquet(built/'data/file.parquet')
    assert expected!=RUNNER['signals'](built,[1])
    with pytest.raises(ValueError,match='missing'):
        RUNNER['signals'](built,[1,2])


def test_invalid_parallel_destination_is_rejected_before_creating_jobs(tmp_path):
    common=tmp_path/'common.yaml'
    common.write_text('parallel_training:\n  pi05: {enabled: true, target: invalid}\n'
                      '  vsa: {enabled: false, target: slurm}\n'
                      '  predictor: {enabled: false, target: slurm}\n')
    bundle=tmp_path/'bundle'
    with pytest.raises(ValueError,match='Invalid parallel_training target'):
        RUNNER['prepare'](common,bundle,{})
    assert not bundle.exists()
