"""Geometry and time alignment of the CPU-only DROID target audit."""
from pathlib import Path
import runpy

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
M = runpy.run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/train_skillVLA/build_data/eval/src/visualize_targets.py'))
C = runpy.run_path(str(ROOT / 'lerobot/skillVLA/droid/configs/train_skillVLA/build_data/eval/src/calibrated_targets.py'))


def test_moving_wrist_uses_camera_at_observation_not_goal_frame():
    k = np.array([[100., 0., 160.], [0., 100., 90.], [0., 0., 1.]])
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[2, 0, 3] = .5
    target = np.array([.5, 0., 1.])
    np.testing.assert_allclose(M['calibrated_projection'](target, k, M['per_frame'](poses, 0, 3)), [210., 90.])
    np.testing.assert_allclose(M['calibrated_projection'](target, k, M['per_frame'](poses, 2, 3)), [160., 90.])
    assert M['calibrated_projection']([0, 0, -1], k, poses[0]) is None


def test_letterbox_does_not_confuse_native_uv_with_input_pixels():
    # 320x180 -> 224x126 with 49px vertical padding.
    np.testing.assert_allclose(M['letterbox_pixel']([160., 90.], 180, 320, 224), [112., 112.])
    np.testing.assert_allclose(M['letterbox_pixel']([160., 0.], 180, 320, 224), [112., 49.])
    assert M['letterbox_pixel'](None, 180, 320, 224) is None


def test_shared_v3_video_has_episode_offset_and_rejects_misalignment(tmp_path):
    video = tmp_path / 'cam-2-3.mp4'; video.touch()
    meta = {'episode_index': 7, 'videos/cam/chunk_index': 2, 'videos/cam/file_index': 3,
            'videos/cam/from_timestamp': 10.}
    info = {'fps': 15, 'video_path': '{video_key}-{chunk_index}-{file_index}.mp4'}
    assert M['video_source'](tmp_path, info, meta, 'cam') == (video, 150)
    meta['videos/cam/from_timestamp'] = 10.03
    with pytest.raises(ValueError, match='Unaligned'):
        M['video_source'](tmp_path, info, meta, 'cam')


def test_ft_target_movie_reads_saved_build_without_pt_training_or_vsa_weights(tmp_path,monkeypatch):
    import json,yaml
    run=tmp_path/'coffee_ft';meta=run/'skillvla/meta';meta.mkdir(parents=True)
    (meta/'info.json').write_text(json.dumps({'skill_spatial_state_key':'observation.states.ee_state',
        'skill_target_image_size':224}))
    (meta/'stats.json').write_text(json.dumps({'observation.states.ee_state':{
        'q01':[-1.,-2.,-3.,0.,0.,0.],'q99':[1.,2.,3.,0.,0.,0.]}}))
    for name in ('skill_focus_uv.npz','skill_latents.npz'):
        (run/name).touch()
    (run/'build_verified.json').write_text(json.dumps({'verified':True}))
    config=tmp_path/'movie.yaml';config.write_text(yaml.safe_dump({'ft_common_config':'common.yaml','episode_id':0}))
    def resolver(path):
        if str(path).endswith('droid/configs/train_skills/src/train_skills_config.py'):
            return {'load_config':lambda p:{'ft_common':str(p)}}
        if str(path).endswith('FT/src/data.py'):
            return {'plan':lambda cfg:{'output':str(run)}}
        raise AssertionError('Preview must not load a PT training/VSA configuration')
    monkeypatch.setattr(runpy,'run_path',resolver)
    plan=M['settings'](config)
    assert plan['dataset']==run/'skillvla' and plan['episode']==0
    assert plan['size']==224 and plan['grid']==16
    np.testing.assert_array_equal(plan['q01'],[-1.,-2.,-3.])
    np.testing.assert_array_equal(plan['q99'],[1.,2.,3.])


def test_video_switches_goal_on_exclusive_boundary_and_flashes(monkeypatch):
    source = ROOT / 'lerobot/skillVLA/droid/configs/train_skillVLA/build_data/eval/src'
    monkeypatch.syspath_prepend(str(source))
    video = runpy.run_path(str(source / 'visualize_video.py'))
    skills = [dict(frame_start=0, frame_end=10), dict(frame_start=10, frame_end=20)]
    rank = video['skill_frames'](skills, 20)
    assert rank[9] == 0 and rank[10] == 1 and rank[19] == 1
    assert video['transition_strength'](0, 0) == 0
    assert video['transition_strength'](10, 10) == pytest.approx(.18)
    assert video['transition_strength'](15, 10) > 0
    assert video['transition_strength'](16, 10) == 0
    with pytest.raises(ValueError, match='overlapping'):
        video['skill_frames'](skills + [dict(frame_start=5, frame_end=12)], 20)


def test_tcp_local_offset_rotates_and_matches_user_euler_formula():
    from scipy.spatial.transform import Rotation
    euler = np.array([[0., 0., 0.], [np.pi/2, 0., 0.], [.7, -.3, 1.2]])
    rotation = Rotation.from_euler('xyz', euler)
    pose = np.c_[np.ones((3,3)), rotation.as_rotvec()]
    result = C['tcp_pose'](pose, [0., 0., .15])
    expected = pose[:, :3] + rotation.as_matrix() @ np.array([0.,0.,.15])
    np.testing.assert_allclose(result[:, :3], expected, atol=1e-12)
    np.testing.assert_allclose(result[1,:3], [1., .85, 1.], atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(result[:,:3]-pose[:,:3],axis=1), .15)
    np.testing.assert_array_equal(result[:,3:],pose[:,3:])


def test_tcp_projection_camera_to_base_and_patch_agree_after_letterbox():
    k = np.array([[100.,0.,160.],[0.,100.,90.],[0.,0.,1.]])
    camera = np.eye(4);camera[0,3] = .5
    row = C['patch_target']([.8, -.2, 1.], [.5,0.,1.], k, camera,
        height=180,width=320,size=224,grid=16)
    np.testing.assert_allclose(row['native_pixel'], [190.,70.])
    np.testing.assert_allclose(row['input_pixel'], [(190+.5)*.7-.5,(70+.5)*.7-.5+49])
    assert row['patch_valid']
    col, r = np.floor((np.asarray(row['uv'])+1)/2*16).astype(int)
    assert row['patch_cell']==r*16+col
    # A native point above the video can land in padding but must stay masked.
    outside = C['patch_target']([.5,-1.,1.],[.5,0.,1.],k,camera,
        height=180,width=320,size=224,grid=16)
    assert 0 < outside['input_pixel'][1] < 49
    assert not outside['patch_valid'] and outside['patch_cell']==-1
    self_target = C['patch_target']([.5,0.,1.],[.5,0.,1.],k,camera,
        height=180,width=320,size=224,grid=16,exclude_self=True)
    assert self_target['self_masked'] and not self_target['patch_valid']
    assert C['project']([0,0,-1],k,np.eye(4)) is None


@pytest.mark.parametrize('repeat',[1,3])
def test_training_wrist_geometry_matches_visual_preview_with_repeated_queries(repeat):
    import torch
    from lerobot.policies.skillVLA.calibrated_targets import rectified_patch_labels
    k = np.array([[100.,0.,160.],[0.,100.,90.],[0.,0.,1.]])
    current = np.array([[0.,0.,1.]]*4,dtype=np.float32)
    goal = np.array([[.3,-.2,1.],[0.,0.,1.],[0.,-1.,1.],[0.,0.,-1.]],dtype=np.float32)
    projection = np.c_[k,np.zeros(3)]
    expected = [C['patch_target'](g,c,k,np.eye(4),height=180,width=320,size=224,grid=16,exclude_self=True)
                for g,c in zip(goal,current)]
    batch = dict(skill_wrist_camera_matrix=torch.tensor(np.tile(projection,(4,1,1)),dtype=torch.float32),
        skill_patch_image_hw=torch.tensor([[180.,320.]]*4),skill_patch_current_xyz=torch.from_numpy(current))
    labels,pixels,valid = rectified_patch_labels(batch,torch.from_numpy(goal).repeat_interleave(repeat,0),
        grid=16,size=224,repeat=repeat)
    np.testing.assert_array_equal(labels,np.repeat([e['patch_cell'] for e in expected],repeat))
    np.testing.assert_array_equal(valid,np.repeat([e['patch_valid'] for e in expected],repeat))
    np.testing.assert_allclose(pixels[:repeat],np.tile(expected[0]['input_pixel'],(repeat,1)),atol=2e-5)


def test_policy_auxiliary_reads_calibrated_wrist_not_joint_proprio():
    import torch
    from types import SimpleNamespace
    from lerobot.policies.skill_expert.modeling_skill_expert import SkillExpertPolicy
    from lerobot.policies.skill_expert.processor_skill_expert import skill_expert_batch_to_transition
    from lerobot.policies.skillVLA.processor_skillVLA import SkillVLAPreserveRawStateProcessorStep
    from lerobot.processor.converters import transition_to_batch
    top = torch.zeros(2,256,requires_grad=True)
    wrist = torch.zeros(2,256,requires_grad=True)
    config = SimpleNamespace(architecture_label='calibrated_test',uses_dual_bottleneck=False,
        trains_agent_patch_alignment=True,trains_agent_end_state_prediction=False,dino_image_size=224,
        wrist_patch_align_target_sigma=.7)
    policy = SimpleNamespace(config=config,model=SimpleNamespace(predict_training_camera_patch_logits=lambda:(top,wrist)))
    k = torch.tensor([[100.,0.,160.,0.],[0.,100.,90.,0.],[0.,0.,1.,0.]])
    batch = dict(skill_decoder_state=torch.full((2,8),100.),  # joint values must never enter geometry
        skill_end_state=torch.tensor([[.3,-.2,1.]]*2),skill_end_state_valid=torch.ones(2,dtype=torch.bool),
        skill_focus_uv=torch.zeros(2,2),skill_focus_valid=torch.tensor([True,False]),
        skill_wrist_camera_matrix=k.repeat(2,1,1),skill_patch_image_hw=torch.tensor([[180.,320.]]*2),
        skill_patch_current_xyz=torch.tensor([[0.,0.,1.]]*2))
    batch['observation.state'] = batch['skill_decoder_state'].clone()
    batch = transition_to_batch(SkillVLAPreserveRawStateProcessorStep()(skill_expert_batch_to_transition(batch)))
    assert batch['skill_wrist_camera_matrix'].shape == (2,3,4)
    loss,metrics = SkillExpertPolicy._wrist_patch_alignment_loss(policy,batch,top_k=1)
    assert metrics['wrist_patch/valid_fraction']==pytest.approx(1.)
    assert metrics['agent_patch/valid_fraction']==pytest.approx(.5)
    loss.backward()
    assert torch.count_nonzero(wrist.grad)>0
    assert torch.count_nonzero(top.grad[0])>0 and torch.count_nonzero(top.grad[1])==0


def test_built_video_keeps_saved_uv_instead_of_replacing_it_with_preview(tmp_path, monkeypatch):
    import pandas as pd
    source = ROOT / 'lerobot/skillVLA/droid/configs/train_skillVLA/build_data/eval/src'
    monkeypatch.syspath_prepend(str(source))
    video = runpy.run_path(str(source / 'visualize_video.py'))
    k = np.array([[100.,0.,160.],[0.,100.,90.],[0.,0.,1.]])
    matrix = np.c_[k,np.zeros(3)].astype(np.float32)
    path = tmp_path / 'data.parquet'
    pd.DataFrame(dict(episode_index=[0,0],skill_wrist_camera_matrix=[matrix.ravel()]*2,
        skill_patch_image_hw=[[180.,320.]]*2,skill_patch_current_xyz=[[0.,0.,1.]]*2)).to_parquet(path)
    saved_uv = [.75,-.5]  # Deliberately differs from projection: must not be silently corrected.
    episode = dict(episode_id=0,data_path=path,skills=[dict(xyz=[.3,-.2,1.],uv=saved_uv,
        uv_visible=True,cameras={'external':dict(actual_patch_pixel=[195.5,55.5],
            actual_patch_cell=61,patch_valid=True)})])
    plan = dict(size=224,grid=16,info={'features':{
        key:{'shape':[180,320,3]} for _,key in video['CAMERAS'].values()}})
    calibration = {prefix+'.'+suffix:value for prefix in ('exterior_1','wrist')
        for suffix,value in [('intrinsics',k),('camera_to_base',np.eye(4))]}
    eef = np.array([[0.,0.,1.,0.,0.,0.]]*2)
    result = video['recorded_built_frames'](plan,episode,eef,np.array([0,0]),calibration)
    np.testing.assert_array_equal(result[0],eef)
    assert episode['skills'][0]['uv'] == saved_uv
    for frame in plan['calibrated_frames']:
        assert frame['external']['uv'] == saved_uv
        assert frame['external']['patch_cell'] == 61
        assert frame['wrist']['patch_valid']
    assert plan['stored_targets_only']
