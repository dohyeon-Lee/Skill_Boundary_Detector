"""Native pi0.5 FT; verify selected-episode FT stats and serialize checkpoint I/O."""
from pathlib import Path
import fcntl, json, os, runpy, shutil, sys, time
import numpy as np
R=Path(os.environ['PROJECT_ROOT']);A=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'lerobot/src'))
from lerobot.scripts import lerobot_train as native
from lerobot.utils.ft_normalization import checkpoint_normalization_stats
original=native.make_pre_post_processors

def make_processors(*args,**kwargs):
    result=original(*args,**kwargs)
    if os.environ.get('SBD_GPU_GUARD_CHILD')=='1':
        assert os.environ['FT_NORMALIZATION_STATS']=='ft'
        d=Path(os.environ['FT_OUTPUT_DIR'])/'runtime_processors';d.mkdir(exist_ok=True)
        result[0].save_pretrained(d);result[1].save_pretrained(d)
        actual=checkpoint_normalization_stats(d);expected=kwargs['dataset_stats'];verified={}
        for feature in ['observation.state','action']:
            assert set(expected[feature])<=set(actual[feature])
            for stat in expected[feature]:
                assert np.allclose(actual[feature][stat],expected[feature][stat],rtol=1e-6,atol=1e-7),(feature,stat,'FT statistics mismatch')
            verified[feature]=sorted(expected[feature])
        (d/'verified.json').write_text(json.dumps(dict(at=time.time(),normalization_stats='ft',
            run_id=os.environ.get('SBD_TRAINING_PARENT_ID'),job_id=os.environ.get('SLURM_JOB_ID'),actual_processor_stats_equal_selected_FT=True,
            dataset=os.environ['FT_DATASET_DIR'],episodes=list(range(10)),verified=verified),indent=2))
    return result

native.make_pre_post_processors=make_processors
runpy.run_path(str(R/'lerobot/skillVLA/libero/configs/train_pi05/FT/src/train.py'),run_name='__main__')
