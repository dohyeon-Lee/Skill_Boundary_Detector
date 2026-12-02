import json
import threading
import time

from tools.remote.notifications import Outbox


def setup(tmp_path):
    folder = tmp_path / '.cache/yonsei_desk'
    folder.mkdir(parents=True)
    (folder / 'notifications.json').write_text(json.dumps({
        'enabled': True, 'enabled_at': 100, 'prompt': '검증 후 노션을 갱신하라.'}))
    monitor = tmp_path / '.slurm_monitor'
    monitor.mkdir()
    (monitor / 'state.json').write_text(json.dumps({'config':{
        'thread_id':'current', 'codex_command':'codex', 'project_root':str(tmp_path)}}))
    return folder


def wait_for(path, status):
    for _ in range(100):
        if path.exists() and json.loads(path.read_text()).get('delivery', {}).get('status') == status:
            return
        time.sleep(.01)
    raise AssertionError(path.read_text() if path.exists() else 'No outbox')


def test_live_training_arms_then_sends_once_to_current_connection(tmp_path):
    setup(tmp_path)
    calls=[]
    box=Outbox(tmp_path,lambda c,m:(calls.append((c,m)) or {'status':'sent'}))
    manifests={'old':{'created_at':1,'training':{'total':20000},'environment':{'TOKEN':'secret'}}}
    rows={'old':{'state':'RUNNING'}}
    box.poll(rows,manifests)
    rows['old']['state']='COMPLETED'
    rows['old']['job_ids']=['123']
    box.poll(rows,manifests)
    path=tmp_path/'.cache/yonsei_launches/old/notification.json'
    wait_for(path,'sent')
    Outbox(tmp_path,lambda *_:calls.append('duplicate')).poll(rows,manifests)
    assert len(calls)==1 and calls[0][0]['thread_id']=='current'
    assert 'secret' not in calls[0][1]


def test_enabling_never_replays_history_and_unknown_accounting_is_not_completion(tmp_path):
    setup(tmp_path);calls=[]
    box=Outbox(tmp_path,lambda *_:(calls.append(1) or {'status':'sent'}))
    manifests={'history':{'created_at':1,'evaluation':{'output':'old'}},
               'new':{'created_at':101,'evaluation':{'output':'new'}}}
    rows={'history':{'state':'COMPLETED'},'new':{'state':'ACCOUNTING'}}
    box.poll(rows,manifests)
    assert not calls
    rows['new']['state']='FAILED'
    box.poll(rows,manifests)
    wait_for(tmp_path/'.cache/yonsei_launches/new/notification.json','sent')
    assert calls==[1]


def test_disabled_missing_connection_and_dry_run_never_send(tmp_path):
    folder=setup(tmp_path);calls=[]
    box=Outbox(tmp_path,lambda *_:calls.append(1))
    rows={'new':{'state':'COMPLETED','job_ids':['123']}}
    manifests={'new':{'created_at':101,'evaluation':{'output':'new'},'dry_run':True}}
    box.poll(rows,manifests)
    manifests['new']['dry_run']=False
    (folder/'notifications.json').write_text('{"enabled":false}')
    box.poll(rows,manifests)
    (folder/'notifications.json').write_text('{"enabled":true,"enabled_at":100,"prompt":"x"}')
    (tmp_path/'.slurm_monitor/state.json').unlink()
    box.poll(rows,manifests)
    assert not calls


def test_crash_during_delivery_is_uncertain_and_cannot_duplicate(tmp_path):
    setup(tmp_path);calls=[]
    path=tmp_path/'.cache/yonsei_launches/new/notification.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"armed":true,"delivery":{"status":"sending"}}')
    box=Outbox(tmp_path,lambda *_:calls.append(1))
    box.poll({'new':{'state':'COMPLETED'}},{'new':{'created_at':101,'training':{'total':10}}})
    assert json.loads(path.read_text())['delivery']['status']=='uncertain' and not calls


def test_slow_delivery_does_not_block_poll_or_start_duplicate(tmp_path):
    setup(tmp_path);gate=threading.Event();calls=[]
    def sender(*_):
        calls.append(1);gate.wait(5);return {'status':'sent'}
    box=Outbox(tmp_path,sender)
    rows={'new':{'state':'COMPLETED','job_ids':['123']}}
    manifests={'new':{'created_at':101,'evaluation':{'output':'new'}}}
    box.poll(rows,manifests);box.poll(rows,manifests)
    gate.set()
    wait_for(tmp_path/'.cache/yonsei_launches/new/notification.json','sent')
    assert len(calls)==1


def test_launcher_success_without_gpu_job_does_not_notify(tmp_path):
    setup(tmp_path);calls=[]
    box=Outbox(tmp_path,lambda *_:(calls.append(1) or {'status':'sent'}))
    rows={'new':{'state':'COMPLETED','job_ids':[],'session_states':[]}}
    manifests={'new':{'created_at':101,'evaluation':{'output':'new'}}}
    box.poll(rows,manifests)
    assert not calls
    rows['new'].update(existing_allocation=True,session_states=['COMPLETED'])
    box.poll(rows,manifests)
    wait_for(tmp_path/'.cache/yonsei_launches/new/notification.json','sent')
    assert calls==[1]
