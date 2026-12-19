"""Independent scheduler/storage failures: no trainer or production process."""
import errno
import json
from pathlib import Path

from mesh.runtime import model_save as ms


def scheduler(tmp_path, *, clock, export=None):
    def write(target):
        target.mkdir();(target/'weights').write_bytes(b'packed model')
    return ms.ModelSaveScheduler(tmp_path,run_id='r',generation='g',export=export or write,
        verify=lambda p:dict(run_id='r',generation='g'),clock=lambda:clock[0],default_every_seconds=60,retry_seconds=1)


def request(s, *, sequence=1, enabled=True, request_id='', request_step=0, every_steps=0):
    ms.atomic_json(s.control_file,dict(schema=1,run_id='r',generation='g',sequence=sequence,
        enabled=enabled,every_seconds=0,every_steps=every_steps,request_id=request_id,request_step=request_step))


def test_manual_periodic_off_and_frontier_step_schedule(tmp_path):
    now=[100.];s=scheduler(tmp_path,clock=now)
    assert s.tick(step=1536) is None
    request(s,enabled=False);now[0]+=100
    assert s.tick(step=4096) is None
    request(s,sequence=2,request_id='manual',request_step=3072)
    assert s.tick(step=3000) is None
    saved=s.tick(step=3072);assert saved and saved['reason']=='request:manual'
    now[0]+=10;assert s.tick(step=3072) is None
    request(s,sequence=3,every_steps=1024)
    assert s.tick(step=4095) is None
    assert s.tick(step=4096)['reason']=='step:4'


def test_enospc_preserves_previous_and_manual_retry(tmp_path):
    now=[100.];fail=[False]
    def write(target):
        if fail[0]:raise OSError(errno.ENOSPC,'disk full')
        target.mkdir();(target/'weights').write_bytes(b'packed model')
    s=scheduler(tmp_path,clock=now,export=write)
    request(s,request_id='first');first=s.tick(step=100);assert first
    previous=json.loads((tmp_path/'LATEST.json').read_text())
    fail[0]=True;now[0]+=10;request(s,sequence=2,request_id='second')
    assert s.tick(step=200) is None
    assert json.loads((tmp_path/'LATEST.json').read_text())==previous
    assert (tmp_path/first['path']).is_dir()
    assert 'second' not in s.state['completed_requests']
    fail[0]=False;now[0]+=10
    assert s.tick(step=200)['reason']=='request:second'


def test_latest_publication_failure_keeps_manual_request_pending(tmp_path,monkeypatch):
    now=[100.];s=scheduler(tmp_path,clock=now)
    request(s,request_id='manual')
    atomic=ms.atomic_json;failed=[False]
    def flaky(path,doc):
        if Path(path).name=='LATEST.json' and not failed[0]:
            failed[0]=True;raise OSError(errno.ENOSPC,'disk full publishing latest')
        atomic(path,doc)
    monkeypatch.setattr(ms,'atomic_json',flaky)
    assert s.tick(step=100) is None
    assert 'manual' not in s.state['completed_requests']
    now[0]+=10
    assert s.tick(step=100)['reason']=='request:manual'
    assert (tmp_path/'LATEST.json').exists()


def test_periodic_retry_crossing_hour_reuses_original_artifact_and_step(tmp_path,monkeypatch):
    now=[100.];s=scheduler(tmp_path,clock=now)
    atomic=ms.atomic_json;fail=[True]
    def flaky(path,doc):
        if Path(path).name=='LATEST.json' and fail[0]:
            raise OSError(errno.ENOSPC,'no room for latest pointer')
        atomic(path,doc)
    monkeypatch.setattr(ms,'atomic_json',flaky)
    now[0]=161.
    assert s.tick(step=100) is None
    paths=list(tmp_path.glob('model-*'));assert len(paths)==1
    # A restarted service must keep the same unfinished save despite many
    # elapsed cadence buckets and a much newer publication counter.
    now[0]+=3600;fail[0]=False
    resumed=scheduler(tmp_path,clock=now)
    resumed.export=lambda _:(_ for _ in ()).throw(AssertionError('re-exported completed bytes'))
    row=resumed.tick(step=900)
    assert row['step']==100 and row['path']==paths[0].name
    assert list(tmp_path.glob('model-*'))==paths
    assert 'pending' not in resumed.state


def test_relay_save_labels_expert_median_and_keeps_trunk_schedule(tmp_path):
    from ops.fleet.model_save import export_train_step
    now = [100.]
    def export(target):
        (target / 'relay_pack').mkdir(parents=True)
        (target / 'relay_pack' / 'manifest.json').write_text(json.dumps({'experts': {
            'a': {'source_step': 2900}, 'b': {'source_step': 3000}, 'c': {'source_step': 3100},
            'old': {}}}))
    s = scheduler(tmp_path, clock=now, export=export)
    s.label_step = export_train_step
    now[0] += 61
    row = s.tick(step=0)
    assert (row['step'], row['trunk_step']) == (3000, 0)
    assert json.loads((tmp_path / 'LATEST.json').read_text()) == dict(run_id='r', generation='g', **row)
    assert json.loads(s.state_file.read_text())['saves'][-1] == row
    now[0] += 61
    row = s.tick(step=1000)
    assert (row['step'], row['trunk_step']) == (3000, 1000)
    # Expert labels must not delay step-scheduled saves on the trunk clock.
    request(s, every_steps=1000)
    now[0] += 2
    assert s.tick(step=1999) is None
    assert s.tick(step=2000)['trunk_step'] == 2000
    target = tmp_path / row['path']
    assert export_train_step(target, 4000) == 4000
    (target / 'relay_pack' / 'manifest.json').write_text('{"experts": {"old": {}}}')
    assert export_train_step(target, 500) == 500
    assert export_train_step(tmp_path / 'legacy', 500) == 500


def test_time_cadence_counts_from_attempt_start_not_completion(tmp_path):
    """An hourly save whose export takes 20 min must land every 60 min, not every 80 (~95 on relay_b)."""
    now=[0.]
    def slow(target):
        now[0]+=1200.   # the export itself takes 20 min
        target.mkdir();(target/'weights').write_bytes(b'packed model')
    s=ms.ModelSaveScheduler(tmp_path,run_id='r',generation='g',export=slow,verify=lambda p:dict(run_id='r',generation='g'),
        clock=lambda:now[0],default_every_seconds=3600,retry_seconds=1)
    starts=[]
    for tick in range(0, 4*3600+1, 60):
        now[0]=max(now[0], float(tick))
        before=now[0]
        if s.tick(step=0):starts.append(before)
    assert starts==[3600.,7200.,10800.,14400.]
    assert s.state['last_success_started']==14400. and s.state['last_success']==15600.


def test_time_cadence_anchor_is_the_start_of_the_successful_attempt(tmp_path):
    now=[3600.];fail=[True]
    def flaky(target):
        if fail[0]:raise RuntimeError('boom '+'x'*400)
        target.mkdir();(target/'weights').write_bytes(b'packed model')
    s=ms.ModelSaveScheduler(tmp_path,run_id='r',generation='g',export=flaky,verify=lambda p:dict(run_id='r',generation='g'),
        clock=lambda:now[0],default_every_seconds=3600,retry_seconds=60)
    s.state['created_at']=0.
    assert s.tick(step=0) is None
    assert s.last_error=='RuntimeError: boom '+'x'*400          # never truncated to 240 chars
    # the retry lands more than an interval later: the cadence runs from THAT attempt's start (no immediate
    # back-to-back export), and the pending save keeps its key/artifact
    key=s.state['pending']['key']
    fail[0]=False;now[0]=3600.+4000
    row=s.tick(step=0);assert row and row['path']=='model-'+key
    assert s.state['last_success_started']==7600.
    now[0]=11199.;assert s.tick(step=0) is None
    now[0]=11200.;assert s.tick(step=0)


def test_service_keeps_one_log_per_attempt_and_journals_retry_with_the_tail(tmp_path,monkeypatch,capsys):
    from types import SimpleNamespace
    import subprocess
    from ops.fleet import model_save as service
    root=tmp_path/'saves'
    final=SimpleNamespace(state={'phase':'WAIT_INTENT'},last_error='',tick=lambda:None)
    monkeypatch.setattr(service,'final_service',lambda *args:(final,None))
    monkeypatch.setattr(service.signal,'signal',lambda *args:None)
    monkeypatch.setattr(service,'published_step',lambda config:100)
    monkeypatch.setattr(service,'probe_faa_identity',lambda config:'')
    seen=[]
    def failing_export(command,*,env,stdout,stderr,check,timeout):
        seen.append(timeout)
        stdout.write('line %d\n'%len(seen)+''.join('noise %d\n'%i for i in range(100))
                     +"PackError: expert coverage incomplete or unexpected\n");stdout.flush()
        raise subprocess.CalledProcessError(1,command)
    monkeypatch.setattr(service.subprocess,'run',failing_export)
    config=dict(root=str(root),run_id='r',generation='g',producer_config='p',coverage='c',model_config='m')
    root.mkdir()
    ms.atomic_json(root/'schedule.json',dict(schema=1,run_id='r',generation='g',sequence=1,enabled=True,
        every_seconds=0,every_steps=0,request_id='manual',request_step=0))
    for attempt in range(2):
        state_file=root/'state.json'
        if state_file.exists():   # lift the retry throttle between the two passes
            state=json.loads(state_file.read_text());state['last_attempt']=0.;ms.atomic_json(state_file,state)
        service.run(config,once=True)
    assert seen==[service.EXPORT_TIMEOUT_S]*2 and service.EXPORT_TIMEOUT_S>=3600
    logs=sorted((root/'export_logs').glob('*.log'))
    assert len(logs)==2 and not (root/'last_export.log').exists()
    assert {logs[0].read_text().splitlines()[0],logs[1].read_text().splitlines()[0]}=={'line 1','line 2'}
    out=capsys.readouterr().out
    assert out.count('model_save=RETRY failures=')==2 and 'model_save=RETRY failures=2 ' in out
    assert 'PackError: expert coverage incomplete or unexpected' in out and str(logs[-1]) in out
    status=json.loads((root/'status.json').read_text())
    assert status['last_error'].endswith('PackError: expert coverage incomplete or unexpected')
    assert 'noise 99' in status['last_error'] and 'noise 50' not in status['last_error']   # bounded tail, untruncated error


def test_export_logs_are_pruned_oldest_first(tmp_path):
    from ops.fleet.model_save import prune_export_logs
    for i in range(5):(tmp_path/('2026090%dT000000Z-aaaa.log'%i)).write_text(str(i))
    prune_export_logs(tmp_path,keep=3)
    assert sorted(p.read_text() for p in tmp_path.glob('*.log'))==['2','3','4']
