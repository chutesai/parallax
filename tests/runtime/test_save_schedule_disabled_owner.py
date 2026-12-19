import json
from mesh.runtime.save_schedule import SaveSchedule


def test_owner_cadence_zero_can_accept_runtime_one_wave_and_cadence(tmp_path):
    path=tmp_path/'save_schedule.json'
    owner=SaveSchedule.from_env(tmp_path,env={'MESH_SAVE_EVERY':'0','MESH_FLEET_CHECKPOINT':'1'},log=lambda line:None)
    assert owner.enabled and owner.next_save_step(1) is None
    # One explicit 512-step wave, then off. This uses the existing schedule
    # document rather than a parallel, unqualified request mechanism.
    path.write_text(json.dumps({'schema':1,'entries':[
        {'effective_from_step':512,'save_every':512},
        {'effective_from_step':1024,'save_every':0}]}))
    assert owner.poll(1)
    assert owner.is_save_step(512) and not owner.is_save_step(1024)
    assert owner.next_save_step(512) is None
    path.write_text(json.dumps({'schema':1,'entries':[{'effective_from_step':1024,'save_every':512}]}))
    assert owner.poll(16)
    assert owner.is_save_step(1024) and owner.is_save_step(1536)


def test_learner_ignores_schedule_until_promoted_and_demotion_disables(tmp_path):
    path=tmp_path/'save_schedule.json'
    path.write_text(json.dumps({'schema':1,'entries':[{'effective_from_step':512,'save_every':512}]}))
    learner=SaveSchedule.from_env(tmp_path,env={'MESH_SAVE_EVERY':'0','MESH_FLEET_CHECKPOINT':'0'},log=lambda line:None)
    assert not learner.enabled and not learner.poll(1)
    assert not learner.is_save_step(512)
    learner.set_role(is_owner=True)
    assert learner.poll(2) and learner.is_save_step(512)
    learner.set_role(is_owner=False)
    assert not learner.is_save_step(512)


def test_runtime_controls_request_enables_single_save_from_owner_default_zero(tmp_path):
    from mesh.runtime.runtime_controls_trainer import schedule_checkpoint_request
    owner=SaveSchedule.from_env(tmp_path,env={'MESH_SAVE_EVERY':'0','MESH_FLEET_CHECKPOINT':'1'},log=lambda line:None)
    assert schedule_checkpoint_request(2048,save_schedule=owner,completed=1,log=lambda line:None)=='scheduled'
    assert owner.poll(1) and owner.is_save_step(2048)
    assert owner.next_save_step(2048) is None
