import pytest
from mesh.data.completed_tokens import CompletedTokens
from mesh.data.shard_authority import GrantAuthority


def authority(tmp_path):
    return GrantAuthority(state_path=tmp_path / 'state.json', n_samples=3200, shard_samples=16, seq_len=32)


def test_completed_counters_skip_mask_and_retry_across_restart(tmp_path):
    counts = CompletedTokens()
    counts.add(100, 70)
    counts.add(50, 40, accepted=False)
    assert counts.payload() == dict(input=100, unmasked=70, abandoned=50)
    auth = authority(tmp_path)
    auth.grant(0, 0, n_samples=3200, shard_samples=16)
    before = auth.status()['served_tokens']
    assert auth.record_completed_tokens(0, 1, 0, counts.payload()) == counts.payload()
    auth.record_completed_tokens(0, 1, 0, counts.payload())  # retry, no double counting
    assert auth.status()['served_tokens'] == before
    restored = authority(tmp_path)
    assert restored.status()['completed_tokens'] == counts.payload()
    restored.record_completed_tokens(0, 1, 1, dict(input=90, unmasked=80, abandoned=10))
    assert restored.status()['completed_tokens'] == dict(input=190, unmasked=150, abandoned=60)
    restored.record_completed_tokens(0, 2, 0, dict(input=10, unmasked=8, abandoned=0))
    assert restored.status()['completed_tokens']['input'] == 200
    with pytest.raises(ValueError):
        restored.record_completed_tokens(0, 2, 0, dict(input=1, unmasked=2, abandoned=0))


def test_progress_persistence_failure_does_not_publish_volatile_totals(tmp_path, monkeypatch):
    auth = authority(tmp_path)
    def fail(*args, **kwargs):
        raise OSError('disk failed')
    monkeypatch.setattr(auth, '_append_record', fail)
    with pytest.raises(OSError):
        auth.record_completed_tokens(0, 1, 0, dict(input=10, unmasked=8, abandoned=0))
    assert auth.status()['completed_tokens'] == dict(input=0, unmasked=0, abandoned=0)



def test_sampler_counters_ride_on_the_consuming_grant_request(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_DATA_INCARNATION", "1")
    from mesh.data.dynamic_shards import DynamicShardSampler
    from mesh.data.shard_authority import serve_authority
    auth = authority(tmp_path)
    server = serve_authority(auth, host='127.0.0.1', port=0)
    try:
        sampler = DynamicShardSampler(assign_urls=[f'http://127.0.0.1:{server.server_address[1]}'],
            box_id=0, n_tokens=3200*32+1, seq_len=32, base_seed=7,
            ranks_per_box=2, calls_per_window=4, batch_size=2)
        assert not hasattr(sampler, 'flush_completed_tokens')  # no separate RPC exists
        sampler._grant(0)                                       # a grant without counters carries none
        assert auth.status()['completed_tokens'] == dict(input=0, unmasked=0, abandoned=0)
        sampler.record_completed_tokens(128, 90, rank=1)
        assert sampler._fetch_grant(1, observe=False)           # the prefetch worker's request carries nothing
        assert auth.status()['completed_tokens'] == dict(input=0, unmasked=0, abandoned=0)
        assert sampler._grant(1)                                # the consuming request delivers cumulative totals
        assert sampler.completed_tokens_delivered
        assert auth.status()['completed_tokens'] == dict(input=128, unmasked=90, abandoned=0)
        sampler.record_completed_tokens(10, 5, rank=1)
        sampler._grant(2); sampler._grant(2)                    # cached replay: no double counting
        assert auth.status()['completed_tokens'] == dict(input=138, unmasked=95, abandoned=0)
        # Same-incarnation restart: a new process (new report epoch) starts from zero and its work ADDS.
        restarted = DynamicShardSampler(assign_urls=[f'http://127.0.0.1:{server.server_address[1]}'],
            box_id=0, n_tokens=3200*32+1, seq_len=32, base_seed=7,
            ranks_per_box=2, calls_per_window=4, batch_size=2)
        restarted.record_completed_tokens(20, 15, rank=1)
        restarted._grant(3)
        assert auth.status()['completed_tokens'] == dict(input=158, unmasked=110, abandoned=0)
        restarted.record_completed_tokens(1, 1, rank=1); restarted._grant(4)
        assert auth.status()['completed_tokens'] == dict(input=159, unmasked=111, abandoned=0)
    finally:
        server.shutdown(); server.server_close()
