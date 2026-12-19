from dataclasses import replace

from mesh.runtime.trunk_syncer.syncer import restore_state
from tests.runtime import test_trunk_syncer_s1a as h


def offer(s, node, *, fragment=0, nominal=40, sequence=24):
    version, digest = s.head(fragment)
    env, packets = h.make_env(node, version, digest, fragment_id=fragment,
                             offer_id=f'o{node}-{fragment}-{version}-{nominal}-{sequence}')
    return replace(env, nominal_tokens_per_step=nominal, nominal_sequence=sequence), packets


def test_declaration_pins_open_mass_rejects_forks_and_survives_restore(tmp_path):
    lc = h.loop_cfg(declare_nominal=True)
    s, t, clock, cfg = h.build(fragments=(0, 1), lc=lc, state_dir=str(tmp_path))
    s.start()
    initial = dict(s._round_w_full)
    assert s.intake(*offer(s, 1)) == 'admitted'
    assert s.throughput[1].nominal_tokens_per_step == 40
    assert s._round_w_full == initial
    assert s.intake(*offer(s, 1, fragment=1, nominal=50)) == 'nominal_capacity_fork'
    assert s.intake(*offer(s, 1, fragment=1, nominal=50, sequence=25)) == 'admitted'
    # Checkpoint the declarations at a committed boundary. Open offers are
    # deliberately excluded from checkpoints and must not be silently lost.
    for fragment in (0, 1):
        for node in (2, 3):
            assert s.intake(*offer(s, node, fragment=fragment)) == 'admitted'
    records = s.tick()
    assert len(records) == 2 and all(r.kind == 'UPDATE' for r in records)
    s.checkpoint_now(0)
    restored = restore_state(*t.checkpoints[-1])
    resumed, _, _, _ = h.build(states={0: restored}, lc=lc, cfg=cfg, clock=clock)
    assert resumed.throughput[1].nominal_tokens_per_step == 50
    assert resumed._nominal_declarations[1] == (1, 25)
    s.update_roster({n: m for n, m in s.roster.items() if n != 1}, replace=True)
    assert 1 not in s._nominal_declarations
    s.checkpoint_now(0)  # no removed-node lookup in metadata


def test_out_of_order_fragment_declaration_cannot_restore_old_accumulation():
    s, _, _, _ = h.build(fragments=(0, 1), lc=h.loop_cfg(declare_nominal=True))
    s.start()
    assert s.intake(*offer(s, 1, sequence=25, nominal=60)) == 'admitted'
    assert s.intake(*offer(s, 1, fragment=1, sequence=24, nominal=40)) == 'admitted'
    assert s.throughput[1].nominal_tokens_per_step == 60
