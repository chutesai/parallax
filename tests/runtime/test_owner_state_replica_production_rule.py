"""Owner state replication in a production run: ALLOWED, with the rule of design ruling (item G).

The three keys of the expert profile's env block may be sealed by a production run, and only as the design
of record: ONE standby a slot (``MESH_EVL_OWNER_HOST_REPLICA`` = ``1``) and journal records only on the wire
(``MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY`` = ``0``, sealed in so many words: absent means a checkpoint file
with every fold, 229 MB a fold to a standby at the launch shape).  Every other sealing is refused at finalize
BY THE KEY'S NAME.  Before this rule the keys were proof-only: a production run that sealed them was refused
whatever their values, and one that sealed ``MESH_EVL_OWNER_HOST_REPLICA=0`` passed the policy and every owner
host then refused to start (the host's own reading takes 1 or 2 and nothing else).
"""
from __future__ import annotations

import pytest

from mesh.control import production_policy as PP

K = "MESH_EVL_OWNER_HOST_REPLICA"
ACK = "MESH_EVL_OWNER_HOST_REPLICA_ACK_S"
EVERY = "MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY"


def _check(env: dict) -> None:
    PP._check_expert_lane_env(env, production=True, as_system_exit=False)


def _refused(env: dict) -> str:
    with pytest.raises(PP.ProductionPolicyError) as exc:
        _check(env)
    return str(exc.value)


def test_the_three_keys_are_allowed_rows():
    for key in (K, ACK, EVERY):
        assert PP.POLICY_TABLE[f"expert_lane_env.{key}"].policy_class == PP.PolicyClass.ALLOWED, key


def test_one_standby_and_journal_only_is_accepted():
    _check({K: "1", EVERY: "0"})
    _check({K: "1", EVERY: "0", ACK: "5"})
    _check({})                                           # nothing sealed: as before, no replication


@pytest.mark.parametrize("standbys", ["2", "3", "0", "true", "1.0", " "])
def test_any_other_number_of_standbys_is_refused_by_name(standbys):
    msg = _refused({K: standbys, EVERY: "0"})
    assert K in msg and "one standby" in msg, msg


@pytest.mark.parametrize("env", [
    {K: "1"},                                            # cadence not sealed: the host's default is 1
    {K: "1", EVERY: "1"},
    {K: "1", EVERY: "4"},
    {K: "1", EVERY: ""},
    {K: "1", EVERY: "00"},
])
def test_a_checkpoint_cadence_other_than_zero_is_refused_by_name(env):
    msg = _refused(env)
    assert EVERY in msg and "must be sealed as 0" in msg, msg


@pytest.mark.parametrize("env", [{EVERY: "0"}, {ACK: "5"}, {ACK: "5", EVERY: "0"}])
def test_a_dependent_key_without_the_main_key_is_refused_by_name(env):
    msg = _refused(env)
    assert K in msg and "needs" in msg, msg


@pytest.mark.parametrize("ack", ["0", "0.1", "121", "nan", "inf", "five", "-1", "1e1"])
def test_the_wait_for_a_standby_is_a_plain_number_of_seconds_in_the_hosts_range(ack):
    msg = _refused({K: "1", EVERY: "0", ACK: ack})
    assert ACK in msg, msg


def test_what_the_policy_accepts_the_host_accepts():
    from mesh.runtime import expert_owner_host_replica as R

    pol = R.sealed_replica_policy({K: "1", EVERY: "0", ACK: "0.2"})
    assert pol is not None and pol.standbys == 1 and pol.ckpt_every == 0 and pol.ack_s == 0.2
