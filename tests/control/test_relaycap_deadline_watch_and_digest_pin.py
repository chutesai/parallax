"""Failing-first tests for REVIEW_relaycap.md fixes, relay_capacity promotion,
template.join_transport promotion, and the 1,000-learner production scale profile.

Covers:
1. store_deadline_watch (mesh/control/deadline_watch.py): liveness monitor detects a stalled
   callback/watch thread past stall_threshold_s and spawns a replacement watch thread so other
   deadlines still fire promptly instead of waiting behind the stalled thread.
2. native_encoder digest pin:
   - Production policy REFUSES relay_tier_policy.relay_capacity.native_encoder=true without
     native_encoder_sha256.
   - relay_capacity._install_native_encoder fails closed on missing digest when require_digest=True,
     on mismatched SHA-256, and on symlinked .so.
   - ops/launch/fine3/fleet/release.py packages wire_math (libmesh_wire_math_sealed.so) with its
     SHA-256 in release.json, and ops/launch/fine3/fleet/bootstrap.py verifies and installs it.
3. Policy promotions:
   - relay_tier_policy.relay_capacity and sub-keys are ALLOWED (10/10 seeds passed at 1,024 on
     sealed layout at 8cbd3b2c5; 1,536 on 12 relays failed twice).
   - template.join_transport is ALLOWED (an internal lane Spark cold join received 15.73 GB < 20 GB).
4. 1,000-learner production scale profile:
   - scale_profile.PRODUCTION_1K_PROFILE == "scale_1k_v2_w2_hs_qh_pm_rd_c7".
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pytest


def test_store_deadline_watch_liveness_monitor_recovers_from_stalled_callback():
    """A single stalled callback (350 ms) must NOT delay other deadlines by 350 ms: the liveness
    monitor detects the stall past stall_threshold_s and spawns a replacement watch thread."""
    from mesh.control.deadline_watch import DeadlineWatch

    watch = DeadlineWatch(name="test-liveness-watch", stall_threshold_s=0.04, monitor_poll_s=0.01)
    stall_entered = threading.Event()
    release_stall = threading.Event()
    other_fired_at: list[float] = []
    late_armed_fired_at: list[float] = []

    def stalled_cb():
        stall_entered.set()
        release_stall.wait(timeout=1.0)

    t0 = time.monotonic()
    t_stall = watch.timer(0.01, stalled_cb)
    t_other = watch.timer(0.03, lambda: other_fired_at.append(time.monotonic() - t0))
    t_stall.start()
    t_other.start()

    assert stall_entered.wait(timeout=1.0), "stalled callback did not start"

    # Arm another 15 ms deadline WHILE the first thread is stalled
    t_arm = time.monotonic()
    t_new = watch.timer(0.015, lambda: late_armed_fired_at.append(time.monotonic() - t_arm))
    t_new.start()

    # Wait up to 220 ms (well below the 1000 ms stall): BOTH other deadlines MUST fire!
    deadline = time.monotonic() + 0.22
    while time.monotonic() < deadline and (not other_fired_at or not late_armed_fired_at):
        time.sleep(0.005)

    release_stall.set()

    assert other_fired_at, "existing 30 ms deadline stayed stuck behind stalled watch thread"
    assert late_armed_fired_at, "newly armed 15 ms deadline stayed stuck behind stalled watch thread"
    assert other_fired_at[0] < 0.22, f"existing deadline too late: {other_fired_at[0]:.3f}s"
    assert late_armed_fired_at[0] < 0.22, f"newly armed deadline too late: {late_armed_fired_at[0]:.3f}s"
    assert getattr(watch, "stall_recoveries", 0) >= 1, "expected stall_recoveries >= 1"


def test_native_encoder_requires_digest_pin_in_production_and_refuses_symlinks(tmp_path, monkeypatch):
    """Production policy MUST refuse native_encoder=true without native_encoder_sha256, and
    _install_native_encoder MUST refuse symlinks and missing/mismatched digests."""
    from mesh.control import production_policy as PP, relay_capacity as RC
    from mesh.wire import cbor

    # 1. Production policy rejects native_encoder=true without native_encoder_sha256
    ro_missing_pin = {
        "run_id": "a" * 32,
        "relay_tier_policy": {
            "v": 1,
            "relay_capacity": {"v": 1, "native_encoder": True},
        },
    }
    with pytest.raises(SystemExit) as excinfo:
        PP.enforce_relay_capacity_production_rules(ro_missing_pin, where="finalize", as_system_exit=True)
    assert "native_encoder_sha256" in str(excinfo.value)

    # With a 64-hex digest pin, the production rule accepts it
    ro_with_pin = {
        "run_id": "a" * 32,
        "relay_tier_policy": {
            "v": 1,
            "relay_capacity": {"v": 1, "native_encoder": True, "native_encoder_sha256": "a" * 64},
        },
    }
    PP.enforce_relay_capacity_production_rules(ro_with_pin, where="finalize", as_system_exit=True)

    # 2. _install_native_encoder refuses missing digest when require_digest=True
    real_so = tmp_path / "real.so"
    real_so.write_bytes(b"fake-so-bytes")
    link_so = tmp_path / "libmesh_wire_math_sealed.so"
    link_so.symlink_to(real_so)
    monkeypatch.setattr(cbor, "_native_container_encode", None)
    monkeypatch.setattr(RC, "library_path", lambda: link_so)

    # Refuses missing digest in production mode
    assert RC._install_native_encoder({"v": 1, "native_encoder": True}, require_digest=True) == "pure"
    # Refuses symlink even with matching SHA-256
    good_sha = hashlib.sha256(b"fake-so-bytes").hexdigest()
    assert RC._install_native_encoder(
        {"v": 1, "native_encoder": True, "native_encoder_sha256": good_sha}, require_digest=True
    ) == "pure"


def test_release_and_bootstrap_ship_and_verify_wire_math_binary(tmp_path):
    """Fleet release packages wire_math with SHA-256 and bootstrap verifies & installs it."""
    from ops.launch.fine3.fleet import bootstrap as BS, plan as PL, release as REL

    assert "wire_math" in REL.BINARY_NAMES
    repo = Path(__file__).resolve().parents[2]
    fake_pxp2p = tmp_path / "pxp2p"
    fake_etcd = tmp_path / "etcd"
    fake_wm = tmp_path / "libmesh_wire_math_sealed.so"
    fake_pxp2p.write_bytes(b"pxp2p-bin")
    fake_etcd.write_bytes(b"etcd-bin")
    fake_wm.write_bytes(b"wire-math-so-payload")
    want_sha = hashlib.sha256(b"wire-math-so-payload").hexdigest()

    rel_dir = tmp_path / "rel"
    rel = REL.build_release(
        repo,
        rel_dir,
        binaries={"x86_64": {"pxp2p": fake_pxp2p, "etcd": fake_etcd, "wire_math": fake_wm}},
        include_paths=("mesh/wire/_cbor_native.py",),
    )
    assert rel["binaries"]["x86_64"]["wire_math"]["sha256"] == want_sha
    loaded = REL.load_release(rel_dir)
    assert loaded["binaries"]["x86_64"]["wire_math"]["sha256"] == want_sha

    # Bootstrap script checks and installs WIRE_MATH_SHA into $REL_DIR/mesh/wire/libmesh_wire_math_sealed.so
    inv_path = repo / "ops/launch/fine3/fleet/inventories/pilot_four_hosts.json"
    inv = PL.load_inventory(inv_path)
    plan = PL.build_plan(inv)
    host = next(iter(plan["hosts"]))
    script = BS.render_bootstrap(plan, host, rel)
    assert f"WIRE_MATH_SHA={want_sha}" in script or f"WIRE_MATH_SHA='{want_sha}'" in script
    assert "libmesh_wire_math_sealed.so" in script


def test_relay_capacity_and_join_transport_are_allowed_and_1k_production_profile_is_set():
    """Verify policy class promotions and 1,000-learner production scale profile."""
    from mesh.control import production_policy as PP, scale_profile as SP

    for key in (
        "relay_tier_policy.relay_capacity",
        "relay_capacity.native_encoder",
        "relay_capacity.native_encoder_sha256",
        "relay_capacity.store_deadline_watch",
        "relay_capacity.forward_close_grace_ms",
        "relay_capacity.shard_follower_poll_ms",
        "relay_capacity.shard_leader_tick_ms",
        "relay_capacity.mirror_pull_min_ms",
        "relay_capacity.switch_interval_us",
        "relay_capacity.worker_health_probe_ms",
        "template.join_transport",
    ):
        row = PP.classify_key(key)
        assert row.policy_class == PP.PolicyClass.ALLOWED, f"{key} is {row.policy_class}, expected ALLOWED"

    assert SP.PRODUCTION_1K_PROFILE == "scale_1k_v2_w2_hs_qh_pm_rd_c7"
    prof = SP.build_scale_profile(SP.PRODUCTION_1K_PROFILE, expected_learners=1024)
    assert prof["profile"] == "scale_1k_v2_w2_hs_qh_pm_rd_c7"
    assert prof["relay_tier_policy"]["relay_capacity"]["store_deadline_watch"] is True
    assert prof["relay_tier_policy"]["relay_capacity"]["native_encoder"] is True
