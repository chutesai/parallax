"""Planned production argv is sealed, distinct, and not spawned."""

import hashlib
import typing
from types import MappingProxyType

import pytest

from ops.qual.dyn_netqual.bundle import namespace_plan
from ops.qual.dyn_netqual.commands import build_commands, native_accepts_bootstrap_source
from ops.qual.dyn_netqual.provenance import REPO
from ops.qual.dyn_netqual.topology import cleanup_sequence, example_topology, validate
from ops.qual.relay_authority import open_lab
from mesh.identity.admission_policy import AdmissionSettings, BucketSpec
from mesh.node_supervisor.__main__ import parse_args
from mesh.node_supervisor.seams import parse_bootstrap
from mesh.runtime.backbone.dyn_handlers.ratelimit import RateLimiter, RateLimitDecision
from mesh.wire.status import DynStatus as D


def _lab():
    return open_lab(hashlib.sha256(b"grscanner-lab").digest())


def _plan():
    authority, binding = _lab()
    document = validate(example_topology(), authority, run_binding=binding)
    return document, build_commands(document, REPO, authority, run_binding=binding)


def test_commands_without_a_closure_are_source_only():
    from ops.qual.dyn_netqual.errors import PlanRejection
    from ops.qual.relay_authority import sealed_lab_projection

    document = example_topology()
    binding = {"run_genesis_id": "11" * 16, "run_id": "22" * 16, "lineage_id": "33" * 16}
    with pytest.raises(PlanRejection, match="relay authority source-only") as missing:
        build_commands(document, REPO, None, run_binding=binding)
    assert missing.value.code == "refused"
    with pytest.raises(PlanRejection, match="relay authority source-only") as fixture:
        build_commands(document, REPO, sealed_lab_projection(), run_binding=binding)
    assert fixture.value.code == "refused"


def _argv_text(commands):
    rows = []
    for key in ("run_backbone", "node_supervisor", "participant_pxp2p", "relay_sidecar", "relay_pxp2p"):
        rows.extend(commands[key])
    return rows


def _shared_source_decisions(source_ip: str):
    """Two keys behind one transport address share the ip bucket.

    Key burst 1 and prefix length 32 keep the dimensions apart: a repeat of
    the same key on another address is limited by key, and a fresh key on
    that other address is admitted.
    """
    settings = AdmissionSettings(
        policy_name="open-ish",
        binding=MappingProxyType({
            "run_genesis_id": "11" * 32,
            "run_id": "22" * 32,
            "lineage_id": "33" * 32,
        }),
        record_cid=bytes(32),
        capacity_class="spark-gb10-128",
        ipv4_prefix=32,
        ipv6_prefix=128,
        asn_source="transport-test",
        buckets=MappingProxyType({
            "key": BucketSpec(rate_per_s=1, burst=1, max_buckets=8),
            "ip_prefix": BucketSpec(rate_per_s=1, burst=1, max_buckets=8),
            "asn": BucketSpec(rate_per_s=8, burst=8, max_buckets=8),
        }),
        queue_bound=1,
        capacity=1,
        service_time_ms=1000,
        probation_k=1,
        probation_window_s=1,
        proven_windows=1,
        max_value_bytes=65536,
        allowed_capacity_classes=frozenset({"spark-gb10-128", "m5max-128"}),
    )
    now = {"ms": 0}
    limiter = RateLimiter(
        settings,
        clock=lambda: now["ms"],
        asn_lookup=lambda _address: "64500",
        alert=lambda _notification, _evidence: None,
        committed_head_digest=bytes(32),
    )
    key_a = bytes(range(32))
    key_b = bytes(range(32, 64))
    other = "198.51.100.10"
    return (
        limiter.check(key_a, source_ip),
        limiter.check(key_b, source_ip),
        limiter.check(key_a, other),
        limiter.check(key_b, other),
    )


def test_native_parser_accepts_one_source_and_one_cache():
    text = (REPO / "pxp2p/src/parallax_node.rs").read_text(encoding="utf-8")
    assert native_accepts_bootstrap_source(text) is True
    document, commands = _plan()
    assert commands["execute"] is False
    assert commands["sealed_paths_present"] is False
    assert commands["multisource"]["native_accepts_bootstrap_source"] is True
    assert commands["multisource"]["current_argv_omits_recipe_flags"] is False
    flags = commands["multisource"]["required_when_native_mounts"]
    assert flags[:4] == [
        "--bootstrap-source", "seal/sources.cbor",
        "--bootstrap-cache", "seal/cache.json",
    ]
    assert flags.count("--bootstrap-source") == 1
    assert flags.count("--bootstrap-cache") == 1
    assert "--bootstrap" not in flags
    assert "--rendezvous" not in flags
    for row in commands["relay_pxp2p"]:
        assert row["execute"] is False
        assert row["argv"].count("--bootstrap-source") == 1
        assert row["argv"].count("--bootstrap-cache") == 1
        assert "--bootstrap" not in row["argv"]
        assert "--rendezvous" not in row["argv"]
    for row in commands["participant_pxp2p"]:
        assert row["argv"].count("--bootstrap") == 1
        assert "--bootstrap-source" not in row["argv"]
        assert "--bootstrap-cache" not in row["argv"]
    for row in _argv_text(commands):
        assert row["execute"] is False
        assert row["argv"].count("--bootstrap-source") <= 1
        assert not ("--bootstrap" in row["argv"] and "--bootstrap-source" in row["argv"])
    assert document["nat"]["masquerade"] == "192.0.2.10"


def test_supervisor_and_backbone_use_distinct_test_endpoints(monkeypatch):
    document, commands = _plan()
    bootstrap = commands["bootstrap_multiaddr"]
    assert bootstrap.startswith("/ip4/192.0.2.21/tcp/4210/p2p/")
    assert parse_bootstrap(bootstrap) == bootstrap
    assert "127.0.0.1" not in bootstrap
    shared = commands["shared_source"]
    assert shared["transport_source"] == "192.0.2.10"
    assert shared["participants"] == ["p0", "p1"]
    assert shared["loopback_qualifies"] is False
    assert shared["identity_collapse_qualifies"] is False
    assert shared["source_is_transport_address"] is True
    assert shared["limiter"] == "mesh.runtime.backbone.dyn_handlers.ratelimit.RateLimiter.check"
    assert shared["limiter_params"] == ["node_pubkey", "source_ip"]
    assert "limiter_line" not in shared
    hints = typing.get_type_hints(RateLimiter.check)
    assert [name for name in hints if name != "return"] == ["node_pubkey", "source_ip"]
    assert hints["node_pubkey"] is bytes
    assert hints["source_ip"] is str
    assert hints["return"] is RateLimitDecision
    first, shared_key, same_key, fresh_key = _shared_source_decisions(shared["transport_source"])
    assert first.status == D.OK and first.limited_by == ()
    assert shared_key.status == D.RATE_LIMITED and shared_key.limited_by == ("ip_prefix",)
    assert same_key.status == D.RATE_LIMITED and same_key.limited_by == ("key",)
    assert fresh_key.status == D.OK and fresh_key.limited_by == ()

    monkeypatch.delenv("PARALLAX_CAPACITY_CLASS", raising=False)
    monkeypatch.delenv("PARALLAX_JOIN_TOKEN", raising=False)
    monkeypatch.setenv("PARALLAX_RANKS", "1")
    monkeypatch.setenv("PARALLAX_POLICY_VERSION", "1")
    monkeypatch.setenv("PARALLAX_STATUS_PORT", "8787")
    ports = set()
    for row in commands["node_supervisor"]:
        assert row["execution_profile"] == "cpu"
        assert row["capacity_class"] == "unset"
        assert "--token" not in row["argv"]
        assert "--relay" not in row["argv"]
        assert "--corpus" not in row["argv"]
        config = parse_args(row["argv"][3:])
        assert config.cpu is True
        assert config.rank_count == 1
        assert config.bootstrap == bootstrap
        assert config.capacity_class is None
        assert config.token_file is not None
        ports.add(config.status_port)
    assert ports == {8787, 8788}
    listens = {row["public_listen"] for row in commands["relay_pxp2p"]}
    assert listens == {"192.0.2.21:4210", "192.0.2.22:4210", "192.0.2.23:4210"}
    for row in commands["relay_pxp2p"]:
        assert row["api_nat_evidence"] is False
        assert "127.0.0.1:0" in row["argv"]
    for row in commands["participant_pxp2p"]:
        assert row["listen"] is False
        assert row["api_nat_evidence"] is False
        assert row["root_pub_on_argv"] is False
        assert row["token_on_argv"] is False
    regions = []
    for row in commands["run_backbone"]:
        assert row["argv"][0:3] == ["python", "-m", "mesh.runtime.backbone.run_backbone"]
        regions.append(row["argv"][row["argv"].index("--region") + 1])
    assert regions == ["lab-r0", "lab-r1", "lab-r2"]
    assert "PARALLAX_CAPACITY_CLASS" in commands["env_must_not_set"]
    assert commands["child_env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_namespace_plan_is_data_and_cleanup_covers_it():
    authority, binding = _lab()
    document = validate(example_topology(), authority, run_binding=binding)
    plan = namespace_plan(document)
    assert plan["invoked"] is False
    assert plan["applies_on_this_runner"] is False
    sequence = cleanup_sequence(document)
    assert plan["cleanup"] == sequence
    named = [row["cleanup_id"] for row in plan["commands"] if row["cleanup_id"]]
    assert set(named) <= set(sequence)
    assert all(row["invoked"] is False for row in plan["commands"])
    nat = next(row["id"] for row in document["namespaces"] if row["role"] == "nat")
    nft = []
    forward = []
    for row in plan["commands"]:
        argv = row["argv"]
        assert argv[0] == "ip"
        assert "sudo" not in argv
        assert "ssh" not in argv
        if argv[:3] == ["ip", "netns", "exec"] and len(argv) > 4 and argv[4] == "nft":
            assert argv[3] == nat
            nft.append(argv[6])
        if argv[:3] == ["ip", "netns", "exec"] and argv[4:7] == ["sysctl", "-w", "net.ipv4.ip_forward=1"]:
            assert argv[3] == nat
            forward.append(row["cleanup_id"])
    assert nft == ["table", "chain", "rule"]
    assert forward == ["nat:forward:nq_t06"]
    assert plan["nft_inside_nat_namespace"] is True
    assert plan["ipv4_forward_inside_nat_namespace"] is True
    routes = [row["cleanup_id"] for row in plan["commands"] if str(row["cleanup_id"]).startswith("route:")]
    endpoints = {f"route:{row['id']}" for row in document["participants"] + document["relays"]}
    assert set(routes) == endpoints
    assert "route:nq-p0" not in routes


def test_missing_native_mount_omits_the_recipe_flags(tmp_path):
    native = tmp_path / "pxp2p" / "src" / "parallax_node.rs"
    native.parent.mkdir(parents=True)
    native.write_text("fn parse_cfg() {}\n", encoding="utf-8")
    authority, binding = _lab()
    commands = build_commands(
        validate(example_topology(), authority, run_binding=binding),
        tmp_path, authority, run_binding=binding,
    )
    assert commands["multisource"]["native_accepts_bootstrap_source"] is False
    assert commands["multisource"]["current_argv_omits_recipe_flags"] is True
    for row in commands["relay_pxp2p"]:
        assert "--bootstrap-source" not in row["argv"]
    mounted = tmp_path / "mounted"
    landed = mounted / "pxp2p" / "src" / "parallax_node.rs"
    landed.parent.mkdir(parents=True)
    landed.write_text('"--bootstrap-source"\n"--bootstrap-cache"\n', encoding="utf-8")
    present = build_commands(
        validate(example_topology(), authority, run_binding=binding),
        mounted, authority, run_binding=binding,
    )
    assert present["multisource"]["native_accepts_bootstrap_source"] is True
    assert present["relay_pxp2p"][0]["argv"].count("--bootstrap-source") == 1
