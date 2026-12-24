"""Signed RunObject v2 documents for cpu/sim and production execution profiles.

cpu and sim are execution profiles on the two frozen capacity classes. The
shape CID is the trainer ``_fleet_cpu_seal`` document. The authorizing recipe
is the signed three-step CPU recipe whose base_recipe_cid is that trainer
document; ``cpu_seal`` itself stays at two steps. Native image and package
digests stay unbound until linuxpkg/macpkg supply real 32-byte outputs.
Numeric admission, sybil, rollout, aggregation, async, lead-token, and class
measurements are sim placeholders and are marked needs-seal. This module does
not sign with a production root and does not import the trainer.
"""
from __future__ import annotations

import time
from pathlib import Path

from mesh.control import genesis as G
from mesh.control import schema as S
from mesh.control.heads import validate_dependency_availability, validate_read_dependencies
from mesh.control.registry import CLUSTER_MAP
from mesh.control import txn as T
from mesh.control.txn import Refuse as TxnRefuse
from mesh.data.grants import genesis_rows as grant_genesis_rows
from mesh.discovery.bootstrap import (
    DOC_LIFETIME_MS,
    SOURCE_RECORD,
    _PIN,
    accept_source_signature,
    pinned,
    prepare_source_signing,
)
from mesh.identity.certificates import CRL, TrustStore
from mesh.identity.keys import guard_fixture_key
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError

from .layout import (
    CPU_ADAPTER_RANK,
    CPU_GEOMETRY,
    CPU_SEQ_LEN,
    FROZEN_SEQ_LEN,
    FROZEN_SHAPE,
    FROZEN_TOKENIZER,
    PRODUCTION_CLASSES,
    ArtifactError,
)
from .policy import (
    FROZEN_ADAPTER_RANK,
    FROZEN_VOCAB_PADDED,
    INVENTED_CLASS_QUALIFIER,
    SPARK_DENSE_RECIPE_ID,
    SPARK_FLEX_RECIPE_ID,
)

PEER_LIFETIME_MS = 600_000
# Sim placeholders. Not hardware qualification and not a production seal.
LEAD_TOKENS = 1_000_000


def _scaled_lead_tokens(spec: dict) -> tuple[int, int, int]:
    """Scale fleet/young lead token caps with max_nodes for open_admission runs.

    Derived strictly from the sealed spec (never from environment variables, so two
    hosts sealing the same spec always produce identical signed RunObject bytes).
    Legacy (non-open-admission) specs keep ``LEAD_TOKENS`` unchanged.
    """
    if not spec.get("open_admission"):
        return LEAD_TOKENS, LEAD_TOKENS, LEAD_TOKENS
    max_nodes = max(1, int(spec.get("max_nodes", 1)))
    fleet = int(spec.get("lead_fleet_tokens") or max(LEAD_TOKENS, max_nodes * 2 * 262_144))
    young = int(spec.get("lead_young_tokens") or max(LEAD_TOKENS, max_nodes * 262_144))
    young_inc = int(spec.get("lead_young_inc_tokens") or max(LEAD_TOKENS, 262_144 * 4))
    return fleet, young, young_inc
NEEDS_SEAL = (
    "capability-measurements",
    "owner-eligibility",
    "admission-budgets",
    "aggregation-policy",
    "async-policy",
    "sybil-policy",
    "rollout",
    "lead-token-budgets",
    "native-package-digest",
    "production-recipe",
)
PREPARED_V2_FILES = (
    "capability-limits.cbor",
    "cluster-map.cbor",
    "admission-policy.cbor",
    "model-shape.cbor",
    "training-recipe.cbor",
    "unbound-evidence.cbor",
)
V2_FILES = PREPARED_V2_FILES + (
    "bootstrap-source.cbor",
    "crl.cbor",
    "policy-copy.cbor",
    "dependency-closure.cbor",
)
def is_v2_spec(spec: dict) -> bool:
    classes = set(spec.get("allowed_capacity_classes") or [])
    return (
        spec.get("profile") == "production"
        and spec.get("rank_count") == 1
        and classes == set(PRODUCTION_CLASSES)
    )


def is_hwfirst_spec(spec: dict) -> bool:
    return is_v2_spec(spec) and spec.get("hwfirst") is True and spec.get("execution_profile") == "production"


def cpu_seal(*, hidden=8) -> tuple[dict, dict, bytes, bytes]:
    """Original CPU seal or its width-2 qualification shape, with distinct shape CIDs."""
    shape = S.cpu_model_shape(hidden)
    recipe = dict(
        v=1,
        optimizer="AdamW",
        lr_ppm=1000,
        weight_decay_ppm=10000,
        steps=2,
        batch_rows=1,
        seed=17,
        dtype="float32",
        tied=True,
        beta1_ppm=900000,
        beta2_ppm=999000,
        eps_nano=10,
        amsgrad=False,
        foreach=False,
        fused=False,
    )
    return shape, recipe, ids.cid(cbor.encode(shape)), ids.cid(cbor.encode(recipe))


def _cpu_model(shape: dict, shape_cid: bytes, recipe_cid: bytes) -> dict:
    return dict(
        v=1,
        shape_id=shape["shape_id"],
        tokenizer_id=FROZEN_TOKENIZER,
        sequence_length=shape["sequence_length"],
        adapter_rank=CPU_ADAPTER_RANK,
        shape_cid=shape_cid,
        recipe_cid=recipe_cid,
    )


_OPTIMIZER_FIELDS = (
    "optimizer",
    "lr_ppm",
    "weight_decay_ppm",
    "beta1_ppm",
    "beta2_ppm",
    "eps_nano",
    "amsgrad",
    "foreach",
    "fused",
)


def trainer_component_cids(shape: dict, recipe: dict, shape_cid: bytes) -> dict:
    """CIDs of trainer-seal slices. No optimizer, tensor, or production shape is created."""
    optimizer = {key: recipe[key] for key in _OPTIMIZER_FIELDS}
    codec = {"dtype": recipe["dtype"], "tied": recipe["tied"]}
    sync = {"batch_rows": recipe["batch_rows"], "seed": recipe["seed"]}
    initial = {
        "v": 1,
        "kind": "trainer-seeded-embedding",
        "seed": recipe["seed"],
        "dtype": recipe["dtype"],
        "shape_cid": shape_cid,
    }
    return {
        "shape_cid": shape_cid,
        "base_recipe_cid": ids.cid(cbor.encode(recipe)),
        "optimizer_cid": ids.cid(cbor.encode(optimizer)),
        "codec_cid": ids.cid(cbor.encode(codec)),
        "sync_cid": ids.cid(cbor.encode(sync)),
        "initial_state_cid": ids.cid(cbor.encode(initial)),
        "steps": 3,
        "sequence_length": shape["sequence_length"],
        "seed": recipe["seed"],
    }


def require_trainer_seal(document: dict) -> None:
    """Refuse a two-step CID or any component CID that is not the trainer seal."""
    try:
        width = S.cpu_model_width(document.get('shape_cid'))
    except DynError as exc:
        raise ArtifactError("cpu recipe shape_cid is not the trainer seal") from exc
    shape, recipe, shape_cid, _base = cpu_seal(hidden=width)
    expected = trainer_component_cids(shape, recipe, shape_cid)
    if document.get('v') == 3:
        S.CPU_SAFE_POINT_RECIPE.validate(document)
        expected.update(steps=4, lifetime_input_tokens=32)
    for key, want in expected.items():
        if document.get(key) != want:
            raise ArtifactError(f"cpu recipe {key} is not the trainer seal")


def cpu_three_step_recipe(binding: dict, execution_profile: str, *, hidden=8) -> tuple[dict, bytes]:
    """Signed CPU_THREE_STEP_RECIPE bound to this run and the trainer seal CIDs."""
    if execution_profile not in ("cpu", "sim"):
        raise ArtifactError("three-step CPU recipe is only a cpu or sim execution profile")
    shape, recipe, shape_cid, _base = cpu_seal(hidden=hidden)
    value = {
        "v": 2,
        **S.binding_of(binding),
        "execution_profile": execution_profile,
        **trainer_component_cids(shape, recipe, shape_cid),
    }
    try:
        raw = S.CPU_THREE_STEP_RECIPE.encode(value)
    except DynError as exc:
        _raise(exc)
    return value, raw


def cpu_safe_point_recipe(binding: dict, execution_profile: str, *, hidden=8) -> tuple[dict, bytes]:
    document, _ = cpu_three_step_recipe(binding, execution_profile, hidden=hidden)
    document.update(v=3, steps=4, lifetime_input_tokens=32)
    return document, S.CPU_SAFE_POINT_RECIPE.encode(document)


def _cpu_geometry(run_object: dict) -> bool:
    geometry = run_object.get("geometry")
    if not isinstance(geometry, dict):
        return False
    keys = ("layers", "experts", "B", "slots")
    return tuple(geometry.get(key) for key in keys) == tuple(CPU_GEOMETRY[key] for key in keys)


def _unbound(kind: str, **extra) -> bytes:
    body = {"v": 1, "status": "UNBOUND", "kind": kind, **extra}
    return cbor.encode(body)


def _raise(exc: BaseException) -> None:
    status = getattr(exc, "status", None)
    if status is not None and not isinstance(status, str):
        status = getattr(status, "name", None)
    raise ArtifactError(str(exc), status=status) from exc


def _cluster_id(spec: dict) -> int:
    raw = spec.get("etcd_cluster_id")
    try:
        value = int(raw, 16)
    except (TypeError, ValueError) as exc:
        raise ArtifactError("v2 etcd_cluster_id must be a positive hex cluster id") from exc
    if type(value) is not int or value <= 0:
        raise ArtifactError("v2 etcd_cluster_id must be a positive hex cluster id")
    return value


def _policies() -> dict:
    """Schema-valid sim numbers. Each name is listed in NEEDS_SEAL."""
    return dict(
        m_min=1,
        sybil_policy=dict(
            vouch_max_record_bytes=16384,
            vouch_max_lifetime_ms=2592000000,
            puzzle_cost_bits=0,
            puzzle_max_record_bytes=4096,
            puzzle_challenge_ttl_ms=1000,
            bucket_capacity=20,
            bucket_per_operator=2,
            bucket_per_ipv4_prefix=2,
            bucket_per_ipv6_prefix=2,
        ),
        rollout=dict(
            canary_count=2,
            small_fleet_threshold=20,
            small_fleet_canary_count=1,
            health_window_tokens=1000000,
            max_inflight_ppm=100000,
            wave_min=1,
            protocol_version=1,
            protocol_span=0,
        ),
        aggregation_policy=dict(
            v=1,
            clip_ratio_ppm=1500000,
            norm_ratio_ppm=6000000,
            stale_ratio_ppm=2000000,
            cosine_floor_ppm=100000,
            reputation_decay_ppm=500000,
            malicious_fraction_ppm=100000,
            false_ejection_ceiling_ppm=0,
        ),
        async_policy=dict(
            v=1,
            staleness_bound_rounds=1,
            weight_denominator=2,
            weight_numerators=[2, 1],
            async_fraction_cap_num=1,
            async_fraction_cap_den=2,
            max_record_bytes=4096,
        ),
    )


def admission_asn_body(spec, operator_certificate):
    """Prepare operator metadata; no key material enters the ceremony spec."""
    config = spec['admission_source']
    if (type(config) is not dict or set(config) != {'prefixes', 'prefix_bound', 'cache_bound',
            'rate_per_s', 'burst', 'max_buckets', 'queue_bound', 'capacity', 'service_time_ms'}):
        raise ArtifactError('admission source fields differ')
    try:
        return S.ADMISSION_ASN.validate(dict(v=1, **S.binding_of(spec),
            operator_id=spec['operator_id'], operator_certificate_cid=ids.cid(operator_certificate),
            not_before_unix_ms=spec['cert_not_before_unix_ms'],
            expiry_unix_ms=spec['cert_not_after_unix_ms'], prefix_bound=config['prefix_bound'],
            cache_bound=config['cache_bound'], prefixes=config['prefixes']))
    except DynError as exc:
        _raise(exc)


def _admission(spec: dict, evidence: list[dict], *, asn_env=None, operator_certificate=None) -> bytes:
    if 'admission_source' in spec:
        if asn_env is None or operator_certificate is None:
            raise ArtifactError('operator-signed admission ASN source is pending', incomplete=True)
        op = envelope.verify('operator-cert', operator_certificate, spec['root_pubkey'])
        if op.body['subject_pubkey'] != spec['operator_pubkey'] or op.body['operator_id'] != spec['operator_id']:
            raise ArtifactError('admission operator differs from ceremony')
        verified = envelope.verify('admission-asn', asn_env, spec['operator_pubkey'])
        if verified.body_bytes != S.ADMISSION_ASN.encode(admission_asn_body(spec, operator_certificate)):
            raise ArtifactError('signed admission ASN differs from original request')
        asn = asn_env
    else:
        asn = _unbound("asn-source")
        evidence.append({"cid": ids.cid(asn), "body": asn})
    bucket = {"rate_per_s": 1, "burst": 1, "max_buckets": 1}
    body = {
        "v": 1,
        **S.binding_of(spec),
        "arm": "token-v1",
        "capacity_class": "spark-gb10-128",
        "ipv4_prefix": 32,
        "ipv6_prefix": 128,
        "asn_source": "cid:" + ids.cid(asn).hex(),
        "buckets": {"key": dict(bucket), "ip_prefix": dict(bucket), "asn": dict(bucket)},
        "queue_bound": 1,
        "capacity": 1,
        "service_time_ms": 1,
        # Product must equal RunObject.probation_windows (sealed seconds).
        "probation_k": 3,
        "probation_window_s": 600,
        "proven_windows": 1,
    }
    if 'admission_source' in spec:
        config = spec['admission_source']
        body.update(queue_bound=config['queue_bound'], capacity=config['capacity'],
            service_time_ms=config['service_time_ms'], buckets={name: {
                k: config[k] for k in ('rate_per_s', 'burst', 'max_buckets')}
                for name in ('key', 'ip_prefix', 'asn')})
    try:
        return S.ADMISSION_POLICY.encode(body)
    except DynError as exc:
        _raise(exc)


def _class_row(name: str, policy: dict, hardware_cid: bytes, benchmark_cid: bytes) -> dict:
    row = {
        "hardware_cid": hardware_cid,
        "benchmark_cid": benchmark_cid,
        "measured_tokens_per_s": policy["measured_tokens_per_s"],
        "min_vram_bytes": policy["min_vram_bytes"],
        "min_tokens_per_s": policy["min_tokens_per_s"],
        "microbatch_tokens": policy["microbatch_tokens"],
        "accumulation": policy["accumulation"],
        "block_cap_1x": 0,
        "block_cap_2x": 0,
        "grant_token_cap": policy["grant_token_cap"],
        "owner_eligible": False,
    }
    if name == "spark-gb10-128":
        row["execution_recipe_id"] = policy.get("execution_recipe_id", SPARK_FLEX_RECIPE_ID)
    invented = (
        row["measured_tokens_per_s"],
        row["min_vram_bytes"],
        row["microbatch_tokens"],
        row["accumulation"],
    )
    if invented == INVENTED_CLASS_QUALIFIER:
        raise ArtifactError(f"{name} class row uses invented cpu/sim hardware qualifiers")
    return row


def _decode_supplied(value, name: str) -> bytes | None:
    if value is None or value == "" or value == "UNBOUND":
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    if isinstance(value, str):
        text = value.strip()
        if text in ("", "UNBOUND"):
            return None
        if text.startswith("0x"):
            text = text[2:]
        try:
            return bytes.fromhex(text)
        except ValueError as exc:
            raise ArtifactError(f"{name} is not hex") from exc
    raise ArtifactError(f"{name} must be bytes or hex")


def _class_evidence_bytes(spec: dict) -> dict[str, tuple[bytes, bytes]] | None:
    """Operator-supplied hardware and benchmark bytes. Absent means a placeholder bundle."""
    raw = spec.get("class_evidence")
    if raw in (None, "", "UNBOUND", {}):
        return None
    if not isinstance(raw, dict):
        raise ArtifactError("class_evidence must be a map", incomplete=True)
    if raw.get("status") == "UNBOUND":
        return None
    found = {}
    for name in PRODUCTION_CLASSES:
        row = raw.get(name)
        if row in (None, "UNBOUND"):
            continue
        if not isinstance(row, dict) or row.get("status") == "UNBOUND":
            continue
        hardware = _decode_supplied(row.get("hardware"), f"class_evidence.{name}.hardware")
        benchmark = _decode_supplied(row.get("benchmark"), f"class_evidence.{name}.benchmark")
        if hardware is None and benchmark is None:
            continue
        if hardware is None or benchmark is None:
            raise ArtifactError(
                f"class_evidence.{name} needs both hardware and benchmark bytes",
                incomplete=True,
            )
        found[name] = (hardware, benchmark)
    if not found:
        return None
    if set(found) != set(PRODUCTION_CLASSES):
        raise ArtifactError(
            "hwfirst class evidence must cover spark-gb10-128 and m5max-128, or neither",
            incomplete=True,
        )
    return found


def _package_cids(packages) -> set[bytes]:
    return {ids.CID_PREFIX + entry["digest"] for entry in packages}


def _agree_native(
    name: str,
    row: dict,
    hardware: bytes,
    benchmark: bytes,
    *,
    run_genesis_id: str,
    run_id: str,
    lineage_id: str,
    shape_cid: bytes,
    packages: set[bytes],
    grant_target_s: int,
    execution_profile: str,
):
    """Ingest path: parse operator bytes; do not synthesize them."""
    from mesh.node_supervisor.benchmark import parse_native_evidence

    try:
        parsed = parse_native_evidence(hardware, benchmark)
    except DynError as exc:
        _raise(exc)
    binding = parsed.binding
    if execution_profile != "production" or binding.execution_profile != "production":
        raise ArtifactError("native evidence is only a production binding")
    if binding.capacity_class != name:
        raise ArtifactError(f"{name} evidence class differs")
    if (binding.run_genesis_id, binding.run_id, binding.lineage_id, binding.shape_cid) != (
        run_genesis_id, run_id, lineage_id, shape_cid,
    ):
        raise ArtifactError(f"{name} evidence run/shape binding differs")
    if binding.package_cid not in packages:
        raise ArtifactError(f"{name} evidence package differs")
    if (row["measured_tokens_per_s"], row["microbatch_tokens"], row["accumulation"]) != (
        parsed.tokens_per_s, parsed.microbatch_tokens, parsed.accumulation,
    ):
        raise ArtifactError(f"{name} policy differs from the benchmark")
    if (
        parsed.residency.physical_memory_bytes < row["min_vram_bytes"]
        or parsed.tokens_per_s < row["min_tokens_per_s"]
    ):
        raise ArtifactError(f"{name} recorded class floor")
    if type(grant_target_s) is not int or row["grant_token_cap"] > parsed.tokens_per_s * grant_target_s:
        raise ArtifactError(f"{name} grant cap exceeds the measured target")
    if row["owner_eligible"] != (parsed.measured_owner_eligible is True) or row["owner_eligible"]:
        raise ArtifactError("owner qualification is unbound; owner_eligible stays false")
    if row["block_cap_2x"] > parsed.owner_blocks or row["block_cap_1x"] or row["block_cap_2x"]:
        raise ArtifactError("owner qualification is unbound; owner block caps stay 0")
    return parsed


def _capability(spec: dict, model: dict, evidence: list[dict], native_documents: list[dict]) -> bytes:
    shape_cid = model["shape_cid"]
    profile = spec["execution_profile"]
    if "native_capability_v4" in spec and spec["native_capability_v4"] is not None:
        from mesh.control.native_capability_policy import descriptor as _cap_v4_descriptor
        from mesh.node_supervisor.benchmark import parse_native_evidence
        v4 = spec["native_capability_v4"]
        classes = {}
        for name, row in v4["classes"].items():
            crow = dict(row)
            for k in ("hardware_cid", "benchmark_cid"):
                if isinstance(crow[k], str):
                    crow[k] = bytes.fromhex(crow[k])
            classes[name] = crow
        subjects = []
        for entry in v4["subjects"]:
            srow = dict(entry)
            crow = dict(srow["class_row"])
            for k in ("hardware_cid", "benchmark_cid"):
                if isinstance(crow[k], str):
                    crow[k] = bytes.fromhex(crow[k])
            srow["class_row"] = crow
            subjects.append(srow)
        for doc in v4.get("documents") or []:
            body = _decode_supplied(doc["body"], "native_capability_v4.documents[].body")
            cid = ids.cid(body)
            native_documents.append({
                "cid": cid,
                "body": body,
                "capacity_class": doc["capacity_class"],
                "kind": doc["kind"],
            })
        raw_table = _cap_v4_descriptor(shape_cid=shape_cid, classes=classes, subjects=subjects)
        check_run = {
            "capability_limits": ids.cid(raw_table),
            "execution_profile": profile,
            "rank_count": spec.get("rank_count", 1),
            "model": model,
            "limits": dict(spec.get("limits") or {"max_value_bytes": 262144}),
        }
        if "max_nodes" in spec:
            check_run["max_nodes"] = spec["max_nodes"]
        if "open_admission" in spec and spec["open_admission"] is not None:
            oa_c = dict(spec["open_admission"])
            if isinstance(oa_c.get("validators"), list):
                oa_c["validators"] = [
                    {
                        "validator_id": str(v["validator_id"]),
                        "pubkey": bytes.fromhex(v["pubkey"]) if isinstance(v["pubkey"], str) else bytes(v["pubkey"]),
                    }
                    for v in oa_c["validators"]
                ]
            if isinstance(oa_c.get("revocation_operator_pubkeys"), list):
                oa_c["revocation_operator_pubkeys"] = sorted(
                    bytes.fromhex(p) if isinstance(p, str) else bytes(p)
                    for p in oa_c["revocation_operator_pubkeys"]
                )
            if isinstance(oa_c.get("coordinator_pubkeys"), list):
                oa_c["coordinator_pubkeys"] = sorted(
                    bytes.fromhex(p) if isinstance(p, str) else bytes(p)
                    for p in oa_c["coordinator_pubkeys"]
                )
            check_run["open_admission"] = oa_c
        try:
            S.validate_capability_limits(raw_table, check_run)
        except DynError as exc:
            _raise(exc)
        return raw_table
    hardware = {}
    benchmark_for = {}
    native = _class_evidence_bytes(spec) if is_hwfirst_spec(spec) else None
    if native is None:
        benchmark = _unbound("benchmark")
        evidence.append({"cid": ids.cid(benchmark), "body": benchmark})
        bench_cid = ids.cid(benchmark)
        for name in PRODUCTION_CLASSES:
            raw = _unbound("hardware", capacity_class=name)
            cid = ids.cid(raw)
            evidence.append({"cid": cid, "body": raw})
            hardware[name] = cid
            benchmark_for[name] = bench_cid
    else:
        packages = _package_cids(spec["packages"])
        grant_target = spec["limits"]["grant_target_s"]
        policies = spec["class_policies"]
        for name in PRODUCTION_CLASSES:
            hw, bench = native[name]
            hw_cid, bench_cid = ids.cid(hw), ids.cid(bench)
            row = _class_row(name, policies[name], hw_cid, bench_cid)
            _agree_native(
                name, row, hw, bench,
                run_genesis_id=spec["run_genesis_id"],
                run_id=spec["run_id"],
                lineage_id=spec["lineage_id"],
                shape_cid=shape_cid,
                packages=packages,
                grant_target_s=grant_target,
                execution_profile=profile,
            )
            hardware[name] = hw_cid
            benchmark_for[name] = bench_cid
            native_documents.append({
                "cid": hw_cid, "body": hw, "capacity_class": name, "kind": "hardware",
            })
            native_documents.append({
                "cid": bench_cid, "body": bench, "capacity_class": name, "kind": "benchmark",
            })
    if is_hwfirst_spec(spec):
        policies = spec["class_policies"]
        table = {
            "v": 3,
            "execution_profile": profile,
            "shape_cid": shape_cid,
            "classes": {
                name: _class_row(name, policies[name], hardware[name], benchmark_for[name])
                for name in PRODUCTION_CLASSES
            },
        }
    else:
        policies = spec.get("class_policies") or {}
        table = {
            "v": 2,
            "execution_profile": profile,
            "shape_cid": shape_cid,
            "classes": {
                name: {
                    "hardware_cid": hardware[name],
                    "benchmark_cid": benchmark_for[name],
                    "measured_tokens_per_s": int((policies.get(name) or {}).get("measured_tokens_per_s", 16)),
                    "min_vram_bytes": int((policies.get(name) or {}).get("min_vram_bytes", 128)),
                    "min_tokens_per_s": int((policies.get(name) or {}).get("min_tokens_per_s", 1)),
                    "microbatch_tokens": int((policies.get(name) or {}).get("microbatch_tokens", 16)),
                    "accumulation": int((policies.get(name) or {}).get("accumulation", 1)),
                    "block_cap_1x": 0,
                    "block_cap_2x": 0,
                    "grant_token_cap": int((policies.get(name) or {}).get("grant_token_cap", 64)),
                    "owner_eligible": False,
                }
                for name in PRODUCTION_CLASSES
            },
        }
    try:
        S.validate_capability_limits(cbor.encode(table), {
            "capability_limits": ids.cid(cbor.encode(table)),
            "execution_profile": profile,
            "model": {"shape_cid": shape_cid},
            "limits": {"max_value_bytes": 262144},
        })
    except DynError as exc:
        _raise(exc)
    return cbor.encode(table)


def _cluster_map(spec: dict, route: list[dict]) -> tuple[bytes, dict]:
    cluster_id = _cluster_id(spec)
    endpoints = []
    for relay in spec["relays"]:
        if relay.get("voter"):
            for url in relay.get("client_urls") or []:
                endpoints.append(url)
    if not endpoints:
        raise ArtifactError("v2 cluster map needs voter client_urls")
    record = {
        "v": 1,
        "run_id": spec["run_id"],
        "generation": 1,
        "clusters": cbor.sorted_iarray(
            [{"cluster_id": cluster_id, "endpoints": cbor.sorted_set(list(endpoints))}],
            ("cluster_id",),
        ),
        "routes": cbor.sorted_iarray(
            [
                {"domain": entry["domain"], "partition": entry["partition"], "cluster_id": cluster_id}
                for entry in route
            ],
            ("domain", "partition"),
        ),
    }
    try:
        raw = CLUSTER_MAP.encode(record)
    except (DynError, cbor.CanonicalError, TxnRefuse) as exc:
        _raise(exc)
    return raw, CLUSTER_MAP.decode(raw)


def production_shape_document(spec: dict) -> dict:
    geo = spec["geometry"]
    return {
        "v": 1,
        "kind": "production-model-shape",
        "shape_id": FROZEN_SHAPE,
        "tokenizer_id": FROZEN_TOKENIZER,
        "sequence_length": FROZEN_SEQ_LEN,
        "adapter_rank": FROZEN_ADAPTER_RANK,
        "vocab_padded": FROZEN_VOCAB_PADDED,
        "d_model": 2048,
        "layers": geo["layers"],
        "experts": geo["experts"],
        "top_k": 10,
        "expert_hidden": 7168,
        "moe_latent": 2048,
        "shared_expert": 4096,
        "slots": geo["slots"],
        "B": geo["B"],
        "source": "docs/ops/dynamic_fleet/TARGET_FREEZE_2026-11-12.md",
    }


def _component_document(kind: str, digest: bytes, provenance: str | None) -> bytes:
    body = {"v": 1, "kind": kind, "digest": digest}
    if provenance is not None:
        body["provenance"] = provenance
    return cbor.encode(body)


def _identity_body(kind: str, raw) -> bytes | None:
    """CID-bound component preimage. A label such as 'main' is not an identity."""
    if raw is None or raw == "" or raw == "UNBOUND":
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if text in ("", "UNBOUND"):
            return None
        if text == "main":
            raise ArtifactError(f"recipe component {kind} label 'main' is not an identity")
        digest = _decode_supplied(text, f"recipe_components.{kind}")
        if digest is None or len(digest) != 32:
            raise ArtifactError(f"recipe component {kind} digest must be 32 bytes", incomplete=True)
        return _component_document(kind, digest, None)
    if isinstance(raw, (bytes, bytearray)):
        body = bytes(raw)
    elif isinstance(raw, dict):
        if raw.get("status") == "UNBOUND":
            return None
        if raw.get("label") == "main" or raw.get("kind") == "main" or raw.get("name") == "main":
            raise ArtifactError(f"recipe component {kind} label 'main' is not an identity")
        if raw.get("body") not in (None, "", "UNBOUND"):
            body = _decode_supplied(raw.get("body"), f"recipe_components.{kind}.body")
        else:
            digest = _decode_supplied(raw.get("digest"), f"recipe_components.{kind}.digest")
            if digest is None:
                return None
            if len(digest) != 32:
                raise ArtifactError(f"recipe component {kind} digest must be 32 bytes", incomplete=True)
            provenance = raw.get("provenance")
            if provenance is not None and not isinstance(provenance, str):
                raise ArtifactError(f"recipe component {kind} provenance must be text")
            return _component_document(kind, digest, provenance)
    else:
        raise ArtifactError(f"recipe component {kind} must be a digest or document")
    if body == b"main":
        raise ArtifactError(f"recipe component {kind} label 'main' is not an identity")
    try:
        decoded = cbor.decode(body)
    except (cbor.CanonicalError, ValueError, TypeError) as exc:
        raise ArtifactError(f"recipe component {kind} is not a CID-bound document") from exc
    if not isinstance(decoded, dict):
        raise ArtifactError(f"recipe component {kind} is not a CID-bound document")
    if decoded.get("label") == "main" or decoded.get("kind") == "main" or decoded.get("name") == "main":
        raise ArtifactError(f"recipe component {kind} label 'main' is not an identity")
    digest = decoded.get("digest")
    if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
        raise ArtifactError(f"recipe component {kind} digest must be 32 bytes", incomplete=True)
    return body


def _components_bound(recipe: dict) -> bool:
    source = recipe.get("source_digest")
    if not isinstance(source, (bytes, bytearray)) or len(source) != 32:
        return False
    for kind in ("optimizer", "codec", "sync"):
        body = recipe.get(kind + "_body")
        cid = recipe.get(kind + "_cid")
        if not isinstance(body, (bytes, bytearray)) or not isinstance(cid, (bytes, bytearray)):
            return False
        if ids.cid(bytes(body)) != bytes(cid):
            return False
        try:
            decoded = cbor.decode(bytes(body))
        except (cbor.CanonicalError, ValueError, TypeError):
            return False
        if not isinstance(decoded, dict):
            return False
        if decoded.get("label") == "main" or decoded.get("kind") == "main" or decoded.get("name") == "main":
            return False
        digest = decoded.get("digest")
        if not isinstance(digest, (bytes, bytearray)) or len(digest) != 32:
            return False
    return True


def production_recipe_document(spec: dict, shape_cid: bytes) -> dict:
    spark = (spec.get("class_policies") or {}).get("spark-gb10-128") or {}
    genesis = spec.get("genesis_model") or {}
    source = spec.get("source_digest")
    if not isinstance(source, (bytes, bytearray)) or len(source) != 32:
        raise ArtifactError("hwfirst source_digest is not a 32-byte identity", incomplete=True)
    recipe_id = spark.get("execution_recipe_id", SPARK_FLEX_RECIPE_ID)
    document = {
        "v": 1,
        "kind": "production-training-recipe",
        "execution_profile": "production",
        "shape_cid": shape_cid,
        "sequence_length": FROZEN_SEQ_LEN,
        "source_digest": bytes(source),
        "spark_execution_recipe_id": recipe_id,
        "dense_recipe_id": SPARK_DENSE_RECIPE_ID,
        "genesis_model": {
            "packed_ternary_bases_sha256": genesis["packed_ternary_bases_sha256"],
            "trunk_shared_sha256": genesis["trunk_shared_sha256"],
            "factors_anchors_sha256": genesis["factors_anchors_sha256"],
            "optimizer_rng_policy_sha256": genesis["optimizer_rng_policy_sha256"],
            "provenance": genesis["provenance"],
        },
    }
    components = spec.get("recipe_components") or {}
    if components == "UNBOUND":
        components = {}
    if not isinstance(components, dict):
        raise ArtifactError("recipe_components must be a map")
    for kind in ("optimizer", "codec", "sync"):
        body = _identity_body(kind, components.get(kind))
        if body is None:
            continue
        document[kind + "_body"] = body
        document[kind + "_cid"] = ids.cid(body)
    return document


def _model_documents(spec: dict, evidence: list[dict]) -> tuple[dict, bytes, bytes, bytes, bytes]:
    profile = spec["execution_profile"]
    hidden = spec.get("cpu_qualification_hidden", 8)
    if hidden != 8 and (profile not in ("cpu", "sim") or not spec.get("bootstrap_contributors")):
        raise ArtifactError("width-2 CPU shape requires the qualification ceremony")
    if spec.get("join_transport") and (profile in ("cpu", "sim") or is_hwfirst_spec(spec)):
        # These model documents do not carry the key: an export made with it would be refused by every learner.
        raise ArtifactError("join_transport is sealed only on the production model path with a native export")
    if profile in ("cpu", "sim"):
        shape, _recipe, shape_cid, _base = cpu_seal(hidden=hidden)
        if spec.get("geometry") != CPU_GEOMETRY:
            raise ArtifactError("cpu/sim geometry does not match the fleet CPU seal")
        if spec["corpus"]["seq_len"] != CPU_SEQ_LEN:
            raise ArtifactError("cpu/sim corpus seq_len does not match the fleet CPU seal")
        if S.cpu_lifetime_tokens(spec) == 32:
            _document, recipe_raw = cpu_safe_point_recipe(spec, profile, hidden=hidden)
        else:
            _document, recipe_raw = cpu_three_step_recipe(spec, profile, hidden=hidden)
        recipe_cid = ids.cid(recipe_raw)
        model = _cpu_model(shape, shape_cid, recipe_cid)
        return model, cbor.encode(shape), recipe_raw, shape_cid, recipe_cid
    if profile != "production":
        raise ArtifactError(f"unknown execution_profile {profile!r}")
    if is_hwfirst_spec(spec):
        shape = production_shape_document(spec)
        shape_raw = cbor.encode(shape)
        shape_cid = ids.cid(shape_raw)
        recipe = production_recipe_document(spec, shape_cid)
        recipe_raw = cbor.encode(recipe)
        cpu_shape, _cpu_recipe, _cpu_cid, _base = cpu_seal()
        if shape_raw == cbor.encode(cpu_shape) or recipe.get("kind") == "cpu-three-step-recipe":
            raise ArtifactError("hwfirst production documents must not be the fleet CPU seal")
        model = dict(
            v=1,
            shape_id=FROZEN_SHAPE,
            tokenizer_id=FROZEN_TOKENIZER,
            sequence_length=FROZEN_SEQ_LEN,
            adapter_rank=FROZEN_ADAPTER_RANK,
            shape_cid=shape_cid,
            recipe_cid=ids.cid(recipe_raw),
        )
        return model, shape_raw, recipe_raw, model["shape_cid"], model["recipe_cid"]
    opt_flag = bool(spec.get("optimized_recipe", False))
    ord_flag = bool(spec.get("ordered_reductions", False))
    shape_id = spec.get("shape", FROZEN_SHAPE) if opt_flag else FROZEN_SHAPE
    if isinstance(spec.get("state_paging"), dict) and spec["state_paging"].get("v") == 4:
        from mesh.runtime.fleet_formats.tensors import pack as _pack
        from mesh.runtime.fleet_native_recipe import bundle as _recipe_bundle
        from mesh.runtime.fleet_native_shape import descriptor as _shape_descriptor
        shape_raw = _pack(_shape_descriptor(shape_id, optimized_recipe=opt_flag))
        if spec.get("native_training_recipe_raw") is not None:
            raw_r = spec["native_training_recipe_raw"]
            recipe_raw = bytes.fromhex(raw_r) if isinstance(raw_r, str) else bytes(raw_r)
        else:
            recipe_raw = _pack(_recipe_bundle(
                spark_recipe=dict(v=1, shape_id=shape_id, optimized_recipe=opt_flag, ordered_reductions=ord_flag),
                mlx_recipe=dict(v=1, shape_id=shape_id),
            ))
    else:
        shape_raw = _unbound(
            "model-shape",
            shape_id=shape_id,
            tokenizer_id=FROZEN_TOKENIZER,
            sequence_length=FROZEN_SEQ_LEN,
            adapter_rank=32,
        )
        recipe_raw = _unbound("training-recipe", recipe_id="production-unbound")
        evidence.append({"cid": ids.cid(shape_raw), "body": shape_raw})
        evidence.append({"cid": ids.cid(recipe_raw), "body": recipe_raw})
    model = dict(
        v=1,
        shape_id=shape_id,
        tokenizer_id=FROZEN_TOKENIZER,
        sequence_length=FROZEN_SEQ_LEN,
        adapter_rank=32,
        shape_cid=ids.cid(shape_raw),
        recipe_cid=ids.cid(recipe_raw),
    )
    if opt_flag:
        model["optimized_recipe"] = True
        if ord_flag:
            model["ordered_reductions"] = True
    if spec.get("join_transport"):
        from mesh.control import schema as _schema
        model["join_transport"] = "+".join(_schema.join_transport_features(spec["join_transport"]))
    return model, shape_raw, recipe_raw, model["shape_cid"], model["recipe_cid"]


def seal_native_kernels(spec: dict, body: dict) -> None:
    """Copy a spec's ``native_kernels`` block into the run object body after the loader's validation.

    Absent or None in the spec: the body is untouched (no block is sealed).
    """
    if spec.get('native_kernels') is None:
        return
    from mesh.native._loader import validate_native_kernels_policy
    body['native_kernels'] = validate_native_kernels_policy(dict(spec['native_kernels']))


def build_run_object(spec: dict, route: list[dict], corpus_cid: bytes | None, *,
                     admission_asn_env=None, operator_certificate=None,
                     bootstrap_contributors_env=None) -> tuple[dict, dict[str, bytes]]:
    """Unsigned v2 RunObject plus the content-addressed inputs it commits to."""
    if not is_v2_spec(spec):
        raise ArtifactError("v2 RunObject requires both frozen classes and rank_count 1")
    evidence: list[dict] = []
    native_documents: list[dict] = []
    model, shape_raw, recipe_raw, shape_cid, recipe_cid = _model_documents(spec, evidence)
    profile = spec["execution_profile"]
    caps = _capability(spec, model, evidence, native_documents)
    admission = _admission(spec, evidence, asn_env=admission_asn_env, operator_certificate=operator_certificate)
    cluster_raw, _mapping = _cluster_map(spec, route)
    rcid, rdig = S.route_map_commitments(route)
    norm = spec["norm_max"]
    body = {
        "v": 2,
        "run_genesis_id": spec["run_genesis_id"],
        "run_id": spec["run_id"],
        "lineage_id": spec["lineage_id"],
        "protocol_version_min": 1,
        "protocol_version_max": 1,
        "domain_version": 1,
        "geometry": dict(spec["geometry"]),
        "packages": spec["packages"],
        "norm_max": norm if isinstance(norm, (bytes, bytearray)) else cbor.f64be(float(norm)),
        "admission_policy": "token-v1",
        "allowed_capacity_classes": cbor.sorted_set(list(PRODUCTION_CLASSES)),
        "token_issuer_kids": spec["token_issuer_kids"],
        "rank_count": 1,
        "weight_mode": "equal-node",
        "quorum_f_num": 1,
        "quorum_f_den": 2,
        "w_min": 1,
        "max_outstanding_ranges": 2,
        "young_outstanding_ranges": 1,
        "probation_windows": 1800,
        "abandon_budget_ppm": 5000,
        "lead_fleet_tokens": _scaled_lead_tokens(spec)[0],
        "lead_young_tokens": _scaled_lead_tokens(spec)[1],
        "lead_young_inc_tokens": _scaled_lead_tokens(spec)[2],
        "max_range_tokens": 64000000,
        "max_part_tokens": 1000000,
        "replay_window_keys": 256,
        "max_parts_per_range": 60,
        "archive_reserve_keys": 8,
        "retained_head_window": 64,
        "route_generation": 1,
        "route_map_cid": rcid,
        "route_map_digest": rdig,
        "owner_policy": "ss-10",
        "capability_policy": "class-caps",
        "durability_mode": "two-copy",
        "diversity_mode": "operator",
        "timing": dict(spec["timing"]),
        "limits": dict(spec["limits"]),
        "selection": {},
        "rendezvous_enabled": False,
        "failpoints": False,
        "genesis_seed": spec["genesis_seed"],
        "execution_profile": profile,
        "model": model,
        "capability_limits": ids.cid(caps),
        "rate_limits": ids.cid(admission),
        "cluster_map_cid": ids.cid(cluster_raw),
        "cluster_map_digest": ids.sha256(cluster_raw),
        **_policies(),
    }
    if corpus_cid is not None:
        body["corpus_manifest_cid"] = corpus_cid
    if "canon_corpus" in spec and spec["canon_corpus"] is not None:
        from mesh.control import canon_corpus_policy as CCP
        cc_raw = spec["canon_corpus"]
        if isinstance(cc_raw, dict) and "policy" in cc_raw:
            cc_pol = dict(cc_raw["policy"])
        else:
            cc_pol = dict(cc_raw)
        for bf in (
            "manifest_cid",
            "manifest_digest",
            "manifest_merkle_root",
            "tokenizer_sha256",
            "server_tls_sha256",
            "mix_weights_cid",
            "mix_weights_sha256",
        ):
            if bf in cc_pol and isinstance(cc_pol[bf], str):
                cc_pol[bf] = bytes.fromhex(cc_pol[bf])
        if "val_digests" in cc_pol:
            fixed_vals = []
            for vr in cc_pol["val_digests"]:
                row = dict(vr)
                for vf in ("sha256", "sidecar_sha256"):
                    if vf in row and isinstance(row[vf], str):
                        row[vf] = bytes.fromhex(row[vf])
                fixed_vals.append(row)
            cc_pol["val_digests"] = cbor.sorted_iarray(fixed_vals, ("name",))
        body["canon_corpus"] = CCP.CANON_CORPUS_POLICY.validate(cc_pol)
    if "canon_corpus" in body:
        body["data_source"] = str(spec.get("data_source") or S.DATA_SOURCE_CANON_SERVER)
    elif spec.get("data_source") == S.DATA_SOURCE_CANON_SERVER:
        body["data_source"] = S.DATA_SOURCE_CANON_SERVER
    evidence = cbor.sorted_iarray(evidence, ("cid",))
    if 'state_paging' in spec:
        body['state_paging'] = dict(spec['state_paging'])
    if 'native_owner_layout' in spec:
        body['native_owner_layout'] = spec['native_owner_layout']
    if 'max_nodes' in spec:
        body['max_nodes'] = int(spec['max_nodes'])
    if 'native_exports_cid' in spec and spec['native_exports_cid'] is not None:
        raw_ne = spec['native_exports_cid']
        body['native_exports_cid'] = bytes.fromhex(raw_ne) if isinstance(raw_ne, str) else bytes(raw_ne)
    if 'native_initialization' in spec and spec['native_initialization'] is not None:
        ni = dict(spec['native_initialization'])
        if isinstance(ni.get('inventory_cid'), str):
            ni['inventory_cid'] = bytes.fromhex(ni['inventory_cid'])
        ni['owners'] = [dict(row) for row in ni['owners']]
        if 'reserved' in ni and ni['reserved'] is not None:
            ni['reserved'] = cbor.sorted_iarray(
                [dict(row) for row in ni['reserved']],
                ('participant_id',),
            )
        body['native_initialization'] = ni
    if 'native_input_completion' in spec and spec['native_input_completion'] is not None:
        body['native_input_completion'] = dict(spec['native_input_completion'])
    if 'native_faa_paging' in spec and spec['native_faa_paging'] is not None:
        body['native_faa_paging'] = dict(spec['native_faa_paging'])
    if 'native_faa_seed' in spec and spec['native_faa_seed'] is not None:
        nfs = dict(spec['native_faa_seed'])
        if isinstance(nfs.get('export_cid'), str):
            nfs['export_cid'] = bytes.fromhex(nfs['export_cid'])
        for field in ('states', 'indexes', 'configs'):
            if isinstance(nfs.get(field), dict):
                nfs[field] = {
                    k: (bytes.fromhex(v) if isinstance(v, str) else bytes(v))
                    for k, v in nfs[field].items()
                }
        body['native_faa_seed'] = nfs
    if 'native_departure' in spec and spec['native_departure'] is not None:
        body['native_departure'] = dict(spec['native_departure'])
    if spec.get('production_launch') is True and spec.get('proof_run') is True:
        raise ArtifactError("production_launch and proof_run cannot both be True")
    if spec.get('production_launch') is True:
        body['production_launch'] = True
    elif spec.get('proof_run') is True:
        body['proof_run'] = True
    if 'trunk_authority' in spec and spec['trunk_authority'] is not None:
        body['trunk_authority'] = str(spec['trunk_authority'])
    if 'legacy_trunk_home' in spec and spec['legacy_trunk_home'] is not None:
        body['legacy_trunk_home'] = dict(spec['legacy_trunk_home'])
    if 'trunk_authority' in body or 'legacy_trunk_home' in body:
        from mesh.control import trunk_authority as _ta
        _ta.optional(body)
    if 'native_lr_schedule' in spec and spec['native_lr_schedule'] is not None:
        from mesh.control import native_lr_schedule as _nls
        body['native_lr_schedule'] = _nls.validate_config(dict(spec['native_lr_schedule']))
    if 'credential_validity' in spec and spec['credential_validity'] is not None:
        from mesh.control import credential_validity as _cv
        body['credential_validity'] = _cv.validate_config(dict(spec['credential_validity']))
    if 'validator_quorum' in spec and spec['validator_quorum'] is not None:
        from mesh.control import open_admission as _oa
        vq = dict(spec['validator_quorum'])
        vq['validators'] = sorted(
            [
                {
                    'validator_id': str(v['validator_id']),
                    'pubkey': bytes.fromhex(v['pubkey']) if isinstance(v['pubkey'], str) else bytes(v['pubkey']),
                }
                for v in vq['validators']
            ],
            key=lambda e: e['validator_id'],
        )
        if isinstance(vq.get('rotation'), dict) and 'operator_pubkeys' in vq['rotation']:
            rot = dict(vq['rotation'])
            rot['operator_pubkeys'] = [
                bytes.fromhex(p) if isinstance(p, str) else bytes(p)
                for p in rot['operator_pubkeys']
            ]
            vq['rotation'] = rot
        body['validator_quorum'] = _oa.validate_validator_quorum(vq)
    if 'open_admission' in spec and spec['open_admission'] is not None:
        from mesh.control import open_admission as _oa
        oa_cfg = dict(spec['open_admission'])
        if 'validators' in oa_cfg:
            oa_cfg['validators'] = sorted(
                [
                    {
                        'validator_id': str(v['validator_id']),
                        'pubkey': bytes.fromhex(v['pubkey']) if isinstance(v['pubkey'], str) else bytes(v['pubkey']),
                    }
                    for v in oa_cfg['validators']
                ],
                key=lambda e: e['validator_id'],
            )
        if 'revocation_operator_pubkeys' in oa_cfg:
            oa_cfg['revocation_operator_pubkeys'] = sorted(
                bytes.fromhex(p) if isinstance(p, str) else bytes(p)
                for p in oa_cfg['revocation_operator_pubkeys']
            )
        if 'coordinator_pubkeys' in oa_cfg:
            oa_cfg['coordinator_pubkeys'] = sorted(
                bytes.fromhex(p) if isinstance(p, str) else bytes(p)
                for p in oa_cfg['coordinator_pubkeys']
            )
        body['open_admission'] = _oa.validate_policy(oa_cfg, body)
        if _oa.allow_zero_learners(body) and 'm_min' in spec:
            body['m_min'] = int(spec['m_min'])
        if _oa.allow_zero_learners(body) and 'reserve' in spec:
            body['reserve'] = int(spec['reserve'])
    if 'learner_tier' in spec and spec['learner_tier'] is not None:
        from mesh.control import learner_tier as _lt
        body['learner_tier'] = _lt.validate_policy(dict(spec['learner_tier']), body)
        if _lt.allow_zero_learners_enabled(body) and 'm_min' in spec:
            body['m_min'] = int(spec['m_min'])
    if 'ownership_epochs' in spec and spec['ownership_epochs'] is not None:
        body['ownership_epochs'] = dict(spec['ownership_epochs'])
    if 'relay_tier_policy' in spec and spec['relay_tier_policy'] is not None:
        body['relay_tier_policy'] = dict(spec['relay_tier_policy'])
    if 'transport_security' in spec and spec['transport_security'] is not None:
        ts_cfg = dict(spec['transport_security'])
        if 'run_ca_sha256' in ts_cfg and isinstance(ts_cfg['run_ca_sha256'], str):
            ts_cfg['run_ca_sha256'] = bytes.fromhex(ts_cfg['run_ca_sha256'])
        for _ck_list in ('content_key_dealers', 'content_key_publishers', 'content_key_auditors'):
            # epoch content keys (sealed by finalize as hex public keys); absent without the flags
            if isinstance(ts_cfg.get(_ck_list), list):
                ts_cfg[_ck_list] = [bytes.fromhex(x) if isinstance(x, str) else bytes(x) for x in ts_cfg[_ck_list]]
        body['transport_security'] = ts_cfg
    if 'update_guards' in spec and spec['update_guards'] is not None:
        from mesh.control import update_guards as _ug
        body['update_guards'] = _ug.validate_policy(dict(spec['update_guards']))
    if spec.get('release_pins') is not None:      # before attestation: its release keys must equal these pins
        body['release_pins'] = dict(spec['release_pins'])
    if 'attestation' in spec and spec['attestation'] is not None:
        from mesh.control import attestation as _att
        body['attestation'] = _att.validate_policy(_att.policy_from_template(spec['attestation']), body)
    if spec.get('learner_protection') is not None:
        from mesh.control import learner_protection as _lp
        body['learner_protection'] = _lp.validate_policy(dict(spec['learner_protection']), body)
    if 'scale_profile' in spec and spec['scale_profile'] is not None:
        from mesh.control import scale_profile as _sp
        body['scale_profile'] = _sp.validate(dict(spec['scale_profile']))
    seal_native_kernels(spec, body)
    if 'join_cert_max_lifetime_ms' in spec and spec['join_cert_max_lifetime_ms'] is not None:
        body['join_cert_max_lifetime_ms'] = S.join_cert_max_lifetime_ms(spec)
    if 'cpu_execution' in spec:
        body['cpu_execution'] = dict(spec['cpu_execution'],
            subjects=[dict(row) for row in spec['cpu_execution']['subjects']])
        for row in body['cpu_execution']['subjects']:
            for key in ('measurement', 'node_pubkey'):
                if type(row[key]) is str:
                    row[key] = bytes.fromhex(row[key])
    if 'cpu_ownership' in spec:
        body['cpu_ownership'] = dict(spec['cpu_ownership'])
    if 'cpu_lifecycle' in spec:
        body['cpu_lifecycle'] = dict(spec['cpu_lifecycle'])
    if 'bootstrap_contributors' in spec:
        if bootstrap_contributors_env is None:
            raise ArtifactError('separately root-signed bootstrap authorization required')
        signed = envelope.verify('bootstrap-contributors', bootstrap_contributors_env, spec['root_pubkey'])
        if signed.body_bytes != S.BOOTSTRAP_CONTRIBUTORS.encode(spec['bootstrap_contributors']):
            raise ArtifactError('root-signed bootstrap authorization differs from spec')
        body['bootstrap_contributors_cid'] = ids.cid(bootstrap_contributors_env)
    elif bootstrap_contributors_env is not None:
        raise ArtifactError('unsolicited bootstrap authorization')
    if 'reserve' in spec:
        body['reserve'] = spec['reserve']
    if any(key in spec for key in ('state_paging', 'cpu_execution', 'cpu_ownership')):
        S.RUN_OBJECT_V2.validate(body)
    evidence_doc = {"v": 1, "status": "native" if native_documents else "UNBOUND", "documents": evidence}
    if native_documents:
        evidence_doc["native_documents"] = cbor.sorted_iarray(native_documents, ("cid",))
    files = {
        "model-shape.cbor": shape_raw,
        "training-recipe.cbor": recipe_raw,
        "capability-limits.cbor": caps,
        "admission-policy.cbor": admission,
        "cluster-map.cbor": cluster_raw,
        "unbound-evidence.cbor": cbor.encode(evidence_doc),
    }
    if profile in ("cpu", "sim"):
        try:
            document = S.CPU_RECIPES.decode(recipe_raw)
            S.validate_cpu_recipe(document, run_object=body)
        except DynError as exc:
            _raise(exc)
        require_trainer_seal(document)
    return body, files


def source_body(spec: dict, *, seq: int = 1, now_ms: int | None = None, expiry_unix_ms: int | None = None) -> dict:
    """Image-root T6 body. Peer-record multiaddrs stay unpinned; this copy gains /p2p."""
    now = spec["now_ms"] if now_ms is None else now_ms
    expiry = spec["peer_expiry_unix_ms"] if expiry_unix_ms is None else expiry_unix_ms
    if spec.get("source_expiry_unix_ms") is not None and expiry_unix_ms is None and seq == 1:
        expiry = spec["source_expiry_unix_ms"]
    if type(now) is not int or type(expiry) is not int or not now <= expiry <= now + DOC_LIFETIME_MS:
        raise ArtifactError("bootstrap source lifetime must sit inside the 24h document window")
    relays = sorted(spec["relays"], key=lambda row: ids.peer_id(row["node_pubkey"]))
    sources = []
    for ordinal, relay in enumerate(relays):
        peer = ids.peer_id(relay["node_pubkey"])
        discovery = [e['multiaddr'] for e in relay.get('public_endpoints', [])
            if e['service'] == 'discovery' and e['transport'] == 'tcp']
        if discovery:
            multi = cbor.sorted_set(discovery)[0]
            if multi not in relay['multiaddrs']:
                raise ArtifactError('discovery source is absent from signed peer addresses')
        elif len(relay['multiaddrs']) == 1:
            multi = bytes(relay['multiaddrs'][0])
        else:
            raise ArtifactError('multiple peer addresses require an explicit discovery service endpoint')
        if not pinned(multi, peer):
            multi = multi + _PIN + peer
        sources.append({
            "ordinal": ordinal,
            "peer_id": peer,
            "multiaddr": multi,
            "operator_id": spec["operator_id"],
            "role": "relay",
        })
    body = {
        "v": 1,
        "seq": seq,
        "time_unix_ms": now,
        "expiry_unix_ms": expiry,
        "run_id": spec["run_id"],
        "sources": cbor.sorted_iarray(sources, ("ordinal",)),
    }
    recipe = prepare_source_signing(body)
    if recipe["record"] != SOURCE_RECORD or recipe["body"] != cbor.encode(body):
        raise ArtifactError("bootstrap source signing recipe does not match the body")
    return body


def source_recipe(spec: dict, **kwargs) -> dict:
    return prepare_source_signing(source_body(spec, **kwargs))


def crl_body(spec: dict, *, seq: int = 1, time_unix_ms: int | None = None) -> dict:
    when = spec["now_ms"] if time_unix_ms is None else time_unix_ms
    body = CRL(
        spec["run_genesis_id"],
        spec["run_id"],
        spec["lineage_id"],
        seq,
        when,
        (),
        (),
        (),
    ).body()
    from mesh.identity.certificates import _validate_body

    _validate_body("crl", body)
    return body


def open_plan(run: Path, root: bytes, ro_env: bytes, route, cg_env: bytes, cs_env: bytes, now_ms: int):
    caps = (Path(run) / "capability-limits.cbor").read_bytes()
    try:
        mapping = CLUSTER_MAP.decode((Path(run) / "cluster-map.cbor").read_bytes())
        return G.verify_plan(
            ro_env,
            route,
            root_pubkey=root,
            cluster_genesis_env=cg_env,
            control_service_cert_env=cs_env,
            now_ms=now_ms,
            supported_run_versions=(2,),
            capability_limits=caps,
            cluster_map=mapping,
        )
    except (DynError, TxnRefuse) as exc:
        _raise(exc)


def policy_and_closure(run: Path, plan, manifest, table_env: bytes | None) -> dict[str, bytes]:
    run = Path(run)
    ro = plan.run_object
    ro_env = (run / "run-object.cbor").read_bytes()
    crl_env = (run / "crl.cbor").read_bytes()
    rs_env = (run / "initial-relay-set.cbor").read_bytes()
    try:
        policy = G.initial_policy(plan)
        policy_bytes = S.POLICY_COPIES.encode(policy)
        S.validate_policy_binding(policy, ro, ro_env)
        grants = grant_genesis_rows(ro, manifest)
    except (DynError, TxnRefuse) as exc:
        _raise(exc)
    deps = [{"cid": cid, "record": record} for cid, record in S.run_policy_dependencies(ro)]
    if "canon_corpus" in ro:
        deps.extend([
            {"cid": ids.cid(crl_env), "record": "crl"},
            {"cid": ids.cid(rs_env), "record": "relay-set"},
            {"cid": ids.cid(ro_env), "record": "run-object"},
            {"cid": ids.cid(policy_bytes), "record": "policy"},
        ])
    else:
        deps.extend([
            {"cid": manifest.cid, "record": "corpus-manifest"},
            {"cid": ids.cid(table_env), "record": "corpus-member-table"},
            {"cid": ids.cid(crl_env), "record": "crl"},
            {"cid": ids.cid(rs_env), "record": "relay-set"},
            {"cid": ids.cid(ro_env), "record": "run-object"},
            {"cid": ids.cid(policy_bytes), "record": "policy"},
        ])
    if (run / 'admission-asn.cbor').is_file():
        deps.append(dict(cid=ids.cid((run/'admission-asn.cbor').read_bytes()), record='admission-asn'))
    if 'native_exports_cid' in ro and (run / 'native-export-inventory.cbor').is_file() and (run / 'native-exports').is_dir():
        from mesh.runtime.fleet_native_registry import dependencies as _native_export_deps
        inv_raw = (run / 'native-export-inventory.cbor').read_bytes()
        def _read_native(cid):
            if cid == ro['native_exports_cid']:
                return inv_raw
            p = run / 'native-exports' / cid.hex()
            return p.read_bytes() if p.is_file() else None
        for cid, record in _native_export_deps(ro, _read_native):
            deps.append(dict(cid=cid, record=record))
    from .native_qualification import load_qualification_dir
    qual = load_qualification_dir(run, ro)
    if qual is not None:
        _qmanifest, qblobs = qual
        for cid, (record, _raw) in sorted(qblobs.items()):
            deps.append(dict(cid=cid, record=record))
    if "canon_corpus" in ro:
        corpus_sources = ()
    else:
        from mesh.data.cpu_corpus import prepare as prepare_corpus
        corpus_sources=prepare_corpus(ro,manifest,lambda cid:(run/'tiles'/(cid.hex()+'.bin')).read_bytes(),
            plan.control_service_pubkey)
        deps.extend(dict(cid=ids.cid(raw),record='cpu-corpus-tile') for raw in corpus_sources)
    try:
        vector = S.dependency_vector_bytes(cbor.sorted_iarray(deps, ("cid",)))
    except DynError as exc:
        _raise(exc)
    route = cbor.decode((run / "route-spec.cbor").read_bytes())
    closure = {
        "v": 1,
        "head": {
            "status": "unminted",
            "run_object_cid": ids.cid(ro_env),
            "crl_cid": ids.cid(crl_env),
            "relay_set_cid": ids.cid(rs_env),
            "policy_cid": ids.cid(policy_bytes),
            "dependency_vector_cid": ids.cid(vector),
        },
        "dependency_vector": vector,
        "grants": [{"name": name, "row": row} for name, row in grants],
        "route_ranges": [
            {"domain": entry["domain"], "partition": entry["partition"], "ranges": list(entry["ranges"])}
            for entry in route
        ],
        "native_package_digest": "unbound",
        "recipe_binding": _recipe_binding(ro, run),
        "evidence_binding": _evidence_binding(run),
        "native_closure": _native_closure(ro, run),
        "needs_seal": _needs_seal(ro, run),
        "single_operator": _single_operator(run),
        "reduced_diversity": _single_operator(run),
    }
    if corpus_sources:closure['corpus_sources']=list(corpus_sources)
    domain = _failure_domain(run)
    if domain is not None:
        closure["failure_domain"] = domain
    return {
        "policy-copy.cbor": policy_bytes,
        "dependency-closure.cbor": cbor.encode(closure),
    }


def _closure_accepts(record: str, document: dict, ro: dict) -> bool:
    from mesh.discovery.records import validate_closure_schema

    try:
        validate_closure_schema(record, document, run_object=ro)
    except DynError:
        return False
    return True


def _recipe_binding(ro: dict, run: Path) -> str:
    if ro["execution_profile"] in ("cpu", "sim"):
        return "fleet-cpu-seal"
    shape_raw = (Path(run) / "model-shape.cbor").read_bytes()
    recipe_raw = (Path(run) / "training-recipe.cbor").read_bytes()
    shape = cbor.decode(shape_raw)
    recipe = cbor.decode(recipe_raw)
    if ro.get("state_paging", {}).get("v") == 4:
        from mesh.runtime.fleet_formats.tensors import unpack as _unpack
        u_shape, u_recipe = _unpack(shape_raw), _unpack(recipe_raw)
        if isinstance(u_shape, dict) and u_shape.get("kind") == "native-fleet-model-v1" and isinstance(u_recipe, dict) and u_recipe.get("kind") == "native-fleet-recipe-v1":
            if _closure_accepts("model-shape", shape, ro) and _closure_accepts("training-recipe", recipe, ro):
                return "native-fleet-v1"
            return "incomplete"
    if isinstance(shape, dict) and shape.get("status") == "UNBOUND":
        return "unbound"
    if isinstance(shape, dict) and shape.get("kind") == "production-model-shape" and shape.get("shape_id") == FROZEN_SHAPE:
        # production-fine3 is reachable only when the signed recipe binds source and
        # component CIDs and the native closure adapter accepts both documents.
        if (
            _components_bound(recipe)
            and _closure_accepts("model-shape", shape, ro)
            and _closure_accepts("training-recipe", recipe, ro)
        ):
            return "production-fine3"
        return "incomplete"
    raise ArtifactError("production shape document is neither unbound nor the frozen production shape")


def _evidence_binding(run: Path) -> str:
    evidence = cbor.decode((Path(run) / "unbound-evidence.cbor").read_bytes())
    if evidence.get("status") == "native":
        return "native"
    return "placeholder"


def _native_closure(ro: dict, run: Path) -> str:
    if ro["execution_profile"] in ("cpu", "sim"):
        return "unbound"
    binding = _recipe_binding(ro, run)
    if binding == "unbound":
        return "unbound"
    if binding == "production-fine3":
        return "accepted"
    return "incomplete"


def _needs_seal(ro: dict, run: Path) -> list[str]:
    names = list(NEEDS_SEAL)
    if _recipe_binding(ro, run) == "production-fine3":
        names = [name for name in names if name != "production-recipe"]
    return names


def _single_operator(run: Path) -> bool:
    rows = cbor.decode((Path(run) / "relays.cbor").read_bytes())
    operators = set()
    for row in rows:
        opened = envelope.open_envelope(row["operator_cert"])
        operators.add(opened["_body"]["operator_id"])
    return len(operators) == 1


def _failure_domain(run: Path) -> str | None:
    env = (Path(run) / "initial-relay-set.cbor").read_bytes()
    body = envelope.open_envelope(env)["_body"]
    domains = {entry.get("failure_domain") for entry in body["entries"]}
    if len(domains) == 1:
        domain = next(iter(domains))
        return domain if isinstance(domain, str) else None
    return None


def _file_cid(run: Path, name: str) -> tuple[bytes, bytes]:
    raw = (Path(run) / name).read_bytes()
    return raw, ids.cid(raw)


def _require_cid(run: Path, name: str, want: bytes, label: str) -> bytes:
    raw, got = _file_cid(run, name)
    if got != want:
        raise ArtifactError(f"{label} CID does not match the signed RunObject")
    return raw


def assert_v2(
    run: Path,
    plan,
    manifest,
    table_env: bytes,
    now_ms: int,
    *,
    check_genesis_peers: bool = True,
) -> None:
    """Verify source, CRL, closure, and the fleet CPU seal. Does not mint a head."""
    run = Path(run)
    ro = plan.run_object
    if ro.get("v") != 2:
        raise ArtifactError("v2 bundle required")
    if 'bootstrap_contributors_cid' in ro:
        from mesh.identity.bootstrap_contributors import verify
        try:
            verify(_require_cid(run, 'bootstrap-contributors.cbor', ro['bootstrap_contributors_cid'], 'bootstrap authorization'),
                run=ro, genesis=plan.cluster_genesis, root_pubkey=_root(run))
        except DynError as exc:
            _raise(exc)
    if ro["execution_profile"] in ("cpu", "sim"):
        shape, _recipe, shape_cid, _base = cpu_seal(hidden=S.cpu_model_width(ro['model']['shape_cid']))
        recipe_raw = (run / "training-recipe.cbor").read_bytes()
        try:
            document = S.CPU_RECIPES.decode(recipe_raw)
            S.validate_cpu_recipe(document, run_object=ro)
        except DynError as exc:
            _raise(exc)
        require_trainer_seal(document)
        if ro["model"] != _cpu_model(shape, shape_cid, ids.cid(recipe_raw)):
            raise ArtifactError("cpu/sim model is not the signed three-step CPU recipe")
        if (run / "model-shape.cbor").read_bytes() != cbor.encode(shape):
            raise ArtifactError("model-shape bytes are not the fleet CPU seal")
        if not _cpu_geometry(ro):
            raise ArtifactError("cpu/sim geometry is not the fleet CPU seal")
    elif ro["execution_profile"] == "production":
        shape_raw = (run / "model-shape.cbor").read_bytes()
        recipe_raw = (run / "training-recipe.cbor").read_bytes()
        shape_doc = cbor.decode(shape_raw)
        recipe_doc = cbor.decode(recipe_raw)
        cpu_shape, _cpu_recipe, _cpu_cid, _base = cpu_seal()
        if ro.get("state_paging", {}).get("v") == 4:
            if not (_closure_accepts("model-shape", shape_doc, ro) and _closure_accepts("training-recipe", recipe_doc, ro)):
                raise ArtifactError("native fleet shape/recipe failed closure validation")
        elif isinstance(shape_doc, dict) and shape_doc.get("status") == "UNBOUND" and isinstance(recipe_doc, dict) and recipe_doc.get("status") == "UNBOUND":
            if shape_raw == cbor.encode(cpu_shape):
                raise ArtifactError("production shape must not be the fleet CPU seal")
        elif isinstance(shape_doc, dict) and shape_doc.get("kind") == "production-model-shape" and isinstance(recipe_doc, dict) and recipe_doc.get("kind") == "production-training-recipe":
            if shape_doc.get("shape_id") != FROZEN_SHAPE or recipe_doc.get("execution_profile") != "production":
                raise ArtifactError("production shape/recipe does not bind the frozen target")
            if shape_raw == cbor.encode(cpu_shape) or recipe_doc.get("kind") == "cpu-three-step-recipe":
                raise ArtifactError("hwfirst production documents must not be the fleet CPU seal")
            if recipe_doc.get("spark_execution_recipe_id") not in (SPARK_FLEX_RECIPE_ID, SPARK_DENSE_RECIPE_ID):
                raise ArtifactError("production Spark recipe id is unknown")
            source = recipe_doc.get("source_digest")
            if not isinstance(source, (bytes, bytearray)) or len(source) != 32:
                raise ArtifactError("production recipe source_digest is not a 32-byte identity")
            for label in ("optimizer", "codec", "sync", "recipe_id"):
                if recipe_doc.get(label) == "main" or recipe_doc.get(label) == "main-trainer-recipe":
                    raise ArtifactError("production recipe label 'main' is not an identity")
            for kind in ("optimizer", "codec", "sync"):
                body = recipe_doc.get(kind + "_body")
                cid = recipe_doc.get(kind + "_cid")
                if body is None and cid is None:
                    continue
                if not isinstance(body, (bytes, bytearray)) or ids.cid(bytes(body)) != cid:
                    raise ArtifactError(f"production recipe {kind} CID does not match its body")
                decoded = cbor.decode(bytes(body))
                if isinstance(decoded, dict) and (
                    decoded.get("label") == "main" or decoded.get("kind") == "main" or decoded.get("name") == "main"
                ):
                    raise ArtifactError(f"production recipe {kind} label 'main' is not an identity")
        else:
            raise ArtifactError("production shape/recipe native bytes are unbound")
    else:
        raise ArtifactError("execution_profile is not production, cpu, or sim")
    _require_cid(run, "model-shape.cbor", ro["model"]["shape_cid"], "model-shape")
    _require_cid(run, "training-recipe.cbor", ro["model"]["recipe_cid"], "training-recipe")
    caps = _require_cid(run, "capability-limits.cbor", ro["capability_limits"], "capability-limits")
    _require_cid(run, "admission-policy.cbor", ro["rate_limits"], "admission-policy")
    cluster = _require_cid(run, "cluster-map.cbor", ro["cluster_map_cid"], "cluster-map")
    if ids.sha256(cluster) != ro["cluster_map_digest"]:
        raise ArtifactError("cluster map digest does not match the signed RunObject")
    try:
        S.ADMISSION_POLICY.decode((run / "admission-policy.cbor").read_bytes())
        table = S.validate_capability_limits(caps, ro)
    except DynError as exc:
        _raise(exc)
    evidence = cbor.decode((run / "unbound-evidence.cbor").read_bytes())
    if evidence.get("v") != 1 or evidence.get("status") not in ("UNBOUND", "native"):
        raise ArtifactError("evidence bundle is not a placeholder or native document")
    preimages = {}
    for item in evidence.get("documents") or []:
        body = item["body"]
        if ids.cid(body) != item["cid"] or cbor.decode(body).get("status") != "UNBOUND":
            raise ArtifactError("evidence preimage is not an UNBOUND document")
        preimages[item["cid"]] = body
    native_preimages = {}
    if evidence.get("status") == "native":
        items = evidence.get("native_documents") or []
        if not items:
            raise ArtifactError("native evidence bundle has no native documents")
        for item in items:
            body = item["body"]
            if ids.cid(body) != item["cid"]:
                raise ArtifactError("native evidence CID does not match its body")
            native_preimages[item["cid"]] = body
    elif evidence.get("native_documents"):
        raise ArtifactError("placeholder evidence must not carry native documents")
    packages = _package_cids(ro["packages"])
    for name, row in table["classes"].items():
        if evidence.get("status") == "native":
            if row["hardware_cid"] in preimages or row["benchmark_cid"] in preimages:
                raise ArtifactError(f"{name} cites placeholder evidence")
            if row["hardware_cid"] not in native_preimages or row["benchmark_cid"] not in native_preimages:
                raise ArtifactError("capability class cites an evidence CID that is not in the bundle")
            if table.get("v") != 4:
                _agree_native(
                    name,
                    row,
                    native_preimages[row["hardware_cid"]],
                    native_preimages[row["benchmark_cid"]],
                    run_genesis_id=ro["run_genesis_id"],
                    run_id=ro["run_id"],
                    lineage_id=ro["lineage_id"],
                    shape_cid=ro["model"]["shape_cid"],
                    packages=packages,
                    grant_target_s=ro["limits"]["grant_target_s"],
                    execution_profile=ro["execution_profile"],
                )
        elif row["hardware_cid"] not in preimages or row["benchmark_cid"] not in preimages:
            raise ArtifactError("capability class cites an evidence CID that is not in the bundle")
        if table.get("v") != 4 and (row["owner_eligible"] or row["block_cap_1x"] or row["block_cap_2x"]):
            raise ArtifactError("owner qualification is unbound; owner_eligible stays false")
    spark = table["classes"]["spark-gb10-128"]
    mac = table["classes"]["m5max-128"]
    if table.get("v") == 3:
        if spark.get("execution_recipe_id") not in (SPARK_FLEX_RECIPE_ID, SPARK_DENSE_RECIPE_ID):
            raise ArtifactError("spark execution_recipe_id missing from capability v3")
        if "execution_recipe_id" in mac:
            raise ArtifactError("m5max-128 must not carry a Spark execution recipe")
        if spark["accumulation"] == mac["accumulation"]:
            # Each native pair above was reverified for its own class, run,
            # shape, package and exact accumulation. Numeric equality alone
            # is neither a proof of independence nor a reason to reject it.
            if evidence.get("status") != "native" or any(
                    spark[key] == mac[key] for key in ("hardware_cid", "benchmark_cid")):
                raise ArtifactError("Mac accumulation requires independent native class evidence")
        for name, row in table["classes"].items():
            invented = (
                row["measured_tokens_per_s"],
                row["min_vram_bytes"],
                row["microbatch_tokens"],
                row["accumulation"],
            )
            if invented == INVENTED_CLASS_QUALIFIER:
                raise ArtifactError(f"{name} uses invented hardware qualifiers")
    if not _single_operator(run):
        raise ArtifactError("hwfirst/v2 sources must be a single operator")
    source_now = now_ms if check_genesis_peers else _genesis_source_time_ms(run)
    _assert_source(run, ro, plan, source_now)
    _assert_crl(run, plan, now_ms)
    expected = policy_and_closure(run, plan, manifest, table_env)
    for name, data in expected.items():
        if (run / name).read_bytes() != data:
            raise ArtifactError(f"{name} does not match the signed RunObject closure")
    vector = cbor.decode(expected["dependency-closure.cbor"])["dependency_vector"]
    deps = cbor.decode(vector)
    index = {}

    def put(raw: bytes) -> None:
        index[ids.cid(raw)] = raw

    base_files = [
        "capability-limits.cbor",
        "cluster-map.cbor",
        "route-spec.cbor",
        "admission-policy.cbor",
        "model-shape.cbor",
        "training-recipe.cbor",
        "crl.cbor",
        "initial-relay-set.cbor",
        "run-object.cbor",
        "policy-copy.cbor",
    ]
    if "canon_corpus" in ro:
        base_files.append("canon-manifest.cbor")
    else:
        base_files.extend(("corpus-manifest.cbor", "corpus-member-table.cbor"))
    for name in base_files:
        put((run / name).read_bytes())
    for raw in preimages.values():
        put(raw)
    for raw in cbor.decode(expected['dependency-closure.cbor']).get('corpus_sources',[]):put(raw)
    if (run / 'admission-asn.cbor').is_file():
        put((run/'admission-asn.cbor').read_bytes())
    if 'bootstrap_contributors_cid' in ro:
        put((run/'bootstrap-contributors.cbor').read_bytes())
    if 'native_exports_cid' in ro and (run / 'native-export-inventory.cbor').is_file():
        inv_raw = (run / 'native-export-inventory.cbor').read_bytes()
        put(inv_raw)
        if (run / 'native-exports').is_dir():
            from mesh.runtime.fleet_native_registry import inventory as _decode_native_inv
            _inv_decoded = _decode_native_inv(inv_raw, ro)
            for entry in list(_inv_decoded['exports']) + list(_inv_decoded.get('class_templates') or ()):
                ep = run / 'native-exports' / entry['cid'].hex()
                if ep.is_file():
                    put(ep.read_bytes())
    from .native_qualification import load_qualification_dir
    qual = load_qualification_dir(run, ro)
    if qual is not None:
        _, qblobs = qual
        for _cid, (_rec, raw) in qblobs.items():
            put(raw)
    for raw in native_preimages.values():
        put(raw)
    try:
        validate_dependency_availability(deps, index.get)
        validate_read_dependencies(ro, deps, index.get, plan.control_service_pubkey)
    except DynError as exc:
        _raise(exc)


def _genesis_source_time_ms(run: Path) -> int:
    env = (Path(run) / "bootstrap-source.cbor").read_bytes()
    verified = envelope.verify(SOURCE_RECORD, env, _root(run))
    return int(verified.body["time_unix_ms"])


def _assert_source(run: Path, ro: dict, plan, now_ms: int) -> None:
    del plan
    env = (Path(run) / "bootstrap-source.cbor").read_bytes()
    root = _root(run)
    try:
        verified = envelope.verify(SOURCE_RECORD, env, root)
        recipe = prepare_source_signing(verified.body)
        if recipe["body"] != verified.body_bytes:
            raise ArtifactError("bootstrap source body is not canonical")
        accept_source_signature(
            recipe,
            cbor.decode(env)["sig"],
            root,
            now=now_ms,
            expected_run=ro["run_id"],
            stored=None,
        )
        operators = {row["operator_id"] for row in verified.body["sources"]}
        if len(operators) != 1:
            raise ArtifactError("bootstrap sources must be a single operator; do not invent extra operators")
    except DynError as exc:
        _raise(exc)


def _root(run: Path) -> bytes:
    root = (Path(run) / "root.pub").read_bytes()
    if len(root) != 32:
        raise ArtifactError("root.pub must be 32 raw bytes")
    return root


def _chain_certs(row: dict) -> list[tuple[str, bytes]]:
    found: list[tuple[str, bytes]] = []
    for key in ("operator_cert", "relay_cert", "control_member_cert"):
        raw = row.get(key)
        if isinstance(raw, (bytes, bytearray)):
            found.append(("operator-cert" if key == "operator_cert" else "role-cert", bytes(raw)))
    for raw in row.get("head_signer_certs") or []:
        if isinstance(raw, (bytes, bytearray)):
            found.append(("role-cert", bytes(raw)))
    return found


def _refuse_if_revoked(trust: TrustStore, verified, label: str) -> None:
    if trust.is_revoked(verified) is not False:
        raise ArtifactError(f"{label} certificate is revoked", status="REVOKED")


def _assert_crl(run: Path, plan, now_ms: int) -> None:
    run = Path(run)
    root = _root(run)
    crl_env = (run / "crl.cbor").read_bytes()
    cs_env = (run / "control-service-cert.cbor").read_bytes()
    skew = plan.run_object["timing"]["max_skew"]
    trust = TrustStore([root], binding=plan.binding, clock=lambda: now_ms, max_skew_ms=skew)
    try:
        trust.add_control_service(cs_env)
        opened = envelope.verify("crl", crl_env, plan.control_service_pubkey)
        trust.install_crl(crl_env, head_time_unix_ms=opened.body["time_unix_ms"])
        cs = envelope.verify("control-service-cert", cs_env, root)
        _refuse_if_revoked(trust, cs, "issuer")
        if not (cs.body["not_before_unix_ms"] <= now_ms <= cs.body["not_after_unix_ms"]):
            raise ArtifactError("issuer certificate outside validity window", status="EXPIRED")
        seen: set[bytes] = set()
        relays = cbor.decode((run / "relays.cbor").read_bytes())
        voters = cbor.decode((run / "voters.cbor").read_bytes())
        for row in list(relays) + list(voters):
            op_raw = row.get("operator_cert")
            if not isinstance(op_raw, (bytes, bytearray)):
                raise ArtifactError("relay row is missing operator_cert")
            operator = envelope.verify("operator-cert", bytes(op_raw), root)
            if operator.envelope_bytes not in seen:
                seen.add(operator.envelope_bytes)
                _refuse_if_revoked(trust, operator, "operator")
            op_pub = operator.body["subject_pubkey"]
            for record, raw in _chain_certs(row):
                if record == "operator-cert":
                    continue
                role = envelope.verify(record, raw, op_pub)
                if role.envelope_bytes in seen:
                    continue
                seen.add(role.envelope_bytes)
                _refuse_if_revoked(trust, role, str(role.body.get("role", "role")))
        from mesh.identity.admission_policy import AdmissionSettings
        from mesh.identity.asn_source import ASNSource, source_cid
        admission = S.ADMISSION_POLICY.decode((run/'admission-policy.cbor').read_bytes())
        cid = source_cid(admission['asn_source'])
        unbound = {d['cid'] for d in cbor.decode((run/'unbound-evidence.cbor').read_bytes())['documents']}
        if cid not in unbound or (run/'admission-asn.cbor').exists():
            try:
                raw = _require_cid(run, 'admission-asn.cbor', cid, 'admission ASN source')
            except OSError as exc:
                raise ArtifactError('signed admission ASN source unavailable') from exc
            body = S.ADMISSION_ASN.decode(envelope.open_envelope(raw)['body'])
            operators = {r['operator_cert'] for r in relays
                if ids.cid(r['operator_cert']) == body['operator_certificate_cid']}
            if len(operators) != 1:
                raise ArtifactError('ASN operator certificate unavailable')
            settings = AdmissionSettings.from_policy(plan.run_object, G.initial_policy(plan), admission)
            ASNSource(raw, settings=settings, operator_certificate=operators.pop(), trust_store=trust)
    except DynError as exc:
        _raise(exc)


def accept_prepared_source(work_spec: dict, body: bytes, signature: bytes, *, stored=None, now_ms: int | None = None) -> None:
    """Validate one offline image-root signature. Does not hold a root seed."""
    try:
        recipe = prepare_source_signing(cbor.decode(body))
        if recipe["body"] != bytes(body):
            raise ArtifactError("bootstrap source body digest does not match the prepared bytes")
        accept_source_signature(
            recipe,
            bytes(signature),
            work_spec["root_pubkey"],
            now=work_spec["now_ms"] if now_ms is None else now_ms,
            expected_run=work_spec["run_id"],
            stored=stored,
        )
    except DynError as exc:
        _raise(exc)


def refresh_unsigned(run: Path, now_ms: int) -> dict:
    """New peer, relay-set, and source bodies. set_seq stays 1. Nothing is signed here."""
    run = Path(run)
    if type(now_ms) is not int or now_ms < 0:
        raise ArtifactError("now_ms must be a uint")
    root = _root(run)
    ro_env = (run / "run-object.cbor").read_bytes()
    cs_env = (run / "control-service-cert.cbor").read_bytes()
    try:
        cs = envelope.verify("control-service-cert", cs_env, root)
        ro = envelope.verify("run-object", ro_env, cs.body["subject_pubkey"]).body
        source_env = (run / "bootstrap-source.cbor").read_bytes()
        source = envelope.verify(SOURCE_RECORD, source_env, root)
        relay_set = S.RELAY_SET.decode(
            envelope.verify("relay-set", (run / "initial-relay-set.cbor").read_bytes(), cs.body["subject_pubkey"]).body_bytes
        )
    except DynError as exc:
        _raise(exc)
    if ro.get("v") != 2:
        raise ArtifactError("peer refresh requires a v2 bundle")
    if relay_set["set_seq"] != 1:
        raise ArtifactError("initial RelaySet set_seq must stay 1")
    rows = cbor.decode((run / "relays.cbor").read_bytes())
    expiry = now_ms + PEER_LIFETIME_MS
    requests = []
    peer_seq = {}
    for row in rows:
        try:
            peer = envelope.verify("peer-record", row["peer_record"], row["node_pubkey"])
        except DynError as exc:
            _raise(exc)
        body = dict(peer.body)
        body["seq"] = peer.body["seq"] + 1
        body["time_unix_ms"] = now_ms
        body["expiry_unix_ms"] = expiry
        peer_seq[row["peer_id"]] = body["seq"]
        requests.append({
            "id": f"peer-record:{row['peer_id'].hex()}",
            "record": "peer-record",
            "signer_role": "node",
            "signer_pubkey": row["node_pubkey"],
            "body": body,
        })
    entries = []
    for entry in relay_set["entries"]:
        updated = dict(entry)
        if entry["peer_id"] not in peer_seq:
            raise ArtifactError("RelaySet peer is absent from relays.cbor")
        updated["peer_seq"] = peer_seq[entry["peer_id"]]
        entries.append(updated)
    relay_body = dict(relay_set)
    relay_body["entries"] = cbor.sorted_iarray(entries, ("peer_id",))
    relay_body["set_seq"] = 1
    try:
        relay_raw = S.RELAY_SET.encode(relay_body)
    except DynError as exc:
        _raise(exc)
    requests.append({
        "id": "relay-set",
        "record": "relay-set",
        "signer_role": "control-service",
        "signer_pubkey": cs.body["subject_pubkey"],
        "body": relay_raw,
    })
    source_next = dict(source.body)
    source_next["seq"] = source.body["seq"] + 1
    source_next["time_unix_ms"] = now_ms
    source_next["expiry_unix_ms"] = expiry
    recipe = prepare_source_signing(source_next)
    requests.append({
        "id": "bootstrap-source",
        "record": SOURCE_RECORD,
        "signer_role": "root",
        "signer_pubkey": root,
        "body": recipe["body"],
    })
    return {
        "requests": requests,
        "source_check": {
            "v": 1,
            "now_ms": now_ms,
            "run_id": ro["run_id"],
            "root_pubkey": root,
            "stored_seq": source.body["seq"],
            "stored_env": source_env,
        },
    }


def seal_envelope(run: Path, now_ms: int) -> bytes:
    """Bytes for verify_seal. The source-stage digest is not an OCI digest and is omitted.

    ``crl`` is the current signed revocation snapshot. ``root_pubkey`` is only a
    claim; ``verify_seal`` does not treat it as the trust anchor.
    """
    run = Path(run)
    body = {
        "v": 2,
        "now_ms": now_ms,
        "root_pubkey": (run / "root.pub").read_bytes(),
        "run_object": (run / "run-object.cbor").read_bytes(),
        "route_spec": (run / "route-spec.cbor").read_bytes(),
        "cluster_genesis": (run / "cluster-genesis.cbor").read_bytes(),
        "control_service_cert": (run / "control-service-cert.cbor").read_bytes(),
        "capability_limits": (run / "capability-limits.cbor").read_bytes(),
        "cluster_map": (run / "cluster-map.cbor").read_bytes(),
        "bootstrap_source": (run / "bootstrap-source.cbor").read_bytes(),
        "crl": (run / "crl.cbor").read_bytes(),
        "training_recipe": (run / "training-recipe.cbor").read_bytes(),
    }
    if (run / 'bootstrap-contributors.cbor').is_file():
        body['bootstrap_contributors'] = (run/'bootstrap-contributors.cbor').read_bytes()
    return cbor.encode(body)


def unsealed_limits() -> dict:
    return {
        "verified": False,
        "shape": None,
        "classes": None,
        "limits": "UNSEALED",
        "run_object_sha256": None,
        "package_sha256": None,
    }


def _limit_snapshot() -> tuple[dict, dict, dict, dict]:
    return (
        dict(T._SEALED_MAX_OPS),
        dict(T._SEALED_REPLAY_WINDOW),
        dict(T._SEALED_BYTES),
        dict(T._SEALED_HEAD_WINDOW),
    )


def _limit_restore(snap: tuple[dict, dict, dict, dict]) -> None:
    ops, replay, nbytes, head = snap
    T._SEALED_MAX_OPS.clear()
    T._SEALED_MAX_OPS.update(ops)
    T._SEALED_REPLAY_WINDOW.clear()
    T._SEALED_REPLAY_WINDOW.update(replay)
    T._SEALED_BYTES.clear()
    T._SEALED_BYTES.update(nbytes)
    T._SEALED_HEAD_WINDOW.clear()
    T._SEALED_HEAD_WINDOW.update(head)


def _verifier_now(now_ms: int | None) -> int | None:
    """Caller time, or the process clock. Never a field inside the envelope."""
    if now_ms is None:
        now_ms = time.time_ns() // 1_000_000
    if type(now_ms) is not int or now_ms < 0:
        return None
    return now_ms


def _pinned_root(trusted_root: bytes | None) -> bytes | None:
    """Operator pin. An envelope root_pubkey is not a trust anchor.

    The RFC 8032 TEST 1 key is refused for the root role, matching
    ``guard_fixture_key`` on directory validation.
    """
    if not isinstance(trusted_root, (bytes, bytearray)) or len(trusted_root) != 32:
        return None
    root = bytes(trusted_root)
    try:
        guard_fixture_key(root, "root")
    except ValueError:
        return None
    return root


def _revocation_pin(accepted_crl_cid, head_time_unix_ms, crl_seq_floor):
    """Caller pin of the accepted-head CRL, or None when the pin is absent.

    A partial or malformed pin is False. The head time is the citing
    ControlHead time and is never read from the CRL.
    """
    supplied = (accepted_crl_cid, head_time_unix_ms, crl_seq_floor)
    if all(item is None for item in supplied):
        return None
    if not ids.is_cid(accepted_crl_cid):
        return False
    if type(head_time_unix_ms) is not int or not 0 <= head_time_unix_ms <= (1 << 64) - 1:
        return False
    if type(crl_seq_floor) is not int or not 1 <= crl_seq_floor <= (1 << 64) - 1:
        return False
    return bytes(accepted_crl_cid), head_time_unix_ms, crl_seq_floor


def _accepted_store(trust, root: bytes, plan) -> bool:
    """True when ``trust`` already holds this run's accepted-head CRL."""
    if not isinstance(trust, TrustStore) or trust.current_crl is None:
        return False
    if trust.roots.get(ids.kid(root)) != root:
        return False
    binding = plan.binding if isinstance(getattr(plan, "binding", None), dict) else {}
    return all(trust.binding.get(key) == binding.get(key) for key in ("run_genesis_id", "run_id", "lineage_id"))


def _issuer_unrevoked(
    plan,
    root: bytes,
    cs_env,
    crl_env,
    now_ms: int,
    *,
    trust=None,
    accepted_crl_cid=None,
    head_time_unix_ms=None,
    crl_seq_floor=None,
) -> bool:
    """Bind the envelope CRL to the caller's accepted head, then check the issuer.

    The context is an existing TrustStore whose current CRL is that head, or
    the pinned CRL CID plus the citing head time and sequence floor. A missing
    context, a different CID, a sequence below the floor, or a CRL time outside
    the citing head's skew stays closed. The CRL timestamp is not a head time.
    """
    if not isinstance(cs_env, (bytes, bytearray)) or not isinstance(crl_env, (bytes, bytearray)):
        return False
    skew = plan.run_object.get("timing", {}).get("max_skew") if isinstance(plan.run_object, dict) else None
    if type(skew) is not int or skew < 0:
        return False
    pin = _revocation_pin(accepted_crl_cid, head_time_unix_ms, crl_seq_floor)
    if pin is False:
        return False
    crl_env = bytes(crl_env)
    cs_env = bytes(cs_env)
    supplied_cid = ids.cid(crl_env)
    if trust is not None:
        if not _accepted_store(trust, root, plan) or supplied_cid != trust.current_crl.record_cid:
            return False
        if pin is not None:
            cid, head_time, floor = pin
            current = trust.current_crl
            if cid != current.record_cid or current.body["seq"] < floor:
                return False
            if abs(current.body["time_unix_ms"] - head_time) > min(skew, trust.max_skew_ms):
                return False
        issuer = envelope.verify("control-service-cert", cs_env, root)
        return trust.is_revoked(issuer) is False
    if pin is None:
        return False
    cid, head_time, floor = pin
    if supplied_cid != cid:
        return False
    opened = envelope.verify("crl", crl_env, plan.control_service_pubkey)
    seq = opened.body.get("seq")
    if type(seq) is not int or seq < floor:
        return False
    bound = TrustStore(
        [root],
        binding=plan.binding,
        clock=lambda: now_ms,
        max_skew_ms=skew,
    )
    bound.add_control_service(cs_env)
    bound.install_crl(crl_env, head_time_unix_ms=head_time)
    issuer = envelope.verify("control-service-cert", cs_env, root)
    return bound.is_revoked(issuer) is False


def _package_sha256(run_object: dict, package_digest) -> str | None:
    """Copy a caller-supplied genesis digest. Never hash a source or stage file."""
    if package_digest is None:
        return None
    if isinstance(package_digest, str) or not isinstance(package_digest, (bytes, bytearray)) or len(package_digest) != 32:
        raise ArtifactError("package digest must be 32 raw bytes")
    digest = bytes(package_digest)
    packages = run_object.get("packages") or []
    if not any(
        isinstance(row, dict) and row.get("digest") == digest and row.get("valid_from_token") == 0
        for row in packages
    ):
        raise ArtifactError("package digest is not a signed genesis package")
    return digest.hex()


def verify_seal_bytes(
    data: bytes,
    now_ms: int | None = None,
    *,
    trusted_root: bytes | None = None,
    trust=None,
    accepted_crl_cid: bytes | None = None,
    head_time_unix_ms: int | None = None,
    crl_seq_floor: int | None = None,
    package_digest: bytes | None = None,
) -> dict:
    """Verify a v2 envelope. package_sha256 stays None unless the caller passes raw package bytes.

    ``trusted_root`` is the only image root. ``now_ms`` is the trusted clock.
    The CRL must be the caller's accepted-head snapshot. ``head_time_unix_ms``
    is that head's time and is not taken from the CRL. A revoked, stale,
    rolled-back, or unknown issuer stays UNSEALED. A rejected envelope does
    not keep the transaction limits ``verify_plan`` installs.
    """
    if not isinstance(data, (bytes, bytearray)):
        return unsealed_limits()
    raw = bytes(data)
    if raw.lstrip().startswith((b"{", b"[")):
        return unsealed_limits()
    clock = _verifier_now(now_ms)
    root = _pinned_root(trusted_root)
    if clock is None or root is None:
        return unsealed_limits()
    snap = _limit_snapshot()
    accepted = False
    try:
        doc = cbor.decode(raw)
        if not isinstance(doc, dict) or doc.get("v") != 2 or set(doc) < {
            "root_pubkey", "run_object", "route_spec", "cluster_genesis",
            "control_service_cert", "capability_limits", "cluster_map",
            "bootstrap_source", "crl",
        }:
            return unsealed_limits()
        claimed = doc.get("root_pubkey")
        if not isinstance(claimed, (bytes, bytearray)) or bytes(claimed) != root:
            return unsealed_limits()
        route = cbor.decode(doc["route_spec"])
        mapping = CLUSTER_MAP.decode(doc["cluster_map"])
        plan = G.verify_plan(
            doc["run_object"],
            route,
            root_pubkey=root,
            cluster_genesis_env=doc["cluster_genesis"],
            control_service_cert_env=doc["control_service_cert"],
            now_ms=clock,
            supported_run_versions=(2,),
            capability_limits=doc["capability_limits"],
            cluster_map=mapping,
        )
        if not _issuer_unrevoked(
            plan,
            root,
            doc["control_service_cert"],
            doc["crl"],
            clock,
            trust=trust,
            accepted_crl_cid=accepted_crl_cid,
            head_time_unix_ms=head_time_unix_ms,
            crl_seq_floor=crl_seq_floor,
        ):
            return unsealed_limits()
        ro = plan.run_object
        if 'bootstrap_contributors_cid' in ro:
            from mesh.identity.bootstrap_contributors import verify
            verify(doc.get('bootstrap_contributors'), run=ro, genesis=plan.cluster_genesis, root_pubkey=root)
        if set(ro["allowed_capacity_classes"]) != set(PRODUCTION_CLASSES) or ro["rank_count"] != 1:
            return unsealed_limits()
        if ro["execution_profile"] in ("cpu", "sim"):
            recipe_raw = doc.get("training_recipe")
            if not isinstance(recipe_raw, (bytes, bytearray)):
                return unsealed_limits()
            try:
                document = S.CPU_RECIPES.decode(bytes(recipe_raw))
                S.validate_cpu_recipe(document, run_object=ro)
                require_trainer_seal(document)
                shape, _recipe, shape_cid, _base = cpu_seal(hidden=S.cpu_model_width(document['shape_cid']))
            except (DynError, ArtifactError, cbor.CanonicalError):
                return unsealed_limits()
            if ro["model"] != _cpu_model(shape, shape_cid, ids.cid(bytes(recipe_raw))):
                return unsealed_limits()
            if not _cpu_geometry(ro):
                return unsealed_limits()
            shape_id = shape["shape_id"]
        elif ro["execution_profile"] == "production" and (
            ro["model"]["shape_id"] == FROZEN_SHAPE
            or (S.optimized_recipe_enabled(ro) and ro["model"]["shape_id"] in S.OPTIMIZED_PRODUCTION_SHAPES)
        ):
            shape_id = ro["model"]["shape_id"]
        else:
            return unsealed_limits()
        packages = ro.get("packages") or []
        if not packages or any(len(p.get("digest", b"")) != 32 for p in packages):
            return unsealed_limits()
        if not any(p.get("valid_from_token") == 0 for p in packages):
            return unsealed_limits()
        verified = envelope.verify(SOURCE_RECORD, doc["bootstrap_source"], root)
        recipe = prepare_source_signing(verified.body)
        if recipe["body"] != verified.body_bytes:
            return unsealed_limits()
        accept_source_signature(
            recipe,
            cbor.decode(doc["bootstrap_source"])["sig"],
            root,
            now=clock,
            expected_run=ro["run_id"],
            stored=None,
        )
        result = {
            "verified": True,
            "shape": shape_id,
            "classes": sorted(PRODUCTION_CLASSES),
            "limits": dict(ro["limits"]),
            "run_object_sha256": ids.sha256(doc["run_object"]).hex(),
            "package_sha256": _package_sha256(ro, package_digest),
        }
        accepted = True
        return result
    except Exception:
        return unsealed_limits()
    finally:
        if not accepted:
            _limit_restore(snap)
