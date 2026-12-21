"""Shape/class/rank1/version policy on top of current schema loaders.

v1 RUN_OBJECT still seals rank_count=8. Frozen production rank 1 belongs to
RunObject v2 (spark-gb10-128 and m5max-128). When schema exports
VersionedSchemas, validation goes through RUN_OBJECTS.validate so v=1 stays
on the v1 schema. v2 acceptance stays pending only while that dispatcher is
absent.
"""
from __future__ import annotations

import hashlib
import re

from mesh.control import schema as S
from mesh.wire.status import DynError

from .layout import (
    CLASS_ALIASES,
    CPU_GEOMETRY,
    CPU_SEQ_LEN,
    CPU_SHAPE_ID,
    FROZEN_GEOMETRY,
    FROZEN_SEQ_LEN,
    FROZEN_SHAPE,
    PRODUCTION_CLASSES,
    TEST_PROFILES,
    ArtifactError,
)

# Frozen production identity. These stay here because layout.py is not an SW07 owner file.
FROZEN_ADAPTER_RANK = 32
FROZEN_VOCAB_PADDED = 201216
SPARK_FLEX_RECIPE_ID = "spark-gb10-flex-head4096-v2"
SPARK_DENSE_RECIPE_ID = "spark-gb10-dense-head1024-v1"
SPARK_ACCUMULATION = 16
SPARK_MICROBATCH_TOKENS = 4096
HWFIRST_FAILURE_DOMAIN = "ds"
HWFIRST_OPERATOR_ID = "parallax"
HWFIRST_TEMPLATE = "ops/fleet/artifacts/hwfirst-spec.json"
# Exact cpu/sim placeholder tuple. Production hwfirst refuses it.
INVENTED_CLASS_QUALIFIER = (16, 128, 16, 1)
PEER_LIFETIME_MS = 600_000
# etcd 3.5.17 NewClusterFromURLsMap(now=nil). Member id is sha1(sorted peer URLs + token)[:8]
# big-endian; cluster id is sha1(sorted member ids packed as 8-byte big-endian)[:8]. Names are not inputs.
HWFIRST_ETCD_VERSION = "3.5.17"
HWFIRST_ETCD_INITIAL_CLUSTER = (
    ("e0", "http://127.0.0.1:12380"),
    ("e1", "http://127.0.0.1:22380"),
    ("e2", "http://127.0.0.1:32380"),
)
_PLANNED_PEER_URLS = tuple(url for _name, url in HWFIRST_ETCD_INITIAL_CLUSTER)

_CLASS_POLICY_UINTS = (
    "measured_tokens_per_s",
    "min_vram_bytes",
    "min_tokens_per_s",
    "microbatch_tokens",
    "accumulation",
    "grant_token_cap",
)
_SPARK_RECIPES = (SPARK_FLEX_RECIPE_ID, SPARK_DENSE_RECIPE_ID)
_LABEL = re.compile(r"[a-z0-9-]{1,32}")


def profile_of(classes) -> str:
    classes = set(classes)
    if not classes:
        raise ArtifactError("allowed_capacity_classes is empty")
    if classes <= PRODUCTION_CLASSES:
        return "production"
    if classes <= TEST_PROFILES:
        return "test"
    raise ArtifactError(
        "capacity classes mix production hardware ids with cpu/sim test profiles"
    )


def check_classes(classes) -> list[str]:
    out = []
    for name in classes:
        if not isinstance(name, str) or not name:
            raise ArtifactError("capacity class must be text")
        if name in CLASS_ALIASES:
            raise ArtifactError(
                f"class alias {name!r} is rejected; use {CLASS_ALIASES[name]}"
            )
        if name not in PRODUCTION_CLASSES and name not in TEST_PROFILES:
            raise ArtifactError(f"unknown capacity class {name!r}")
        out.append(name)
    profile_of(out)
    return out


def check_rank(profile: str, rank_count: int) -> None:
    if type(rank_count) is not int or rank_count < 1:
        raise ArtifactError("rank_count must be a positive integer")
    want = 1 if profile == "production" else 8
    if rank_count != want:
        raise ArtifactError(
            f"rank mismatch: {profile} profile requires rank_count={want}, got {rank_count}"
        )


def is_hwfirst_spec(spec: dict) -> bool:
    return spec.get("hwfirst") is True


def _etcd_member_id(peer_urls: list[str], token: str) -> int:
    material = "".join(sorted(peer_urls)) + token
    return int.from_bytes(hashlib.sha1(material.encode()).digest()[:8], "big")


def etcd_cluster_id_for(run_id: str, peer_urls: list[str]) -> str:
    """Physical etcd cluster id for the planned v3.5.17 bootstrap. Not a free token."""
    if sorted(peer_urls) != sorted(_PLANNED_PEER_URLS) or len(peer_urls) != len(_PLANNED_PEER_URLS):
        raise ArtifactError(
            "hwfirst voter peer URLs are not the planned etcd v3.5.17 bootstrap; etcd_cluster_id is incomplete",
            incomplete=True,
        )
    member_ids = []
    for _name, url in HWFIRST_ETCD_INITIAL_CLUSTER:
        member_id = _etcd_member_id([url], run_id)
        if member_id <= 0:
            raise ArtifactError("derived etcd member id is 0", incomplete=True)
        member_ids.append(member_id)
    if len(set(member_ids)) != len(member_ids):
        raise ArtifactError("derived etcd member ids collide", incomplete=True)
    packed = b"".join(member_id.to_bytes(8, "big") for member_id in sorted(member_ids))
    cluster_id = int.from_bytes(hashlib.sha1(packed).digest()[:8], "big")
    if cluster_id <= 0:
        raise ArtifactError("derived etcd cluster id is 0", incomplete=True)
    return format(cluster_id, "x")


def bind_etcd_cluster(spec: dict) -> None:
    """Derive etcd_cluster_id from the runbook bootstrap, or reject a different overlay value."""
    voters = [row for row in spec.get("relays") or [] if row.get("voter")]
    urls = []
    for relay in voters:
        peers = relay.get("peer_urls") or []
        if len(peers) != 1 or not isinstance(peers[0], str):
            raise ArtifactError(
                "hwfirst voter must publish exactly one planned etcd peer URL",
                incomplete=True,
            )
        urls.append(peers[0])
    run_id = spec.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ArtifactError("hwfirst run_id is required before deriving etcd_cluster_id", incomplete=True)
    derived = etcd_cluster_id_for(run_id, urls)
    current = spec.get("etcd_cluster_id")
    if current in (None, "", "UNBOUND"):
        spec["etcd_cluster_id"] = derived
    elif current != derived:
        raise ArtifactError(
            "etcd_cluster_id does not match the planned etcd v3.5.17 bootstrap",
            incomplete=True,
        )
    spec["etcd_bootstrap"] = {
        "etcd_version": HWFIRST_ETCD_VERSION,
        "initial_cluster_state": "new",
        "initial_cluster_token": run_id,
        "initial_cluster": ",".join(f"{name}={url}" for name, url in HWFIRST_ETCD_INITIAL_CLUSTER),
    }


def _require_label(value, name: str) -> str:
    if not isinstance(value, str) or _LABEL.fullmatch(value) is None:
        raise ArtifactError(f"{name} must be a [a-z0-9-]{{1,32}} label")
    return value


def _require_uint(value, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ArtifactError(f"{name} must be a positive uint", incomplete=value == "UNBOUND")
    return value


def check_class_policies(spec: dict) -> dict:
    """Operator-supplied class rows. Missing or UNBOUND values stay incomplete."""
    policies = spec.get("class_policies")
    if not isinstance(policies, dict):
        raise ArtifactError("hwfirst class_policies is required", incomplete=True)
    if set(policies) != set(PRODUCTION_CLASSES):
        raise ArtifactError("hwfirst class_policies must cover spark-gb10-128 and m5max-128")
    out = {}
    for name in ("spark-gb10-128", "m5max-128"):
        row = policies[name]
        if not isinstance(row, dict):
            raise ArtifactError(f"class_policies.{name} must be a map")
        if row.get("status") == "UNBOUND" or any(row.get(key) == "UNBOUND" for key in _CLASS_POLICY_UINTS):
            raise ArtifactError(
                f"hwfirst class_policies.{name} is UNBOUND; supply the measured class policy",
                incomplete=True,
            )
        source = row.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ArtifactError(f"class_policies.{name}.source is required")
        cleaned = {
            "source": source.strip(),
            "owner_eligible": row.get("owner_eligible"),
            "block_cap_1x": row.get("block_cap_1x", 0),
            "block_cap_2x": row.get("block_cap_2x", 0),
        }
        if cleaned["owner_eligible"] is not False:
            raise ArtifactError(
                f"class_policies.{name}.owner_eligible stays false until SW03 owner-capacity evidence"
            )
        if cleaned["block_cap_1x"] != 0 or cleaned["block_cap_2x"] != 0:
            raise ArtifactError(f"class_policies.{name} owner block caps stay 0 while owner capacity is unbound")
        for key in _CLASS_POLICY_UINTS:
            cleaned[key] = _require_uint(row.get(key), f"class_policies.{name}.{key}")
        invented = (
            cleaned["measured_tokens_per_s"],
            cleaned["min_vram_bytes"],
            cleaned["microbatch_tokens"],
            cleaned["accumulation"],
        )
        if invented == INVENTED_CLASS_QUALIFIER:
            raise ArtifactError(
                f"class_policies.{name} repeats the cpu/sim invented qualifier tuple; supply measured inputs"
            )
        if name == "spark-gb10-128":
            recipe = row.get("execution_recipe_id", SPARK_FLEX_RECIPE_ID)
            if recipe not in _SPARK_RECIPES:
                raise ArtifactError("spark execution_recipe_id must be a known Spark numerical recipe")
            cleaned["execution_recipe_id"] = recipe
            if cleaned["accumulation"] != SPARK_ACCUMULATION:
                raise ArtifactError(
                    f"spark accumulation must be the measured {SPARK_ACCUMULATION}, got {cleaned['accumulation']}"
                )
            if cleaned["microbatch_tokens"] != SPARK_MICROBATCH_TOKENS:
                raise ArtifactError(
                    f"spark microbatch_tokens must be the measured {SPARK_MICROBATCH_TOKENS}"
                )
        else:
            if "execution_recipe_id" in row:
                raise ArtifactError("m5max-128 has no Spark execution_recipe_id")
            if source.strip() == (policies["spark-gb10-128"].get("source") or "").strip():
                raise ArtifactError("Mac class policy source must not be copied from Spark")
        out[name] = cleaned
    if out["spark-gb10-128"]["accumulation"] == out["m5max-128"]["accumulation"]:
        _independent_accumulation(spec, out)
    return out


def _independent_accumulation(spec, policies):
    """Equal values require original per-class measurements, never a copied count.

    Full run/shape/package/floor binding is checked again by v2._agree_native
    before any signed capability is accepted. This preparation check also
    refuses placeholders; a provenance string is not measurement evidence.
    """
    from mesh.node_supervisor.benchmark import parse_native_evidence
    from mesh.wire.status import DynError
    evidence = spec.get("class_evidence")
    try:
        if not isinstance(evidence, dict):
            raise ValueError
        for name, policy in policies.items():
            raw = evidence[name]
            values = []
            for field in ("hardware", "benchmark"):
                value = raw[field]
                values.append(bytes.fromhex(value.removeprefix("0x")) if isinstance(value, str) else value)
            measured = parse_native_evidence(*values)
            if (measured.binding.capacity_class != name or measured.binding.execution_profile != "production"
                    or measured.accumulation != policy["accumulation"]
                    or measured.microbatch_tokens != policy["microbatch_tokens"]):
                raise ValueError
    except (KeyError, ValueError, TypeError, AttributeError, DynError) as exc:
        raise ArtifactError("Mac accumulation requires independent native class evidence, not a copied Spark count",
                            incomplete=True) from exc


def check_genesis_model(raw) -> dict:
    if not isinstance(raw, dict) or raw.get("status") == "UNBOUND":
        raise ArtifactError("hwfirst genesis_model hashes are UNBOUND", incomplete=True)
    from mesh.wire import ids as _ids

    out = {"provenance": raw.get("provenance")}
    if not isinstance(out["provenance"], str) or not out["provenance"].strip():
        raise ArtifactError("genesis_model.provenance is required")
    out["provenance"] = out["provenance"].strip()
    for key in (
        "packed_ternary_bases_sha256",
        "trunk_shared_sha256",
        "factors_anchors_sha256",
        "optimizer_rng_policy_sha256",
    ):
        value = raw.get(key)
        if isinstance(value, (bytes, bytearray)):
            digest = bytes(value)
        elif isinstance(value, str):
            text = value.strip()
            if text.startswith("0x"):
                text = text[2:]
            try:
                digest = bytes.fromhex(text)
            except ValueError as exc:
                raise ArtifactError(f"genesis_model.{key} is not hex") from exc
        else:
            raise ArtifactError(f"genesis_model.{key} is required", incomplete=True)
        if len(digest) != 32:
            raise ArtifactError(f"genesis_model.{key} must be 32 bytes")
        out[key] = digest
    if len({out[key] for key in out if key != "provenance"}) < 4:
        raise ArtifactError("genesis_model component hashes must be distinct")
    del _ids
    return out


def check_hwfirst(spec: dict) -> None:
    """Production first-run bindings. CPU seals and invented qualifiers are refused."""
    if spec.get("execution_profile") != "production":
        raise ArtifactError("hwfirst execution_profile must be production")
    if spec.get("shape") != FROZEN_SHAPE:
        raise ArtifactError("hwfirst must bind the frozen production shape")
    geo = spec.get("geometry") or {}
    for key, want in FROZEN_GEOMETRY.items():
        if geo.get(key) != want:
            raise ArtifactError(f"hwfirst geometry.{key} must be {want}")
    if type(geo.get("B")) is not int or geo["B"] < 1 or geo["slots"] % geo["B"]:
        raise ArtifactError("hwfirst geometry.B must divide slots")
    if spec.get("corpus", {}).get("seq_len") != FROZEN_SEQ_LEN:
        raise ArtifactError("hwfirst corpus seq_len must be 4096")
    operator = _require_label(spec.get("operator_id"), "operator_id")
    if operator != HWFIRST_OPERATOR_ID:
        raise ArtifactError("hwfirst operator_id is the owner parallax; do not invent extra operators")
    relays = spec.get("relays") or []
    if len(relays) != 3 or not all(row.get("voter") is True for row in relays):
        raise ArtifactError("hwfirst requires three voter relays on ds")
    domains = set()
    operators = set()
    for i, relay in enumerate(relays):
        domain = relay.get("failure_domain")
        if domain != HWFIRST_FAILURE_DOMAIN:
            raise ArtifactError("hwfirst relay failure_domain must be ds; do not invent independent domains")
        domains.add(domain)
        region = _require_label(relay.get("region"), f"relays[{i}].region")
        if not region.startswith("ds"):
            raise ArtifactError("hwfirst relay region must be a label within the ds domain")
        operators.add(operator)
        addrs = relay.get("multiaddrs") or []
        endpoints = relay.get("public_endpoints") or []
        if len(addrs) != 2:
            raise ArtifactError("hwfirst relays must sign both discovery and bulk multiaddrs")
        services = [ep.get("service") for ep in endpoints]
        if sorted(services) != ["bulk", "discovery"]:
            raise ArtifactError("hwfirst public_endpoints must tag discovery and bulk")
        ep_addrs = [ep.get("multiaddr") for ep in endpoints]
        if set(ep_addrs) != set(addrs):
            raise ArtifactError("hwfirst public endpoint addresses must match the node-signed multiaddrs")
    if len(operators) != 1 or len(domains) != 1:
        raise ArtifactError("hwfirst is a single-operator reduced-diversity ds failure domain")
    peer_time = spec.get("peer_time_unix_ms")
    peer_exp = spec.get("peer_expiry_unix_ms")
    if type(peer_time) is not int or type(peer_exp) is not int:
        raise ArtifactError("hwfirst peer lifetime must be uint")
    if peer_exp - peer_time != PEER_LIFETIME_MS:
        raise ArtifactError("hwfirst peer records expire after 10 minutes")
    owner = spec.get("owner_capacity") or {}
    if owner.get("owner_eligible") is True or spec.get("owner_eligible") is True:
        raise ArtifactError("hwfirst must not invent owner eligibility")
    check_class_policies(spec)
    check_genesis_model(spec.get("genesis_model"))
    digest = spec.get("source_digest")
    if digest is None or digest == "UNBOUND":
        raise ArtifactError("hwfirst source_digest is UNBOUND", incomplete=True)
    bind_etcd_cluster(spec)


def check_shape(profile: str, spec: dict) -> None:
    """Frozen fine3 applies to execution_profile=production only.

    cpu/sim on the two hardware classes use the fleet CPU seal geometry.
    A cpu/sim capacity-class set never reaches this branch with an execution profile.
    """
    execution = spec.get("execution_profile")
    if execution in ("cpu", "sim"):
        if spec.get("shape") not in (None, CPU_SHAPE_ID):
            raise ArtifactError(
                f"{execution} spec.shape must be {CPU_SHAPE_ID!r}, got {spec.get('shape')!r}"
            )
        geo = spec.get("geometry") or {}
        for key, want in CPU_GEOMETRY.items():
            if geo.get(key) != want:
                raise ArtifactError(
                    f"{execution} geometry.{key} must be {want} for the fleet CPU seal"
                )
        seq = (spec.get("corpus") or {}).get("seq_len", spec.get("seq_len"))
        if seq is not None and seq != CPU_SEQ_LEN:
            raise ArtifactError(
                f"{execution} corpus seq_len must be {CPU_SEQ_LEN}, got {seq}"
            )
        return
    if profile != "production":
        return
    opt_flag = spec.get("optimized_recipe", False)
    if type(opt_flag) is not bool:
        raise ArtifactError("production spec.optimized_recipe must be boolean")
    ord_flag = spec.get("ordered_reductions", False)
    if type(ord_flag) is not bool:
        raise ArtifactError("production spec.ordered_reductions must be boolean")
    if ord_flag and not opt_flag:
        raise ArtifactError("production spec.ordered_reductions requires optimized_recipe=True")
    if spec.get("join_transport") is not None:
        from mesh.control import schema as _schema
        try:
            listed = _schema.join_transport_features(spec["join_transport"])
        except Exception as exc:
            raise ArtifactError(f"production spec.join_transport: {exc}") from None
        if not listed:
            raise ArtifactError("production spec.join_transport must be absent or name a feature")
    shape = spec.get("shape")
    geo = spec.get("geometry") or {}
    if opt_flag:
        if shape not in S.OPTIMIZED_PRODUCTION_SHAPES:
            raise ArtifactError(
                f"production optimized spec.shape unsupported: {shape!r}"
            )
        want_layers, want_experts = S.OPTIMIZED_PRODUCTION_SHAPES[shape]
        want_geo = {"layers": want_layers, "experts": want_experts, "slots": want_layers * want_experts}
        for key, want in want_geo.items():
            if geo.get(key) != want:
                raise ArtifactError(
                    f"production geometry.{key} must be {want} for {shape}"
                )
    else:
        if shape != FROZEN_SHAPE:
            raise ArtifactError(
                f"production spec.shape must be {FROZEN_SHAPE!r}, got {shape!r}"
            )
        for key, want in FROZEN_GEOMETRY.items():
            if geo.get(key) != want:
                raise ArtifactError(
                    f"production geometry.{key} must be {want} for {FROZEN_SHAPE}"
                )
    if type(geo.get("B")) is not int or geo["B"] < 1 or geo["B"] > geo["slots"]:
        raise ArtifactError("production geometry.B must be supplied in 1..slots by the operator spec")
    seq = spec.get("corpus", {}).get("seq_len", spec.get("seq_len"))
    if seq is not None and seq != FROZEN_SEQ_LEN:
        raise ArtifactError(
            f"production corpus seq_len must be {FROZEN_SEQ_LEN}, got {seq}"
        )


def _versioned_dispatcher(objects):
    """Return validate() only when it can select both v1 and v2.

    RUN_OBJECTS on main is a VersionedSchemas instance, not a dict. Its
    validate() reads record.v. RUN_OBJECT_V2.validate alone rejects v=1, so a
    v2-only schema is not a dispatcher.
    """
    validate = getattr(objects, "validate", None)
    schemas = getattr(objects, "schemas", None)
    if callable(validate) and isinstance(schemas, dict) and 1 in schemas and 2 in schemas:
        return validate
    if isinstance(objects, dict) and 1 in objects and 2 in objects and all(
        hasattr(objects[version], "validate") for version in (1, 2)
    ):
        def _dispatch(body, _objects=objects):
            if not isinstance(body, dict):
                raise ArtifactError("RunObject body must be a map")
            version = body.get("v")
            schema = _objects.get(version)
            if schema is None:
                raise ArtifactError(f"unsupported RunObject version {version!r}")
            return schema.validate(body)
        return _dispatch
    return None


def schema_v2():
    """Return schema's version-aware RunObject validator, or None if it is absent."""
    objects = getattr(S, "RUN_OBJECTS", None)
    dispatcher = _versioned_dispatcher(objects)
    if dispatcher is not None:
        return dispatcher
    v2_only = getattr(getattr(S, "RUN_OBJECT_V2", None), "validate", None)
    for name in (
        "validate_run_object",
        "validate_run_object_versioned",
        "run_object_for_version",
    ):
        fn = getattr(S, name, None)
        if callable(fn) and fn is not v2_only:
            return fn
    return None


def validate_run_object_body(body: dict, *, profile: str) -> dict:
    """Validate a RunObject map. v1 stays on RUN_OBJECT; v2 uses the dispatcher."""
    versioned = schema_v2()
    try:
        if versioned is not None:
            return versioned(body)
        return S.RUN_OBJECT.validate(body)
    except DynError as exc:
        # Rank-1 production is a v2 contract. That gap is incomplete only
        # while the versioned dispatcher has not landed.
        if versioned is None and profile == "production" and body.get("rank_count") == 1:
            raise ArtifactError(
                f"v2 RunObject validation pending schema ({exc})",
                incomplete=True,
                status=getattr(exc.status, "name", None),
            ) from exc
        raise ArtifactError(str(exc), status=getattr(exc.status, "name", None)) from exc
