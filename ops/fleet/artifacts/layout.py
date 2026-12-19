"""Run-directory filenames, frozen-target labels, and Stage 1 v1 seal defaults.

Consumer lanes (relay, services, m1, hwprep, testenv) read these constants and
CLI_EXAMPLES. There is no hidden test-only release path.
"""
from __future__ import annotations

# Stage 1 B3.4.5 timing (same values as mesh.node_supervisor.seams.DEFAULT_TIMING_MS).

# MESH_DYN_RUN_DIR files consumed by dyn_relay.config.RelayConfig.plan,
# dyn_relay.runtime.RelayRuntime, and dyn_relay.attachment.Session.
RUN_DIR_FILES = (
    "root.pub",
    "run-object.cbor",
    "route-spec.cbor",
    "cluster-genesis.cbor",
    "control-service-cert.cbor",
    "initial-relay-set.cbor",
    "relays.cbor",
    "voters.cbor",
    "attachment.json",
    "corpus-manifest.cbor",
    "corpus-member-table.cbor",
)

TILE_DIR = "tiles"
RECEIPT_FILE = "artifact-hashes.cbor"

FROZEN_SHAPE = "fine3_f7168_k10"
FROZEN_TOKENIZER = "o200k-d1"
FROZEN_SEQ_LEN = 4096
FROZEN_GEOMETRY = {"layers": 22, "experts": 96, "slots": 2112}  # B is operator-supplied
# Trainer _fleet_cpu_seal dimensions. cpu/sim execution profiles are not a third capacity class.
CPU_SHAPE_ID = "fin-cpu-tiny-v1"
CPU_SEQ_LEN = 8
CPU_ADAPTER_RANK = 2
CPU_GEOMETRY = {"layers": 1, "experts": 2, "B": 1, "slots": 2}
PRODUCTION_CLASSES = frozenset({"spark-gb10-128", "m5max-128"})
TEST_PROFILES = frozenset({"cpu", "sim"})
CLASS_ALIASES = {
    "spark": "spark-gb10-128",
    "gb10": "spark-gb10-128",
    "dgx-spark": "spark-gb10-128",
    "m5": "m5max-128",
    "m5max": "m5max-128",
    "mac": "m5max-128",
    "mlx": "m5max-128",
}

ROOT_SIGNED = ("operator-cert", "control-service-cert", "cluster-genesis", "bootstrap-contributors")
OPERATOR_SIGNED = ("role-cert",)
CONTROL_SIGNED = ("run-object", "relay-set", "corpus-manifest", "corpus-member-table", "join-token")
NODE_SIGNED = ("peer-record",)

# Stage 1 v1 RunObject seals from mesh.control.schema._run_object_validate plus
# B3.4.5 timing/limits currently accepted by RUN_OBJECT. Not hardware thresholds.
STAGE1_TIMING = {
    "T_hb": 5000,
    "T_hb_max": 15000,
    "T_rank": 180000,
    "T_coll": 240000,
    "session_ttl": 360000,
    "T_reconnect": 30000,
    "T_seal": 300000,
    "T_ready": 600000,
    "T_stale": 60000,
    "max_skew": 5000,
    "T_observe": 120000,
    "T_open_max": 1800000,
}
STAGE1_LIMITS = {
    "max_txn_ops": 100,
    "max_request_bytes": 1048576,
    "max_value_bytes": 262144,
    "p99_value_bytes": 32768,
    "expert_publish_blocks": 13,
    "orphan_batch_blocks": 13,
    "tile_completion_batch": 9,
    "mailbox_catalog_batch": 8,
    "faa_contributor_batch": 13,
    "heartbeat_batch": 9,
    "projection_batch": 16,
    "replay_window_keys": 256,
    "max_parts_per_range": 60,
    "archive_reserve_keys": 8,
    "at31_sustained_txn_per_s": 100,
    "at31_burst_txn_per_s": 300,
    "at31_burst_window_s": 60,
    "at31_leases": 3000,
    "at31_watches": 128,
    "grant_target_s": 600,
    "young_grant_s": 60,
    "cas_retry_min_ms": 100,
    "cas_retry_max_ms": 5000,
    "store_retry_min_ms": 250,
    "store_retry_max_ms": 10000,
    "rpc_submit_deadline_ms": 5000,
    "rpc_query_deadline_ms": 5000,
    "repair_retry_min_ms": 1000,
    "repair_retry_max_ms": 30000,
    "copy_overlap_max": 3,
    "normal_replicas_min": 2,
    "handoffs_per_donor": 1,
    "adoptions_per_target": 1,
    "placement_moves_per_relay": 2,
    "learner_catchup_ms": 300000,
    "member_api_deadline_ms": 60000,
    "target_retries": 3,
    "active_workflow_budget_ms": 1800000,
}

CLI_EXAMPLES = """
# Production root stays offline. This CLI prepares canonical unsigned bodies and
# later validates returned envelopes. It never takes a production root seed.

python -m ops.fleet.artifacts prepare --spec spec.json --work /var/lib/parallax/ceremony
# Air-gap: sign each pending/*.request.cbor body under parallax/<record>/v1
# (preimage = u16be(len(domain))||domain||body). Write envelopes to signed/<id>.cbor.
python -m ops.fleet.artifacts prepare --work /var/lib/parallax/ceremony
python -m ops.fleet.artifacts assemble --work /var/lib/parallax/ceremony --out /var/lib/parallax/run
python -m ops.fleet.artifacts validate --run-dir /var/lib/parallax/run --now-ms <unix_ms>
python -m ops.fleet.artifacts mint-token --run-dir /var/lib/parallax/run \\
    --node-pubkey /var/lib/parallax/node.pub --issuer-key /var/lib/parallax/control.key \\
    --capacity-class spark-gb10-128 --token-id <hex32> \\
    --not-before-unix-ms <ms> --expiry-unix-ms <ms> --now-ms <ms> \\
    --out /var/lib/parallax/token.cbor

# Run-dir files: root.pub run-object.cbor route-spec.cbor cluster-genesis.cbor
# control-service-cert.cbor initial-relay-set.cbor relays.cbor voters.cbor
# attachment.json corpus-manifest.cbor corpus-member-table.cbor tiles/<cidhex>.bin
""".strip()


class ArtifactError(Exception):
    """Authoring/validation failure. incomplete=True means v2/schema still pending."""

    def __init__(self, message: str, *, incomplete: bool = False, status: str | None = None):
        super().__init__(message)
        self.incomplete = incomplete
        self.status = status
