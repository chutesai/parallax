"""H04 fresh install, restart, key, clock, and kernel identity.

Package digests come from linuxpkg and macpkg. This module does not build images.
"""

from ops.qual.dyn_hardware.spec import Phase, Study

FRESH = Phase(
    "fresh-install",
    "A class package is installed from its own staged manifest.",
    (
        ("package_sha256", "digest"),
        ("install_source", "enum:packaged-command"),
        ("reused_other_class_image", "false"),
        ("built_on_planner", "false"),
    ),
    {"image_build": "not-this-lane", "digest": "UNBOUND"},
    ("Building an image here is FAIL.", "A digest borrowed from the other class is FAIL."),
)
RESTART = Phase(
    "restart",
    "Restart keeps the participant identity and does not reuse another node's volume.",
    (("restart_count", "uint"), ("same_identity", "true"), ("foreign_volume", "false")),
    {"restart_command": "UNBOUND"},
    ("A foreign volume is FAIL.",),
)
KEY = Phase(
    "key",
    "Join tokens and private keys stay off argv and logs.",
    (("token_in_argv", "false"), ("token_in_log", "false"), ("key_mode_private", "true")),
    {"secret_in_plan": False},
    ("Token or key material in argv or logs is FAIL.",),
)
CLOCK = Phase(
    "clock",
    "Production clock is a measured synchronized source, not an injected sim offset.",
    (("synchronized", "true"), ("source", "enum:measured-ntp"), ("injected_sim_offset", "false")),
    {"max_skew": "UNSEALED", "sim_offset_authorizes_prod": False},
    ("An injected sim offset on a production class is FAIL.",),
)
KERNEL = Phase(
    "kernel",
    "Record the accelerator kernel and driver identity that actually ran.",
    (("kernel_id", "nonempty"), ("driver_version", "nonempty"), ("class_id", "enum:spark-gb10-128|m5max-128")),
    {"kernel_id": "UNSEALED", "driver_version": "UNSEALED"},
    ("A planner-filled driver version is FAIL.",),
)

STUDY = Study(
    id="install",
    evidence_label="h04-install",
    audit=("H04",),
    summary="Fresh install, restart, key handling, clock, and kernel identity for both classes.",
    phases=(FRESH, RESTART, KEY, CLOCK, KERNEL),
    distinct_from=("h01-fit", "h05-first-smoke"),
    trainer_policy="per-class-one",
    requires_both_classes=False,
    required_roles=("trainer",),
    adapter_ids=(
        "HW-SPARK-ATTACH", "HW-MLX-ATTACH", "HW-LINUXPKG-MANIFEST", "HW-MACPKG-MANIFEST",
        "HW-ARTIFACT-SEAL", "HW-UPGRADE-HOOK", "HW-PARTICIPANT-CMD",
    ),
    stopping=(
        "Stop INCOMPLETE while the package command or digest is unbound.",
        "Stop FAIL if a secret reaches argv or logs.",
        "Stop FAIL if this planner builds an image, starts a container, or installs a service.",
        "Install evidence is not a throughput or churn seal.",
    ),
)
