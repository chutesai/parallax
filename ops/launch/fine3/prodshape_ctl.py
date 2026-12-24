#!/usr/bin/env python3
"""Operator helper for RUN_PRODUCTION_SHAPE.md: the steps of that document an operator would otherwise
type by hand (and get wrong: a rehearsal of the document found ten such places).

It seals nothing itself and starts no role. Subcommands:

``template``     write the production-shape template from a shape's template (the keys production requires)
``offhost-keys`` make the two off-host key pairs of a rehearsal (prints public keys only)
``cpu-inputs``   build the small corpus, validation sets, mix weights and LR schedule of a one-machine CPU proof run
``pins``         install the root public key OUTSIDE the work tree and write the run's public values to an env file
``sync``         copy to a second trusted host exactly the files its roles read (never the CA key, the root seed or
                 a validator seed)
``start``        start ONE trusted role in the background with the pinned root key, a log file and a pid file,
                 and print the exact command line it ran (``restart`` = ``stop``, the same ``start``, ``wait``)
``wait``         wait until a role WORKS (not only until it printed a line) and print one ``READY`` line, else exit 1
``summary``      what a learner and the trunk homes report (read only)
``stop``         end roles by the exact pids in their pid files, with their children
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# files of the work tree a second trusted host's roles (corpus replica, trunk homes, reference worker) read
SYNC_FILES = (
    "cluster_info.json", "prep_info.json", "etcd_info.json", "IMAGE_CLASS", "cluster_public.json",
    "trunk_home_config.json", "trunk_roster.json", "trunk_auth.json", "trunk_genesis_info.json",
    "run/run-object.cbor", "run/cluster-genesis.cbor", "run/control-service-cert.cbor",
    "keys/control-service.pub", "keys/canon-replica.seed", "keys/canon-replica.pub",
    "prodshape_port_base",
)
# `run/` is NOT copied as a directory: after `finalize` its `native-exports` holds the whole model export (100 GiB
# at the launch shape); the three files of it a second host's roles read are named in SYNC_FILES.
SYNC_DIRS = ("pki", "tls", "trunk_home_keys", "trunk_genesis", "canon_stage")
# what only the trunk homes read: left out for a second host that runs none (`sync --without-trunk-homes`)
SYNC_TRUNK_HOME_FILES = ("trunk_home_config.json", "trunk_roster.json", "trunk_auth.json", "trunk_genesis_info.json")
SYNC_TRUNK_HOME_DIRS = ("trunk_home_keys", "trunk_genesis")
# never copied, whatever directory they are in
SYNC_NEVER = ("tls_ca.key", "root.seed", "validator.seed", "control-service.seed", "operator.seed",
              "qualifier.seed", "admission_coordinator.seed", "revocation_operator.seed")


GENESIS_BANK_DIR = "owner_genesis_bank"   # under the work directory; written by `finalize --owner-host-genesis-bank`


def _say(msg: str) -> None:
    print(msg, flush=True)


def _fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"NOT_READY {msg}", flush=True)
    raise SystemExit(1)


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_ca_path(work: Path) -> Path:
    """The run's CA certificate, from prep_info.json (the tool writes pki/tls_ca.crt)."""
    prep = work / "prep_info.json"
    if prep.is_file():
        p = str(((_json(prep).get("pki") or {}).get("ca_cert_path")) or "").strip()
        if p and Path(p).is_file():
            return Path(p)
    return work / "pki" / "tls_ca.crt"


# ----------------------------------------------------------------------------------------------- template
def guard_calibration_keys(shape: str) -> dict | None:
    """The per-shape update_guards keys of the shape's calibration record
    (ops/launch/fine3/guard_calibration/<shape>.json), or None when the shape has no record. A record that
    exists and is not valid is refused."""
    from mesh.control import production_policy as PP

    if not PP.guard_calibration_record_path(shape).is_file():
        return None
    return dict(PP.load_guard_calibration_record(shape, where="template", as_system_exit=True)["update_guards"])


def _record_note(shape: str) -> str:
    from mesh.control import production_policy as PP

    if guard_calibration_keys(shape) is None:
        return "NONE"
    rec = PP.load_guard_calibration_record(shape, where="template", as_system_exit=True)
    return f"scope={rec['scope']},sha256={PP.guard_calibration_record_sha256(shape)}"


def build_template(shape: str, *, tokens_per_step: int, physical_inner_lr_ppm: int | None,
                   checkpoint_min_free_gib: int | None, owner_host_slots: int = 4,
                   relay_count: int = 3, owner_fold_lean: bool = True,
                   physical_window_steps: int | None = None,
                   checkpoint_free: bool = False) -> dict:
    """The shape's template plus every block production requires. The update guards: the named profile
    public_v2, the calibration rule keys production pins True, and the per-shape keys of the shape's
    calibration record (the priors, the window, the physical rate). ``recorded_ledger`` is sealed by the
    document's own --set line, as before.

    A shape WITH a record: the record's values are sealed; ``physical_inner_lr_ppm`` may be given at or above
    the record's and ``physical_window_steps`` only equal to it (anything else is refused, naming the key).
    A shape WITHOUT a record (the small CPU shape of the one-machine proof run): no number is invented; the
    profile's own priors stay, the rate and the window are the ones given, and ``NO_GUARD_CALIBRATION_RECORD``
    is printed: finalize --production refuses such a template by the shape's name."""
    from mesh.control import update_guards as UG
    from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

    tmpl = _json(_REPO / "ops/launch/fine3/templates" / f"{shape}.json")
    # template.join_transport is ALLOWED since an internal lane Spark cold join proof (15.73 GB < 20 GB);
    # seal it by default in the production template.
    tmpl.setdefault("join_transport", "bank-copy-derived+runtime-copies-derived+ternary-mixed")
    guards = UG.public_v2_policy(tokens_per_step=int(tokens_per_step))
    guards.update(UG.GUARD_PRODUCTION_PINNED_RULE_KEYS)
    record = guard_calibration_keys(shape)
    if record is not None:
        if physical_inner_lr_ppm is not None and int(physical_inner_lr_ppm) < record["physical_inner_lr_ppm"]:
            raise SystemExit(f"REFUSED_GUARD_CALIBRATION_MISMATCH: update_guards.physical_inner_lr_ppm={int(physical_inner_lr_ppm)} "
                  f"is below {record['physical_inner_lr_ppm']} of the guard calibration record of shape {shape!r}; "
                  "leave --physical-inner-lr-ppm out (the record's value is sealed) or give the record's value or more")
        if physical_window_steps is not None and int(physical_window_steps) != record["physical_window_steps"]:
            raise SystemExit(f"REFUSED_GUARD_CALIBRATION_MISMATCH: update_guards.physical_window_steps={int(physical_window_steps)} "
                  f"differs from {record['physical_window_steps']} of the guard calibration record of shape {shape!r}; "
                  "leave --physical-window-steps out (the record's value is sealed)")
        guards.update(record)
        # the record's digest, named by the template: a PROVISIONAL record is sealed only by a run that names it
        from mesh.control import production_policy as PP
        tmpl[PP.GUARD_CALIBRATION_DIGEST_KEY] = PP.guard_calibration_record_sha256(shape)
        # ... and the same digest as a sealed field of the run object, beside the values it vouches for
        guards[PP.UG_CALIBRATION_RECORD_KEY] = tmpl[PP.GUARD_CALIBRATION_DIGEST_KEY]
    else:
        _say(f"NO_GUARD_CALIBRATION_RECORD shape={shape}: no ops/launch/fine3/guard_calibration/{shape}.json; the "
             "priors are the profile's own (a 197,120-parameter toy), NOT measured at this shape; a proof run only: "
             "prepare and finalize --production refuse this shape by name")
    if physical_inner_lr_ppm is not None:
        guards["physical_inner_lr_ppm"] = int(physical_inner_lr_ppm)
    if physical_window_steps is not None:
        guards["physical_window_steps"] = int(physical_window_steps)
    tmpl["update_guards"] = UG.validate_policy(guards)
    tmpl["relay_tier_policy"] = {"v": 1, "relay_count": int(relay_count), "classed_admission": True,
                                 "services_archive_prune_retain_revs": 20000,
                                 "store_role_auth": True}
    tmpl["ownership_epochs"] = {"v": 1, "enabled": True}
    canon = tmpl.setdefault("canon", {})
    # production requires at least 2 reports before a corpus block is quarantined (one reporter cannot do it alone)
    canon["corrupt_quarantine_threshold"] = max(2, int(canon.get("corrupt_quarantine_threshold", 2) or 2))
    lth = tmpl["legacy_trunk_home"]
    lth["max_tokens_per_step"] = max(131072, 2 * int(tokens_per_step))
    lth["p1_partial"] = True
    lth["exact_publication"] = True
    lth["relay_keep_checkpoints"] = 1
    lth["relay_keep_absolutes"] = 1
    # What a run that lasts needs (an internal lane): a mirror releases published blobs as the home relay does; a
    # covered offer stays 30 minutes for the independent check's copy (run the check every 5 minutes); a home
    # keeps 512 records a fragment and 262,144 offer ids in memory; the services replay archive is pruned
    # (design ruling 2: ALLOWED, sealed here, not REQUIRED; the grants archive key stays PROOF-ONLY
    # and is not sealed).
    lth["relay_mirror_evict"] = True
    lth["relay_offer_hold_s"] = 1800
    lth["relay_offer_hold_max_mib"] = 20000
    lth["max_retained_records"] = 512
    lth["max_seen_offers"] = 262144
    # design ruling 2: a fragment's checkpoint carries only the guard windows a successor home can
    # still use (without it every fragment checkpoint holds the home's whole window list as decimal text: the
    # relay stores and the homes' memory grew with it); ALLOWED, sealed here, changes no published state.
    lth["guard_windows_live_only"] = True
    if checkpoint_free:
        lth["checkpoint_free"] = True
        for _ck_k in (
            "checkpoint_every_steps",
            "checkpoint_every_tokens",
            "checkpoint_every_seconds",
            "checkpoint_min_free_gib",
            "checkpoint_keep_count",
        ):
            lth.pop(_ck_k, None)
    elif checkpoint_min_free_gib is not None:
        lth["checkpoint_min_free_gib"] = int(checkpoint_min_free_gib)
    # Promoted bounded 5% additive publication (internal.6 & internal.13, real1k_28_additive C1-C7 PASS:
    # 2.353 MB median regular update, 4.59x reduction vs exact, 7.76-9.31 Mbit/s at 60 v/hr, 0 refusals)
    # together with the four aggregate bound keys required by design ruling.
    lth["publication_additive"] = {
        "v": 1,
        "per_block": 205,
        "value_bits": 1,
        "outlier_x8": 32,
        "remainder_cap_x8": 24,
        "remainder_keep_x256": 230,
        "final_exact": 1,
    }
    lth["max_aggregate_rms_ppb"] = 50_000_000
    lth["max_aggregate_abs_ppb"] = 500_000_000
    lth["max_cumulative_rms_ppb"] = 200_000_000
    lth["cumulative_window"] = 24
    # design ruling 3 + internal.13: 8192 MiB/learner-hr exceeds 60 v/hr additive + 1 catch-up (~5,739 MiB/hr)
    # while staying well below the 16,384 MiB/hr production policy ceiling; per-address cap sealed at 30x.
    lth["relay_egress_budget"] = {"v": 1, "mib_per_learner_hour": 8192, "mib_per_address_hour": 8192 * 30, "refuse": True}
    # relay trunk intake caps, REQUIRED in production: one learner may park 4 slots and 256 MiB for one round
    # of one fragment (the relay's own defaults, now sealed); one relay parks at most 2,048 envelopes and 8 GiB
    # for one home. Size the last two to the relay's memory: learners x fragments x one envelope, and no more
    # than half of the relay's memory.
    lth["max_inc_per_learner_round"] = 4
    lth["max_bytes_per_learner_round"] = 4 * 64 * 1024 * 1024
    lth["max_pending_envelopes"] = 2048
    lth["max_pending_bytes"] = 8 * 1024 * 1024 * 1024
    # The owner slots' lean fold is the template's default (ruling 2 with design ruling; the key stays ALLOWED):
    # a slot folds an expert in about a third of the processor time and the bits are the same.
    # max_prepare_pending=32 lets a late or restarted learner catch up 1,920 experts in ~61 steps (~36.6 min at
    # 36 s/step; 480 routed experts in 16 steps / 9.6 min) instead of 961 steps (~9.6 h at the default 2), while
    # capping in-flight prepared memory to <= 32 * 28 MiB (< 0.9 GiB) and keeping step overhead bounded.
    lth["expert_lane_config"] = scale_1k_expert_lane_config(
        open_fleet_sparse_fold=True, poll_auth=True, owner_host_slots=int(owner_host_slots),
        owner_host_fold_lean=bool(owner_fold_lean), max_prepare_pending=32)
    return tmpl


def _cmd_template(a) -> int:
    tmpl = build_template(a.shape, tokens_per_step=a.tokens_per_step, physical_inner_lr_ppm=a.physical_inner_lr_ppm,
                          checkpoint_min_free_gib=a.checkpoint_min_free_gib, owner_host_slots=a.owner_host_slots,
                          owner_fold_lean=(a.owner_fold_lean == "on"),
                          physical_window_steps=a.physical_window_steps,
                          checkpoint_free=bool(getattr(a, "checkpoint_free", False)))
    if a.signed_terms:
        # validator-signed lease terms: `finalize` seals legacy_trunk_home.signed_terms; the run then needs a
        # term signer beside every validator (section 6.6 of the document)
        tmpl["legacy_trunk_home"]["signed_terms"] = True
    for item in a.set or ():
        key, _, raw = item.partition("=")
        cur = tmpl
        parts = key.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = json.loads(raw)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tmpl, indent=2) + "\n", encoding="utf-8")
    ports_of(a.port_base)
    (out.parent / PORT_BASE_FILE).write_text(f"{int(a.port_base)}\n", encoding="utf-8")
    g = tmpl["update_guards"]
    _say(f"TEMPLATE_WRITTEN {out} shape={a.shape} tokens_per_step={g['tokens_per_step']} "
         f"physical_inner_lr_ppm={g['physical_inner_lr_ppm']} physical_window_steps={g.get('physical_window_steps')} "
         f"norm_prior_avg_ppm={g['norm_prior_avg_ppm']} norm_prior_rda_ppm={g['norm_prior_rda_ppm']} "
         f"guard_calibration_record={_record_note(a.shape)} "
         f"owner_host_slots={a.owner_host_slots}"
         + (" signed_terms=true" if a.signed_terms else ""))
    return 0


def _cmd_offhost_keys(a) -> int:
    from mesh.wire import envelope

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("revocation_operator", "admission_coordinator"):
        sp = out / f"{name}.seed"
        if sp.exists():
            _say(f"OFFHOST_KEY_KEPT {name} (already present)")
            continue
        seed = os.urandom(32)
        sp.write_bytes(seed)
        sp.chmod(0o600)
        (out / f"{name}.pub").write_bytes(envelope.pubkey_of_seed(seed))
        _say(f"OFFHOST_KEY_WRITTEN {name} pub={(out / (name + '.pub')).read_bytes().hex()}")
    return 0


def _cmd_cpu_inputs(a) -> int:
    from mesh.runtime.trunk_syncer import zblob
    from ops.launch.fine3.run_canon_cpu_acceptance import build_real_canon_fixture

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fx = build_real_canon_fixture(out / "canon_fixture", out / "val_fixture", blocks_per_member=int(a.blocks_per_member),
                                  tokens_per_block=32768, val_mix_windows=16, val_primary_windows=8)
    (out / "mix_weights.json").write_text(json.dumps(
        {"stage_tokens": int(fx["total_tokens"]),
         "weights": {"fwhq_sel": 0.50, "stackv3_hyg": 0.25, "owm": 0.25}}, indent=2, sort_keys=True) + "\n")
    tmpl = _json(_REPO / "ops/launch/fine3/templates" / f"{a.shape}.json")
    (out / "lr_schedule.json").write_text(json.dumps(tmpl["native_lr_schedule"], indent=2, sort_keys=True) + "\n")
    (out / "cidx").mkdir(exist_ok=True)
    _say(f"CPU_INPUTS_READY dir={out} corpus_tokens={fx['total_tokens']} members={len(fx['members'])} "
         f"zstd_library={zblob.library_identity()}")
    return 0


# ----------------------------------------------------------------------------------------------- pins / sync
def _cmd_pins(a) -> int:
    from mesh.runtime.backbone.tls import cert_der_sha256

    work = Path(a.work_dir).resolve()
    pin_dir = Path(a.pin_dir).resolve()
    if pin_dir == work or work in pin_dir.parents:
        raise SystemExit(f"REFUSED_UNTRUSTED_ROOT_KEY_PATH: the pin directory {pin_dir} is inside the work tree {work}")
    pin_dir.mkdir(parents=True, exist_ok=True)
    root_pin = pin_dir / "root.pub"
    src = work / "trust" / "root.pub"
    if root_pin.exists():
        if root_pin.read_bytes() != src.read_bytes():
            raise SystemExit(f"REFUSED_ROOT_PIN_MISMATCH: {root_pin} exists and differs from this run's root key; "
                             "use a new pin directory per run")
    else:
        shutil.copyfile(src, root_pin)
        root_pin.chmod(0o444)
    ca = run_ca_path(work)
    info = _json(work / "cluster_info.json")
    relay0 = (info.get("relays_meta") or [{}])[0]
    vals = {
        "ROOT_PIN": str(root_pin),
        "TRUST_ROOT_SHA256": hashlib.sha256(root_pin.read_bytes()).hexdigest(),
        "RUN_CA": str(ca),
        "TLS_CA_SHA256": cert_der_sha256(ca.read_bytes()).hex(),
        "ETCD_EPS": ",".join(_json(work / "etcd_info.json")["endpoints"]),
        "RELAY0_CERT": str(info["tls_pki"]["relays"]["0"]["cert_path"]),
        "RELAY0_KEY": str(info["tls_pki"]["relays"]["0"]["key_path"]),
        "RELAY0_EP": f"{relay0.get('public_ip')}:{relay0.get('backbone_port')}",
    }
    for k, v in vals.items():
        if not v or v.endswith(":None") or v.startswith("None:"):
            raise SystemExit(f"REFUSED_EMPTY_VALUE: {k} could not be read from the work tree")
    if a.env_file:
        ef = Path(a.env_file)
        keep = []
        if ef.exists():
            keep = [ln for ln in ef.read_text().splitlines()
                    if not any(ln.startswith(f"export {k}=") for k in vals)]
        ef.write_text("\n".join(keep + [f"export {k}='{v}'" for k, v in vals.items()]) + "\n")
    for k, v in vals.items():
        _say(f"{k}={v}")
    _say(f"PINS_READY root_pin={root_pin} env_file={a.env_file or '-'}")
    return 0


def _per_host_skip(work: Path, host: str):
    """A tree made with per-host certificates (`prepare --per-host-certs-json`): what the copy to ``host`` leaves
    out. The first host's own client pair and corpus pairs, and every other host's directory; ``host`` gets its own
    directory (installed at the paths its launchers read by `_cmd_sync`). None for a tree made before them."""
    from ops.launch.fine3.fleet import hostcerts as _hc

    if not _hc.per_host(work):
        return None
    if not host:
        raise SystemExit("REFUSED: this work tree holds one control store client key and one corpus key per host: name the "
                         "second host as `prepare` was told it (sync --host NAME); without it the copy could only carry "
                         "a key that is not that host's")
    own = (f"{_hc.CC_DIR}/{_hc.HOSTS}/{host}/", f"{_hc.TLS_DIR}/{_hc.HOSTS}/{host}/")
    if not (work / own[0]).is_dir():
        raise SystemExit(f"REFUSED: {work}/{own[0]} is missing: `prepare` issued no certificate for a host named {host!r}")
    first = {f"{_hc.CC_DIR}/{_hc.CC_NAME}{e}" for e in (".crt", ".key")} | {f"{_hc.TLS_DIR}/{n}{e}" for e in (".crt", ".key")
                                                                         for n in (_hc.REPLICA_NAME,)} | {f"{_hc.TLS_DIR}/{_hc.ORIGIN_NAME}.key"}
    others = (f"{_hc.CC_DIR}/{_hc.HOSTS}/", f"{_hc.TLS_DIR}/{_hc.HOSTS}/")
    return lambda rel: rel in first or (rel.startswith(others) and not rel.startswith(own))


def sync_file_list(work: Path, host: str = "", *, trunk_homes: bool = True) -> list[str]:
    """Relative paths a second trusted host needs; the CA private key and every seed but the replica's stay.
    ``trunk_homes=False``: the host runs no trunk home (the corpus replica only): no home key, no trunk genesis.
    ``host``: the second host's name on a tree with per-host certificates (it gets its own pairs and no other's)."""
    from ops.launch.fine3.fleet.keyaudit import second_host_reads as _second_host_reads  # no voter, relay or validator TLS key
    skip = _per_host_skip(work, host)
    out: list[str] = []
    for rel in SYNC_FILES:
        if not trunk_homes and rel in SYNC_TRUNK_HOME_FILES:
            continue
        if (work / rel).is_file():
            out.append(rel)
    for d in SYNC_DIRS:
        if not trunk_homes and d in SYNC_TRUNK_HOME_DIRS:
            continue
        base = work / d
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name not in SYNC_NEVER and _second_host_reads(str(p.relative_to(work))):
                if skip is None or not skip(str(p.relative_to(work))):
                    out.append(str(p.relative_to(work)))
    return sorted(set(out))


def _cmd_sync(a) -> int:
    work = Path(a.work_dir).resolve()
    files = sync_file_list(work, str(getattr(a, "host", "") or ""), trunk_homes=not a.without_trunk_homes)
    bad = [f for f in files if Path(f).name in SYNC_NEVER]
    if bad:
        raise SystemExit(f"REFUSED: the copy list names a key that must not leave this host: {bad}")
    if a.list_only:
        for f in files:
            _say(f)
        return 0
    dest = str(a.to).rstrip("/") + "/"
    lst = work / ".sync_files.txt"
    lst.write_text("\n".join(files) + "\n")
    try:
        cmd = ["rsync", "-a", "--files-from", str(lst), str(work) + "/", dest]
        rc = subprocess.run(cmd).returncode
    finally:
        lst.unlink(missing_ok=True)
    if rc != 0:
        raise SystemExit(f"SYNC_FAILED rsync exit {rc}")
    if getattr(a, "host", ""):
        # the second host's own client and corpus pairs, to the paths its launchers read
        from ops.launch.fine3.fleet import hostcerts as _hc
        for src, dst in _hc.install_pairs(str(a.host)):
            if (work / src).is_file() and subprocess.run(["rsync", "-a", str(work / src), dest + dst]).returncode != 0:
                raise SystemExit(f"SYNC_FAILED could not put {src} at {dst} on the second host")
    _say(f"SYNC_DONE files={len(files)} to={dest} (not copied: {', '.join(SYNC_NEVER[:2])}, validator and operator seeds)")
    return 0


# ----------------------------------------------------------------------------------------------- start / restart
PORT_BASE_DEFAULT = 9600
PORT_BASE_FILE = "prodshape_port_base"   # in the work directory; written by `template --port-base`


def ports_of(base: int) -> dict[str, int]:
    """The seven fixed ports of the trusted roles, derived from one base (9600: 9600 and 9601 for the corpus
    origin and replica, 9701 to 9703 for the admission signers, 9710 for the coordinator, 9720 for the
    public-parameters server)."""
    base = int(base)
    if not 1024 <= base <= 65000:
        raise SystemExit(f"--port-base {base} is not a usable port")
    return {"canon_origin": base, "canon_replica": base + 1, "signer_base": base + 101, "coordinator": base + 110,
            "public_params": base + 120,
            # only in a run that seals signed terms: one term signer per validator (9731 to 9739), and 9741 to
            # 9749 for a signer started again at another address (`--moved`)
            "term_signer_base": base + 131, "term_signer_moved_base": base + 141}


def ports_for(work: Path) -> dict[str, int]:
    """The ports of the run in ``work``: from the base `template --port-base` recorded there, else the default."""
    try:
        return ports_of(int((Path(work) / PORT_BASE_FILE).read_text().strip()))
    except OSError:
        return ports_of(PORT_BASE_DEFAULT)
    except ValueError:
        raise SystemExit(f"{Path(work) / PORT_BASE_FILE} does not hold a port number") from None


PORTS = ports_of(PORT_BASE_DEFAULT)
ROLE_HELP = ("etcd, canon-origin, canon-replica, relays, public-params, admission-signer:<validator id>, "
             "admission-coordinator, ownership-validator:<validator id>, owner-assigner:<validator id>, owner-host, "
             "trunk-homes, reference-worker, term-signer:<validator id> (a run that seals signed terms)")


def _root_pin(a) -> str:
    """The root public key every trusted role is pinned to: a file OUTSIDE the work tree."""
    work = Path(a.work_dir).resolve()
    pin = Path(a.pin_dir).resolve() / "root.pub"
    if work == pin.parent or work in pin.parents:
        raise SystemExit(f"REFUSED_UNTRUSTED_ROOT_KEY_PATH: {pin} is inside the work tree")
    if not pin.is_file():
        raise SystemExit(f"REFUSED_MISSING_PINNED_ROOT_KEY: {pin} does not exist; run `prodshape_ctl.py pins` "
                         "on the ceremony host and copy the pin directory to this host")
    return str(pin)


def admission_leaves(work: Path) -> dict:
    """The admission certificates of the kit (``cluster_info.json`` -> ``tls_pki.admission``), or ``{}``:
    a kit that has them runs the signers and the coordinator over TLS (https URLs)."""
    try:
        pki = json.loads((Path(work) / "cluster_info.json").read_text(encoding="utf-8")).get("tls_pki") or {}
        adm = pki.get("admission")
        return dict(adm) if isinstance(adm, dict) and adm.get("coordinator") else {}
    except (OSError, ValueError, AttributeError):
        return {}


def admission_scheme(work: Path) -> str:
    return "https" if admission_leaves(work) else "http"


# ------------------------------------------------------------------------------- the control store's retention
# What the production shape starts its three voters with. The launcher's own defaults (a raft snapshot every
# 10,000 entries, three hours of history) are sized for short runs: on the first production soak (a hardware run:
# 2,000 raft entries an hour of 99 KB on average, 71 percent of the bytes the head deliveries) a voter kept up
# to 15,000 entries (1.5 GB) in memory and three hours of history (0.6 GB) in its file, and no voter had
# reached its level in five hours. A voter keeps in memory every entry since its last snapshot plus the 5,000
# the store binary always keeps for a follower that lags (not a flag of this binary version); its write-ahead
# log files are deleted only below the newest snapshot; its file holds the history inside the compaction window.
PRODSHAPE_ETCD_SNAPSHOT_COUNT = 1000
PRODSHAPE_ETCD_MAX_WALS = 2
PRODSHAPE_ETCD_COMPACTION_RETENTION = "30m"
# `wait etcd` refuses a control store started with more than this (read from the etcd_info.json the launcher wrote)
PRODSHAPE_ETCD_SNAPSHOT_COUNT_MAX = 2000
PRODSHAPE_ETCD_COMPACTION_RETENTION_MAX_S = 3600


def _duration_s(text: str) -> float:
    """Seconds of a store duration such as 30m, 1h, 45s, 1h30m (a bare number is hours, as the store reads it)."""
    text = str(text).strip()
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return float(text) * 3600.0
    parts = re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", text)
    if not parts or "".join(n + u for n, u in parts) != text:
        raise SystemExit(f"REFUSED_ETCD_STORAGE_FLAG: {text!r} is not a duration such as 30m")
    return sum(float(n) * {"h": 3600.0, "m": 60.0, "s": 1.0}[u] for n, u in parts)


def control_store_retention_args(a) -> list[str]:
    """The retention flags `start etcd` hands to the launcher: the production shape's values unless the operator
    gave others (which `wait etcd` then judges)."""
    snap = int(getattr(a, "etcd_snapshot_count", None) or PRODSHAPE_ETCD_SNAPSHOT_COUNT)
    wals = int(getattr(a, "etcd_max_wals", None) or PRODSHAPE_ETCD_MAX_WALS)
    keep = str(getattr(a, "etcd_auto_compaction_retention", None) or PRODSHAPE_ETCD_COMPACTION_RETENTION)
    if not 100 <= snap <= 100000:
        raise SystemExit(f"REFUSED_ETCD_STORAGE_FLAG: --etcd-snapshot-count {snap} must be 100..100000")
    if not 1 <= wals <= 64:
        raise SystemExit(f"REFUSED_ETCD_STORAGE_FLAG: --etcd-max-wals {wals} must be 1..64")
    if not 5.0 <= _duration_s(keep) <= 86400.0:
        raise SystemExit(f"REFUSED_ETCD_STORAGE_FLAG: --etcd-auto-compaction-retention {keep!r} must be 5s..24h")
    return ["--snapshot-count", str(snap), "--max-wals", str(wals),
            "--auto-compaction-mode", "periodic", "--auto-compaction-retention", keep]


def control_store_retention_verdict(info: dict) -> list[str]:
    """What is wrong with the retention a control store was started with (its etcd_info.json), for a run that
    is to last: empty when it is inside the production shape's bounds."""
    bad: list[str] = []
    snap = info.get("snapshot_count")
    if not isinstance(snap, int) or snap > PRODSHAPE_ETCD_SNAPSHOT_COUNT_MAX:
        bad.append(f"snapshot_count={snap!r} (at most {PRODSHAPE_ETCD_SNAPSHOT_COUNT_MAX}: a voter keeps every entry "
                   f"since its last snapshot in memory and every log file since it on disk)")
    mode, keep = info.get("auto_compaction_mode"), info.get("auto_compaction_retention")
    try:
        keep_s = _duration_s(keep) if mode == "periodic" else None
    except SystemExit:
        keep_s = None
    if mode != "periodic" or keep_s is None or keep_s > PRODSHAPE_ETCD_COMPACTION_RETENTION_MAX_S:
        bad.append(f"auto_compaction={mode!r}:{keep!r} (periodic, at most {PRODSHAPE_ETCD_COMPACTION_RETENTION_MAX_S} s "
                   f"of history: the voters' files hold every write inside it)")
    return bad


def role_command(role: str, a) -> tuple[str, list[str], dict[str, str], list[str]]:
    """(pid/log name, argv, extra environment, environment names to remove) of one trusted role."""
    work = Path(a.work_dir).resolve()
    py = sys.executable
    lc = str(_REPO / "ops/launch/fine3/launch_common.py")
    kind, _, arg = role.partition(":")
    env: dict[str, str] = {}
    drop: list[str] = []
    PORTS = ports_for(work)   # noqa: N806 - the run's ports (the default set unless the template step recorded a base)
    if kind == "etcd":
        drop = ["GOMEMLIMIT", "GOGC"]
        argv = [py, "-u", lc, "etcd", "--work-dir", str(work), "--etcd", str(a.etcd), "--voter-hosts", str(a.voter_host),
                "--duration-s", "0", *control_store_retention_args(a)]
        return "etcd", argv, env, drop
    pin = _root_pin(a)
    if kind == "canon-origin":
        argv = [py, "-u", lc, "canon-server", "--work-dir", str(work), "--root-pub", pin,
                "--host", "0.0.0.0", "--port", str(PORTS["canon_origin"])]
        # the cap of the on-disk index cache (the corpus server's default is 40 GiB): given when the cache
        # directory is shared with earlier runs and holds more than the default, so that nothing is evicted
        if getattr(a, "cidx_max_bytes", None):
            argv += ["--cidx-max-bytes", str(int(a.cidx_max_bytes))]
        return "canon_origin", argv, env, drop
    if kind == "canon-replica":
        return "canon_replica", [py, "-u", lc, "canon-replica", "--work-dir", str(work), "--root-pub", pin,
                                 "--upstream-url", f"https://{a.host_a}:{PORTS['canon_origin']}",
                                 "--host", "0.0.0.0", "--port", str(PORTS["canon_replica"])], env, drop
    if kind == "relays":
        env["MALLOC_ARENA_MAX"] = "2"
        # --auto-resume (the launcher signs the re-entry record after an outage of ALL relays with the run's root
        # seed) is PROOF-ONLY: the launcher of a production run refuses it (policy row flag.relays.auto_resume).
        # A production run's launcher supervises its relays and nothing more; after an outage of all relays the
        # operator issues the record (production_launch.py authorize-blackout-resume).
        resume = [] if _is_production_run(work) else ["--auto-resume"]
        return "relays", [py, "-u", lc, "relays", "--work-dir", str(work), "--root-pub", pin, "--supervise",
                          *resume, "--duration-s", "0"], env, drop
    if kind == "public-params":
        info = _json(work / "cluster_info.json")
        r0 = info["tls_pki"]["relays"]["0"]
        return "public_params", [py, "-u", "-m", "ops.launch.fine3.public_params", "--bind-host", "0.0.0.0",
                                 "--port", str(PORTS["public_params"]),
                                 "--run-object", str(work / "run/run-object.cbor"), "--root-pub", pin,
                                 "--tls-ca", str(run_ca_path(work)), "--tls-cert", str(r0["cert_path"]),
                                 "--tls-key", str(r0["key_path"]),
                                 "--cluster-public", str(work / "cluster_public.json"),
                                 "--admission-url", f"{admission_scheme(work)}://{a.host_a}:{PORTS['coordinator']}"], env, drop
    if kind == "admission-signer":
        idx = _validator_index(arg)
        return f"admission_signer_{arg}", [py, "-u", lc, "admission-signer", "--work-dir", str(work), "--root-pub", pin,
                                            "--validator-id", arg, "--validator-dir", str(work / "validator_keys" / arg),
                                            "--bind", "127.0.0.1", "--port", str(PORTS["signer_base"] + idx)], env, drop
    if kind == "term-signer":
        # One validator's part of the term authority (sealed legacy_trunk_home.signed_terms). `--moved`: the
        # signer comes back at ANOTHER address and WITHOUT the record file of the host it ran on (a validator
        # host replaced): it starts recovering and signs nothing until it holds the other validators' floors.
        idx = _validator_index(arg)
        moved = bool(getattr(a, "moved", False))
        port = PORTS["term_signer_moved_base" if moved else "term_signer_base"] + idx
        argv = [py, "-u", lc, "term-signer", "--work-dir", str(work), "--root-pub", pin, "--validator-id", arg,
                "--validator-dir", str(work / "validator_keys" / arg)]
        if moved:
            argv += ["--state-file", str(work / "validator_keys" / arg / "term_signer_moved" / "terms.json")]
        if str(a.host_a) in ("127.0.0.1", "localhost"):
            argv += ["--bind", "127.0.0.1", "--port", str(port)]
        else:
            # homes on another host reach it at host A's address (plain HTTP: every question and answer is signed)
            argv += ["--bind", "0.0.0.0", "--port", str(port), "--advertise-url", f"http://{a.host_a}:{port}"]
        return f"term_signer_{arg}", argv, env, drop
    if kind == "admission-coordinator":
        argv = [py, "-u", lc, "admission-coordinator", "--work-dir", str(work), "--root-pub", pin,
                "--coordinator-seed-file", str(work / "offhost_keys/admission_coordinator.seed")]
        ids = [v.strip() for v in str(getattr(a, "validator_ids", "") or "").split(",") if v.strip()]
        # the signers the coordinator asks: the first N validators, or exactly the ids named (after a validator
        # was replaced under rotation the set is no longer val-00 .. val-0(N-1))
        for i in ([_validator_index(v) for v in ids] if ids else range(int(a.validators))):
            argv += ["--validator-url", f"{admission_scheme(work)}://127.0.0.1:{PORTS['signer_base'] + i}"]
        argv += ["--bind", "0.0.0.0", "--port", str(PORTS["coordinator"])]
        return "admission_coordinator", argv, env, drop
    if kind == "ownership-validator":
        _validator_index(arg)
        return f"ownership_validator_{arg}", [py, "-u", lc, "ownership-validator", "--work-dir", str(work),
                                              "--root-pub", pin, "--validator-id", arg,
                                              "--validator-dir", str(work / "validator_keys" / arg)], env, drop
    etcd_eps = ",".join(_json(work / "etcd_info.json")["endpoints"])
    if kind == "owner-assigner":
        _validator_index(arg)
        allowed = work / "owner_hosts_allowed.txt"
        if not allowed.is_file():
            raise SystemExit(f"{allowed} is missing: run `prodshape_ctl.py owner-host-key` first")
        return f"owner_assigner_{arg}", [py, "-u", "-m", "mesh.runtime.expert_owner_hosts", "assign",
                                         "--run-object", str(work / "run/run-object.cbor"), "--etcd", etcd_eps,
                                         "--work-dir", str(work), "--root-pub", pin,
                                         "--validator-key-dir", str(work / "validator_keys" / arg),
                                         "--allowed-hosts", str(allowed),
                                         "--status-out", str(work / f"owner_assigner_{arg}.status.json")], env, drop
    if kind == "owner-host":
        # The experts' first versions: the genesis bank `finalize --owner-host-genesis-bank` wrote and sealed.
        # The owner host itself refuses a bank that is not the sealed one, and any bank when none is sealed.
        bank = work / GENESIS_BANK_DIR
        below = int(getattr(a, "owner_slots_below", 0) or 0)   # 0: a worker for every slot the map gives this host
        return "owner_host_0", [py, "-u", "-m", "mesh.runtime.expert_owner_host", "host",
                                "--run-object", str(work / "run/run-object.cbor"), "--etcd", etcd_eps,
                                "--cluster-dir", str(work), "--root-pub", pin, "--relay-region", "r0",
                                "--host-key-dir", str(work / "owner_host_0/key"),
                                "--state-dir", str(work / "owner_state_shared"),
                                "--work-dir", str(work / "owner_host_0/work"), "--threads", "4",
                                # every journal file is kept: `check-folds` recomputes every fold from the first
                                # version (the default drops the files a checkpoint covers)
                                "--journal-history", "keep", "--genesis-bank", str(bank),
                                *(["--slots-below", str(below)] if below > 0 else [])], env, drop
    if kind == "trunk-homes":
        env["MALLOC_ARENA_MAX"] = "2"
        (work / "reference_spool").mkdir(exist_ok=True)
        return "trunk_homes", [py, "-u", lc, "trunk-home", "--work-dir", str(work), "--root-pub", pin,
                               "--home-index", "all", "--resume", "auto", "--threads", "4", "--supervise",
                               "--reference-spool", str(work / "reference_spool"), "--duration-s", "0"], env, drop
    if kind == "reference-worker":
        (work / "reference_spool").mkdir(exist_ok=True)
        cmd = [py, "-u", "-m", "mesh.guards.reference_worker",
               "--spool-root", str(work / "reference_spool"), "--backend", str(a.reference_backend),
               "--status-out", str(work / "reference_worker.status.json")]
        if str(a.reference_backend) == "native_cpu":
            cmd.extend(["--work-dir", str(work), "--workers", "6", "--threads", "2"])
            ca = run_ca_path(work)
            if ca.is_file():
                env["MESH_GRPC_TLS"] = "1"
                env["MESH_GRPC_TLS_CA"] = str(ca)
                env["MESH_CANON_TLS_CA"] = str(ca)
            env.setdefault("OMP_NUM_THREADS", "2")
            env.setdefault("MESH_HOST_MEMORY_RECLAIM", "0")
        return "reference_worker", cmd, env, drop
    raise SystemExit(f"unknown role {role!r}; roles: {ROLE_HELP}")


def _is_production_run(work: Path) -> bool:
    """True when the sealed run object of the work tree carries the production marker. A tree whose run object
    cannot be read counts as a proof run here: its roles refuse a proof-only flag themselves if it is not."""
    try:
        return bool(_sealed_run_object(work).get("production_launch"))
    except Exception:  # noqa: BLE001 - no run object yet, or not readable
        return False


DOC_ROLES = ("etcd", "canon-origin", "canon-replica", "relays", "public-params", "admission-signer:val-00",
             "admission-coordinator", "ownership-validator:val-00", "owner-assigner:val-00", "owner-host", "trunk-homes",
             "reference-worker", "term-signer:val-00")


def documented_commands() -> list[str]:
    """The command line `start <role>` runs for every role, with the run's own values written as the
    document's variables: the appendix of RUN_PRODUCTION_SHAPE.md is this list (a test holds the two equal)."""
    import tempfile
    from types import SimpleNamespace

    out: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        work = Path(td).resolve() / "work"
        pins = Path(td).resolve() / "pins"
        for d in (work / "run", work / "pki", pins):
            d.mkdir(parents=True)
        (pins / "root.pub").write_bytes(b"0" * 32)
        (work / "owner_hosts_allowed.txt").write_text("00\n")
        (work / "pki" / "tls_ca.crt").write_text("x")
        (work / "cluster_info.json").write_text(json.dumps(
            {"tls_pki": {"relays": {"0": {"cert_path": "$RELAY0_CERT", "key_path": "$RELAY0_KEY"}},
                         # a finalized TLS kit holds the admission leaves, so these roles speak https
                         "admission": {"coordinator": {"cert_path": "$COORD_CERT", "key_path": "$COORD_KEY"}}}}))
        (work / "etcd_info.json").write_text(json.dumps({"endpoints": ["$ETCD_EPS"]}))
        a = SimpleNamespace(work_dir=str(work), pin_dir=str(pins), host_a="$HOST_A", etcd="$ETCD", voter_host="$HOST_A_LAN",
                            validators=3, reference_backend="$REFERENCE_BACKEND", moved=False, validator_ids="")
        for role in DOC_ROLES:
            _name, argv, env, _drop = role_command(role, a)
            line = " ".join(argv)
            for real, var in ((str(pins / "root.pub"), "$ROOT_PIN"), (str(work), "$WORK"), (str(pins), "$PIN_DIR"),
                              (sys.executable, "$PY"), (str(_REPO) + "/", "")):
                line = line.replace(real, var)
            pre = "".join(f"{k}={v} " for k, v in sorted(env.items()))
            out.append(f"{role}: {pre}{line}")
    return out


def _cmd_doc_commands(_a) -> int:
    for line in documented_commands():
        _say(line)
    return 0


def _validator_index(vid: str) -> int:
    m = re.fullmatch(r"val-(\d\d)", vid or "")
    if not m:
        raise SystemExit(f"a validator id like val-00 is required, got {vid!r}")
    return int(m.group(1))


LOG_NAMES = {"etcd": "etcd_launcher", "relays": "relays_launcher", "trunk_homes": "trunk_homes_launcher"}


def _cmd_start(a) -> int:
    work = Path(a.work_dir).resolve()
    name, argv, extra, drop = role_command(a.role, a)
    pf = work / f"{name}.pid"
    if _alive(pf):
        raise SystemExit(f"REFUSED_ALREADY_RUNNING: {a.role} runs as pid {pf.read_text().strip()} ({pf}); "
                         f"use `restart` to replace it")
    env = dict(os.environ)
    for k in drop:
        env.pop(k, None)
    env.update(extra)
    env["PYTHONPATH"] = str(_REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log = work / f"{LOG_NAMES.get(name, name)}.log"
    shown = " ".join(f"{k}={v}" for k, v in sorted(extra.items()))
    _say(f"START {a.role}: {shown + ' ' if shown else ''}{' '.join(argv)} > {log}")
    with open(log, "wb") as fh, open(os.devnull, "rb") as nul:
        proc = subprocess.Popen(argv, cwd=str(_REPO), env=env, stdin=nul, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
    pf.write_text(f"{proc.pid}\n")
    _say(f"STARTED {a.role} pid={proc.pid} pid_file={pf}")
    return 0


def _cmd_restart(a) -> int:
    work = Path(a.work_dir).resolve()
    name = role_command(a.role, a)[0]
    pf = work / f"{name}.pid"
    pids = stop_pid_file(pf) if pf.is_file() else []
    _say(f"STOPPED {a.role} pids={pids}")
    pf.unlink(missing_ok=True)
    return _cmd_start(a)


def _cmd_owner_host_key(a) -> int:
    work = Path(a.work_dir).resolve()
    kd = work / "owner_host_0" / "key"
    for d in (kd, work / "owner_host_0" / "work", work / "owner_state_shared"):
        d.mkdir(parents=True, exist_ok=True)
    out = subprocess.run([sys.executable, "-u", "-m", "mesh.runtime.expert_owner_host", "keygen", "--host-key-dir", str(kd)],
                         cwd=str(_REPO), env=dict(os.environ, PYTHONPATH=str(_REPO), PYTHONDONTWRITEBYTECODE="1"),
                         capture_output=True, text=True)
    pub = out.stdout.strip().splitlines()[-1].strip() if out.stdout.strip() else ""
    if out.returncode != 0 or not re.fullmatch(r"[0-9a-f]{64}", pub):
        raise SystemExit(f"owner host keygen failed (exit {out.returncode}): {out.stderr[-400:]}")
    allowed = work / "owner_hosts_allowed.txt"
    have = allowed.read_text().split() if allowed.is_file() else []
    if pub not in have:
        allowed.write_text("\n".join(have + [pub]) + "\n")
    _say(f"OWNER_HOST_KEY_READY pub={pub} allowed_file={allowed} hosts_allowed={len(set(have + [pub]))}")
    return 0


# ----------------------------------------------------------------------------------------------- wait
def _alive(pid_file: Path) -> bool:
    try:
        os.kill(int(pid_file.read_text().strip()), 0)
        return True
    except (OSError, ValueError):
        return False


def adopt_sealed_kex(work: Path) -> str:
    """Put this tool's own TLS clients under the kit's sealed ``transport_security.pq_kex``.

    Read from the finalized run object of the work directory; before ``finalize`` there is none
    and nothing changes. With ``required`` a probe refuses a classical-only endpoint by name.
    """
    from mesh.runtime.backbone import tls as btls

    return btls.adopt_sealed_pq_kex_from_work_dir(work)


def _http_ok(url: str, *, ca: Path | None = None, timeout: float = 5.0,
             client: tuple[str, str] | None = None) -> tuple[bool, str]:
    try:
        ctx = None
        if url.startswith("https://"):
            ctx = ssl.create_default_context(cafile=str(ca))
            if client is not None:
                ctx.load_cert_chain(certfile=client[0], keyfile=client[1])
            from mesh.runtime.backbone import pq_kex
            pq_kex.apply_to_context(ctx, what=f"readiness probe of {url}")
        with urllib.request.urlopen(url, timeout=timeout, context=ctx) as r:
            return (r.status == 200), r.read(400).decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - reported to the operator
        return False, f"{type(exc).__name__}: {exc}"


def _until(deadline: float, check, what: str):
    last = ""
    while True:
        ok, last = check()
        if ok:
            return last
        if time.monotonic() > deadline:
            _fail(f"{what}: {last}")
        time.sleep(1.0)


def _log_has(path: Path, text: str, count: int = 1) -> tuple[bool, str]:
    try:
        body = path.read_text(errors="replace")
    except OSError as exc:
        return False, f"{path.name}: {exc}"
    n = body.count(text)
    tail = body.strip().splitlines()[-1][:300] if body.strip() else "(empty log)"
    return n >= count, f"{path.name} has {n} of {count} '{text}'; last line: {tail}"


def _cmd_wait(a) -> int:
    work = Path(a.work_dir).resolve()
    adopt_sealed_kex(work)
    dl = time.monotonic() + float(a.timeout_s)
    role = a.role
    ca = run_ca_path(work) if (work / "prep_info.json").exists() or (work / "pki").exists() else None

    def need_pid(name: str):
        if not _alive(work / f"{name}.pid"):
            _fail(f"{role}: the process of {work / (name + '.pid')} is not running; see {work / (name + '.log')}")

    if role == "etcd":
        _until(dl, lambda: _log_has(work / "etcd_launcher.log", "ETCD_READY"), role)
        d = _json(work / "etcd_info.json")
        if int(d["cluster_id_hex"], 16) == 0 or not all(e.startswith("https://") for e in d["endpoints"]):
            _fail(f"etcd: cluster id zero or a plaintext endpoint in etcd_info.json: {d}")
        bad = control_store_retention_verdict(d)
        if bad and not getattr(a, "allow_unbounded_control_store", False):
            _fail("etcd: the control store was started with a retention that does not hold for a long run: "
                  + "; ".join(bad) + ". Start it with `prodshape_ctl.py start etcd` (it passes the production "
                  "shape's values) or, for a short proof run only, wait with --allow-unbounded-control-store")
        _say(f"READY etcd cluster_id={d['cluster_id_hex']} endpoints={d['endpoints']} "
             f"snapshot_count={d.get('snapshot_count')} max_wals={d.get('max_wals')} "
             f"auto_compaction={d.get('auto_compaction_mode')}:{d.get('auto_compaction_retention')}"
             + (" RETENTION_NOT_FOR_A_LONG_RUN" if bad else ""))
    elif role == "canon":
        for url in [u.strip().rstrip("/") for u in a.urls.split(",") if u.strip()]:
            _until(dl, lambda u=url: _http_ok(u + "/healthz", ca=ca), f"canon {url}/healthz")
            _say(f"READY canon {url} /healthz 200 (serving of blocks is checked by verify-canon-servers)")
    elif role == "relays":
        need_pid("relays")
        n = len(_json(work / "cluster_info.json").get("relays_meta") or [])

        def chk_relays():
            ok, why = _log_has(work / "relays_launcher.log", "RELAYS_READY")
            if not ok and not _alive(work / "relays.pid"):
                _fail(f"relays: the launcher has ended: {why}")
            return ok, why
        _until(dl, chk_relays, role)
        line = [ln for ln in (work / "relays_launcher.log").read_text(errors="replace").splitlines() if "RELAYS_READY" in ln][-1]
        need_pid("relays")
        _say(f"READY relays count={n} {line.strip()[:200]}")
    elif role == "public-params":
        from ops.launch.fine3.public_params import fetch_and_verify_public_params

        def chk():
            try:
                got = fetch_and_verify_public_params([a.url], trust_root_sha256=a.trust_root_sha256,
                                                     tls_ca_sha256=a.tls_ca_sha256)
            except Exception as exc:  # noqa: BLE001
                return False, f"{type(exc).__name__}: {exc}"
            cp = got["cluster_public"]
            miss = [k for k in ("bootstraps", "relays", "root_pub_sha256", "admission_url") if not cp.get(k)]
            if miss:
                return False, f"served cluster_public lacks {miss}: a learner cannot join from it"
            return True, f"bootstraps={len(cp['bootstraps'])} admission_url={cp['admission_url']}"
        _say(f"READY public-params {a.url} verified under both pins; {_until(dl, chk, role)}")
    elif role == "admission":
        # https (a TLS kit): the run CA is trusted, and the coordinator's client certificate is shown
        # because the validator signers refuse every caller without it
        _adm_work = Path(a.work_dir).resolve()
        _adm_cli = admission_leaves(_adm_work).get("coordinator_client") or {}
        _adm_pair = ((str(_adm_cli["cert_path"]), str(_adm_cli["key_path"]))
                     if _adm_cli.get("cert_path") and _adm_cli.get("key_path") else None)
        for url in [u.strip().rstrip("/") for u in a.urls.split(",") if u.strip()]:
            _until(dl, lambda u=url: _http_ok(u + "/healthz", ca=run_ca_path(_adm_work), client=_adm_pair),
                   f"admission {url}/healthz")
            _say(f"READY admission {url} /healthz 200")
    elif role == "ownership-validators":
        ids = [v.strip() for v in a.validators.split(",") if v.strip()]
        for vid in ids:
            need_pid(f"ownership_validator_{vid}")
            _until(dl, lambda v=vid: _log_has(work / f"ownership_validator_{v}.log", "VALIDATOR_READY"), f"{role} {vid}")
            need_pid(f"ownership_validator_{vid}")
        _say(f"READY ownership-validators {','.join(ids)} (each printed VALIDATOR_READY and is running)")
    elif role == "owner-hosts":
        ids = [v.strip() for v in a.validators.split(",") if v.strip()]
        slots = int(a.slots)

        # An assigner counts the maps IT published since IT started: after a restart of the assigner that
        # published the map nobody's count says so any more. The first successful wait records who published
        # it; a later wait takes that record (the slot workers' registration below is refused by the relays
        # unless the map names their host).
        map_mark = work / "prodshape_owner_map_published.json"

        def chk_map():
            pub = []
            for vid in ids:
                try:
                    st = _json(work / f"owner_assigner_{vid}.status.json")
                except (OSError, ValueError):
                    continue
                if int(st.get("maps_published", 0) or 0) >= 1:
                    pub.append(vid)
            if pub:
                map_mark.write_text(json.dumps({"published_by": pub}) + "\n")
                return True, f"map published by {pub}"
            try:
                earlier = _json(map_mark)["published_by"]
            except (OSError, ValueError, KeyError):
                return False, "map published by no assigner yet"
            return True, f"map published earlier by {earlier} (an assigner counts only since its own start)"
        m = _until(dl, chk_map, "owner-hosts map")

        def chk_slots():
            got = []
            for s in range(slots):
                ok, _ = _log_has(work / a.host_dir / "work" / f"slot_{s:04d}.log", "] READY relay=", int(a.ready_count))
                if ok:
                    got.append(s)
            return len(got) == slots, (f"slot workers registered at a relay ({a.ready_count} time(s) in their "
                                       f"logs): {got} of {slots}")
        need_pid(a.host_dir)
        s = _until(dl, chk_slots, "owner-hosts slots")
        need_pid(a.host_dir)
        _say(f"READY owner-hosts {m}; {s}")
    elif role == "trunk-homes":
        need_pid("trunk_homes")
        _until(dl, lambda: _log_has(work / "trunk_homes_launcher.log", "TRUNK_HOMES_READY"), role)
        n_homes = len(_json(work / "trunk_home_config.json")["homes"])
        for pos in range(n_homes):
            def chk(pos=pos):
                # read again at every look: the launcher writes a home's new status port here when the port
                # finalize allocated was taken by another process before the home started
                cfg = _json(work / "trunk_home_config.json")
                return _home_status_started(cfg, cfg["homes"][pos])
            _until(dl, chk, f"trunk home {pos}")
        homes = _json(work / "trunk_home_config.json")["homes"]
        _say(f"READY trunk-homes count={len(homes)} status_ports={[int(h['status_port']) for h in homes]} started=true")
    elif role == "reference-worker":
        need_pid("reference_worker")
        _until(dl, lambda: ((work / "reference_worker.status.json").is_file(), "no reference_worker.status.json yet"), role)
        st = _json(work / "reference_worker.status.json")
        _say(f"READY reference-worker backend={st.get('backend')} (a backend that is not implemented checks nothing: "
             f"guards layers 3 and 4 stay open)")
    elif role in ("term-signers", "term-grants"):
        # The term authority of a run that seals signed terms. `term-signers`: every named validator's signer
        # runs, printed TERM_SIGNER_READY (and TERM_SIGNER_RECOVERED when it started without its record file),
        # and its SIGNED address record in the control store verifies. `term-grants`: every fragment has a
        # grant signed by a quorum of the validators that names a sealed home key (the homes lead under grants).
        ids = [v.strip() for v in a.validators.split(",") if v.strip()]
        lc = str(_REPO / "ops/launch/fine3/launch_common.py")
        out_json = work / "term_status.json"

        def status(extra=()):
            cmd = [sys.executable, "-u", lc, "term-status", "--work-dir", str(work), "--root-pub", _root_pin(a),
                   "--json-out", str(out_json), *extra]
            got = subprocess.run(cmd, cwd=str(_REPO), capture_output=True, text=True,
                                 env=dict(os.environ, PYTHONPATH=str(_REPO), PYTHONDONTWRITEBYTECODE="1"))
            line = ([ln for ln in got.stdout.splitlines() if ln.startswith("TERM_STATUS")] or [""])[-1]
            return got.returncode, line or (got.stderr.strip().splitlines() or ["(no output)"])[-1][:300]

        if role == "term-signers":
            def chk_signers():
                for vid in ids:
                    if not _alive(work / f"term_signer_{vid}.pid"):
                        _fail(f"{role}: the process of {work / f'term_signer_{vid}.pid'} is not running; see "
                              f"{work / f'term_signer_{vid}.log'}")
                    log = work / f"term_signer_{vid}.log"
                    ok, why = _log_has(log, "TERM_SIGNER_READY")
                    if not ok:
                        return False, why
                    body = log.read_text(errors="replace")
                    if "recovering=true" in body and "TERM_SIGNER_RECOVERED" not in body:
                        return False, f"{vid} is recovering: it signs nothing until it holds the other validators' floors"
                rc, line = status()
                if rc != 0:
                    return False, line
                have = _json(out_json)["signer_addresses"]
                miss = [v for v in ids if v not in have]
                return not miss, (f"signed address records of {sorted(have)}" if not miss else f"no signed address record of {miss}")
            _say(f"READY term-signers {','.join(ids)} running, none recovering; {_until(dl, chk_signers, role)}")
        else:
            before = _json(Path(a.not_before))["grants"] if a.not_before else {}

            def chk_grants():
                rc, line = status(("--require-all-fragments",))
                if rc != 0:
                    return False, line
                now = _json(out_json)["grants"]
                # against an earlier reading: the same home for every fragment, and no term went back
                bad = {f: (g, now.get(f)) for f, g in before.items()
                       if f not in now or now[f]["holder_id"] != g["holder_id"] or now[f]["term"] < g["term"]}
                if bad:
                    _fail(f"term-grants: a fragment changed its home or went back to a lower term: {bad}")
                return True, line
            line = _until(dl, chk_grants, role)
            st = _json(out_json)
            few = {f: g["signers"] for f, g in st["grants"].items() if len(g["signers"]) < int(st["threshold"])}
            if few:
                _fail(f"term-grants: grants with fewer signers than the threshold: {few}")
            _say(f"READY term-grants {line}")
    elif role == "learner-start":
        # A new learner's sidecar asks ONE relay for the run's bundle. When that first contact does not pass
        # (the answer is incomplete, or the sidecar's schema worker does not answer in time on a loaded host:
        # `fetch_rejected` with `WITHHELD` or `closure schema`) the sidecar EXITS and nothing starts it again:
        # the supervisor waits out its boot deadline and ends. The learner's keeper starts the learner again
        # (its command, the same work directory); this check tells the keeper when. Exit 0: the sidecar adopted
        # the run. Exit 3: the sidecar gave up before that and has been gone for SIDECAR_GONE_S (the supervisor
        # itself starts a sidecar again after some failures: it is given that time). Exit 1: anything else.
        lw = Path(a.learner_work).resolve()
        log = lw / "volume/logs/pxp2p.log"

        def chk_start():
            if not _alive(lw / "learner.pid"):
                _fail(f"learner-start: the process of {lw / 'learner.pid'} is not running; see {lw / 'learner.log'}")
            try:
                lines = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
                age = time.time() - log.stat().st_mtime
            except OSError:
                return False, "no sidecar log yet"
            if any('"event":"adopted"' in ln.replace(" ", "") for ln in lines):
                return True, f"the sidecar adopted the run ({len(lines)} log lines)"
            if lines and '"parallax_exit"' in lines[-1] and age >= SIDECAR_GONE_S:
                print(f"NOT_READY learner-start: its sidecar gave up on its first contact and nothing started it again "
                      f"({lines[-1][:200]}); stop the learner and run its command again with the same work directory",
                      flush=True)
                raise SystemExit(3)
            return False, (lines[-1][:200] if lines else "the sidecar wrote nothing yet")
        _say(f"READY learner-start {_until(dl, chk_start, 'learner-start')}")
    elif role == "learner":
        lw = Path(a.learner_work).resolve()

        mark = lw / "prodshape_last_wait_steps"
        need_steps = int(a.min_steps)
        if int(a.more_steps) > 0:
            try:
                need_steps = int(mark.read_text().strip()) + int(a.more_steps)
            except (OSError, ValueError):
                _fail("learner: --more-steps needs an earlier successful `wait learner` on this learner directory")

        def chk():
            c = learner_counts(lw)
            if c["supervisor_exit"]:
                _fail(f"learner: the supervisor ended: {c['supervisor_exit'][:300]}")
            if not _alive(lw / "learner.pid"):
                _fail(f"learner: the process of {lw / 'learner.pid'} is not running; see {lw / 'learner.log'}")
            ok = c["train_steps"] >= need_steps and c["trunk_installs_update"] >= int(a.min_trunk_updates)
            return ok, json.dumps(c, sort_keys=True)
        c = json.loads(_until(dl, chk, f"learner (needs {need_steps} steps)"))
        mark.write_text(f"{c['train_steps']}\n")
        if c["owner_slot_refusals"]:
            _fail(f"learner: its expert lane registration is refused ({c['owner_slot_refusals']} lines name an owner slot)")
        _say(f"READY learner steps={c['train_steps']} trunk_updates={c['trunk_installs_update']} "
             f"owner_slot_refusals=0 expert_degraded_lines={c['expert_degraded']} loss={c['first_last_loss']}")
    else:
        raise SystemExit(f"unknown role {role}")
    return 0


def _home_status_started(cfg: dict, h: dict) -> tuple[bool, str]:
    """One look at one trunk home's status port: started, and that it IS that home (its status document
    names its holder id and the run). Anything else that answers on the port is named as what it is."""
    port, idx = int(h["status_port"]), h.get("home_index")
    not_home = (f"status port {port} is answered by something that is not trunk home {idx}: another process "
                f"holds the port (see the home's log trunk-home-{idx}.log and the STATUS_PORT_TAKEN lines of "
                f"trunk_homes_launcher.log)")
    try:
        body = _status_body(port)
    except urllib.error.HTTPError as exc:
        return False, f"{not_home}; it answers HTTP {exc.code} on /status"
    except Exception as exc:  # noqa: BLE001 - reported to the operator
        return False, f"status port {port}: {type(exc).__name__}: {exc}"
    try:
        st = json.loads(body)
    except ValueError:
        st = None
    if not isinstance(st, dict) or st.get("schema") != "syncer-home-status-v1":
        return False, f"{not_home}; its /status is not a trunk home's status document"
    for key, want in (("holder_id", h.get("holder_id")), ("run_id", cfg.get("run_id"))):
        if want is not None and str(st.get(key)) != str(want):
            return False, (f"status port {port} is answered by a trunk home that is not trunk home {idx} of this run: "
                           f"its {key} is {st.get(key)!r}, not {want!r}")
    return bool(st.get("started")), f"status port {port} started={st.get('started')}"


def _status_body(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=5) as r:
        return r.read().decode("utf-8", "replace")


# ----------------------------------------------------------------------------------------------- summary
def learner_counts(lw: Path) -> dict:
    text = ""
    for p in (lw / "volume/logs/rank0.log", lw / "volume/logs/supervisor.log"):
        try:
            text += p.read_text(errors="replace")
        except OSError:
            pass
    ups = noops = 0
    frags: set = set()
    try:
        for ln in (lw / "volume/trunk_install_journal.jsonl").read_text().splitlines():
            d = json.loads(ln)
            if d.get("kind") == "update":
                ups += 1
                frags.add(d.get("fragment_id"))
            else:
                noops += 1
    except (OSError, ValueError):
        pass
    losses = re.findall(r'NATIVE_TRAIN_STEP \{"batch_id": \d+.*?"loss": ([0-9.]+)', text)
    exit_file = lw / "volume/supervisor_exit.json"
    return {
        "train_steps": len(re.findall("NATIVE_TRAIN_STEP", text)),
        "trunk_installs_update": ups,
        "trunk_installs_noop": noops,
        "trunk_fragments_updated": len(frags),
        "val_evals": len(re.findall("CANON_VAL_EVAL", text)),
        "guard_unverified_work": len(re.findall("guard_unverified_work", text)),
        "expert_degraded": len(re.findall("LEGACY_EXPERT_RELAY_DEGRADED", text)),
        "owner_slot_refusals": len(re.findall("owner_slot_register_refused", text)),
        # the learner dropped an owner slot's expert state as stale (its term against the term it expects)
        "expert_states_dropped_as_stale": len(re.findall("state_stale_term_drop", text)),
        "composer_ids": sorted(set(int(x) for x in re.findall(r'"composer_id": (\d+)', text)))[:8],
        "tracebacks": len(re.findall("Traceback", text)),
        "first_last_loss": [losses[0], losses[-1]] if losses else None,
        "supervisor_exit": _this_learners_exit(lw, exit_file),
    }


def _this_learners_exit(lw: Path, exit_file: Path) -> str | None:
    """The supervisor's exit record, unless it is the PREVIOUS process's: a learner stopped cleanly and started
    again in the same directory keeps the old `supervisor_exit.json`; an exit file older than the pid file of
    a learner that is alive is not this learner's end."""
    try:
        text = exit_file.read_text()[:400]
        pf = lw / "learner.pid"
        if _alive(pf) and exit_file.stat().st_mtime < pf.stat().st_mtime:
            return None
        return text
    except OSError:
        return None


def _walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _walk(v, path + "/" + str(k))
    elif isinstance(o, (int, float, str, bool)) or o is None:
        yield path, o


def _cmd_summary(a) -> int:
    work = Path(a.work_dir).resolve()
    if a.learner_work:
        _say("LEARNER " + json.dumps(learner_counts(Path(a.learner_work).resolve()), sort_keys=True))
    if a.learner_only:
        return 0
    cfg = work / "trunk_home_config.json"
    if cfg.is_file():
        for h in _json(cfg)["homes"]:
            port = int(h["status_port"])
            try:
                st = json.loads(_status_body(port))
            except Exception as exc:  # noqa: BLE001
                _say(f"HOME {port} no status: {exc!r}")
                continue
            keep = {p: v for p, v in _walk(st)
                    if re.search(r"trunk_refused|intake_checked|intake_rejected|loss_probe|layer3/(mode|requests|results)", p)
                    and "fragments/" not in p}
            _say(f"HOME {port} started={st.get('started')} {json.dumps(keep, sort_keys=True)[:900]}")
    refused = 0
    for p in sorted(work.glob("trunk-home-*.log")) + sorted(work.glob("home-*.log")):
        refused += p.read_text(errors="replace").count("TRUNK_GUARD_REFUSED")
    _say(f"HOMES guard refusal lines (TRUNK_GUARD_REFUSED) in the home logs: {refused}")
    slots = sorted((work / "owner_host_0" / "work").glob("slot_*.log"))
    folds = 0
    for p in slots:
        body = p.read_text(errors="replace")
        try:
            st = _json(p.with_name(p.stem + ".status.json"))
        except (OSError, ValueError):
            st = {}
        folds += int(st.get("folds_total", 0) or 0)
        verified = int(st.get("owner_guard_verified", 0) or 0)
        admitted = int(st.get("evidence_admitted", 0) or 0)
        fenced = float(st.get("quarantine_evidence_fenced") or (st.get("refusals") or {}).get("quarantine_evidence_fenced") or 0.0)
        rekeys = int(st.get("keyframe_version_steps", 0) or 0)
        unchanged = int(st.get("unchanged_digest_versions", rekeys) or 0)
        _say(f"OWNER_SLOT {p.name} ready_lines={body.count('] READY relay=')} outage_lines={body.count('backbone_outage')} "
             f"term={st.get('term')} folds_total={st.get('folds_total')} evidence_cursor={st.get('cursor')} "
             f"verified={verified} admitted={admitted} fenced={fenced:.0f} "
             f"unchanged_digest={unchanged} rekeys={rekeys} "
             f"quarantine_alarms={body.count('RELORA_KEY_QUARANTINED')}")
        if verified > 0 and admitted == 0 and int(st.get("folds_total", 0) or 0) == 0:
            _say(f"ALARM_EXPERT_ZERO_ADMIT {p.name} owner_guard_verified={verified} evidence_admitted=0 "
                 f"quarantine_evidence_fenced={fenced:.0f}: verified learner evidence is not being admitted")
        if unchanged > 0 or rekeys > 0:
            _say(f"ALARM_EXPERT_UNCHANGED_DIGEST {p.name} unchanged_digest_versions={unchanged} "
                 f"keyframe_version_steps={rekeys} quarantine_evidence_fenced={fenced:.0f}: "
                 f"versions minted with unchanged digests")
    if slots:
        _say(f"OWNER_SLOTS folds of learner evidence, all slots: {folds}"
             + ("  <-- the expert lane has trained NO expert in this run so far" if folds == 0 else ""))
    pids = sorted(work.glob("*.pid"))
    _say("ROLES " + " ".join(f"{p.stem}={'alive' if _alive(p) else 'DEAD'}" for p in pids))
    return 0


# ----------------------------------------------------------------------------------------------- the expert lane
def _sealed_run_object(work: Path) -> dict:
    from mesh.wire import cbor, envelope

    body = envelope.open_envelope((work / "run" / "run-object.cbor").read_bytes())["body"]
    return cbor.decode(body) if isinstance(body, (bytes, bytearray)) else body


def slot_journals(work: Path) -> dict[int, list[dict]]:
    """Every owner slot's fold journal as it is on disk now (all holder terms, in order)."""
    from mesh.runtime.expert_owner_host import FoldJournal

    out: dict[int, list[dict]] = {}
    for d in sorted((work / "owner_state_shared").glob("slot_*")):
        try:
            slot = int(d.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        out[slot] = FoldJournal.read_slot(d)
    return out


def learner_expert_installs(lw: Path) -> dict[str, dict[int, str]]:
    """The expert versions a learner installed, from its own log: ``{wire_key: {version: state checksum}}``.
    The learner prints the checksum of the state it holds after an install (LEGACY_EXPERT_SYNC_SUMMARY); it
    recomputed that checksum from the tensors it decoded before it installed them."""
    out: dict[str, dict[int, str]] = {}
    try:
        text = (lw / "volume/logs/rank0.log").read_text(errors="replace")
    except OSError:
        return out
    for m in re.finditer(r"LEGACY_EXPERT_SYNC_SUMMARY (\{.*\})", text):
        try:
            d = json.loads(m.group(1))
        except ValueError:
            continue
        for wk, (ver, cs) in (d.get("expert_digests") or {}).items():
            if int(ver) > 0 and cs:
                out.setdefault(str(wk), {})[int(ver)] = str(cs)
    return out


def expert_lane_counts(work: Path, learner_works: list[Path]) -> dict:
    folds: dict[str, int] = {}
    contributors: dict[str, list[int]] = {}
    for slot, entries in sorted(slot_journals(work).items()):
        real = [e for e in entries if not e.get("rekey")]
        folds[str(slot)] = len(real)
        cids: set[int] = set()
        for e in real:
            for raw in e.get("rows") or ():
                try:
                    from mesh.runtime.expert_fold_oracle import decode_evidence_frame_independent

                    cids.add(int(decode_evidence_frame_independent(bytes(raw), prefix_elements=1)[0]["composer_id"]))
                except Exception:  # noqa: BLE001
                    pass
        contributors[str(slot)] = sorted(cids)
    installs = {str(lw): sum(len(v) for v in learner_expert_installs(lw).values()) for lw in learner_works}
    return {"folds_by_slot": folds, "contributors_by_slot": contributors, "installs_by_learner": installs}


def _cmd_wait_expert_lane(a) -> int:
    """Until every owner slot has folded learner evidence (``--min-folds`` more folds than at the last successful
    wait when ``--more`` is given) and every named learner has installed ``--min-installs`` versions an owner
    slot published (more than at the last wait with ``--more``)."""
    work = Path(a.work_dir).resolve()
    lws = [Path(x).resolve() for x in (a.learner_work or [])]
    mark = work / "prodshape_expert_lane_mark.json"
    base = {"folds_by_slot": {}, "installs_by_learner": {}}
    if a.more:
        try:
            base = _json(mark)
        except (OSError, ValueError):
            _fail("expert-lane: --more needs an earlier successful `wait-expert-lane` on this work directory")
    slots = int(a.slots)
    dl = time.monotonic() + float(a.timeout_s)

    def chk():
        for lw in lws:
            c = learner_counts(lw)
            if c["supervisor_exit"]:
                _fail(f"expert-lane: a learner's supervisor ended: {lw}: {c['supervisor_exit'][:300]}")
        c = expert_lane_counts(work, lws)
        short = [s for s in range(slots)
                 if int(c["folds_by_slot"].get(str(s), 0)) < int(base["folds_by_slot"].get(str(s), 0)) + int(a.min_folds)]
        behind = [str(lw) for lw in lws
                  if int(c["installs_by_learner"].get(str(lw), 0)) < int(base["installs_by_learner"].get(str(lw), 0)) + int(a.min_installs)]
        silent = []
        if a.each_learner_contributes:
            # every named learner's own evidence is in at least one fold (a learner is known to the slots by
            # its composer id, which it prints when it attaches)
            folded_from = {int(x) for cids in c["contributors_by_slot"].values() for x in cids}
            for lw in lws:
                mine = learner_counts(lw)["composer_ids"]
                if not mine or not (set(int(x) for x in mine) & folded_from):
                    silent.append(f"{lw.name}:{mine}")
        c["learners_with_no_row_folded_yet"] = silent
        return not short and not behind and not silent, json.dumps(c, sort_keys=True)
    c = json.loads(_until(dl, chk, f"expert lane ({a.min_folds} folds on each of {slots} slots, {a.min_installs} installs a learner"
                                     + (", more than at the last wait)" if a.more else ")")))
    mark.write_text(json.dumps(c, sort_keys=True) + "\n")
    _say(f"READY expert-lane folds_by_slot={json.dumps(c['folds_by_slot'], sort_keys=True)} "
         f"contributors_by_slot={json.dumps(c['contributors_by_slot'], sort_keys=True)} "
         f"installs_by_learner={sorted(c['installs_by_learner'].values())}")
    return 0


LIBRARY_LANES = (1, 2, 4, 8, 16, 32, 64)     # the orders the fold specification restates (expert_fold_oracle)


def _fold_order_of_the_owner_hosts(a, env: dict) -> dict:
    """The order of the fold's two library sums that `check-folds` recomputes with, and where it came from.
    The thread count is the one the expert profile seals for the owner hosts when it seals one (an owner host
    then folds with it and not with its --threads), else --fold-threads."""
    sealed_threads = str(env.get("MESH_EVL_OWNER_HOST_FOLD_THREADS", "") or "").strip()
    threads = max(1, int(sealed_threads)) if sealed_threads else max(1, int(a.fold_threads))
    threads_from = "the sealed expert profile" if sealed_threads else "--fold-threads"
    if str(env.get("MESH_EVL_OWNER_HOST_FOLD_ARITH", "")) == "1":
        return {"kind": "sealed fixed order", "norm_lanes": 0, "mean_lanes": 0, "threads": threads,
                "threads_from": threads_from, "source": "the sealed expert profile (MESH_EVL_OWNER_HOST_FOLD_ARITH)"}
    given = str(getattr(a, "library_lanes", "measure") or "measure").strip().lower()
    if given == "measure":
        from mesh.runtime.expert_owner_host_check import measured_library_order

        try:
            got = measured_library_order()
        except ValueError as exc:
            _fail(f"check-folds: {exc}; run it on a machine of the owner hosts' build or give --library-lanes")
        return {"kind": "library order", "norm_lanes": int(got["norm_lanes"]), "mean_lanes": int(got["mean_lanes"]),
                "threads": threads, "threads_from": threads_from, "source": "measured on this machine"}
    try:
        lanes = int(given)
    except ValueError:
        lanes = 0
    if lanes not in LIBRARY_LANES:
        _fail(f"check-folds: --library-lanes is `measure` or one of {list(LIBRARY_LANES)} (what `prodshape_ctl.py "
              f"library-order` prints on an owner host), got {given!r}")
    return {"kind": "library order", "norm_lanes": lanes, "mean_lanes": lanes, "threads": threads,
            "threads_from": threads_from, "source": "given (--library-lanes)"}


def _cmd_library_order(a) -> int:
    """Print the order in which this machine's tensor library adds (run on an owner host; give the count to
    `check-folds --library-lanes` on a machine of another build)."""
    from mesh.runtime.expert_owner_host_check import measured_library_order

    try:
        got = measured_library_order()
    except ValueError as exc:
        _fail(f"library-order: {exc}")
    _say(f"LIBRARY_ORDER norm_lanes={got['norm_lanes']} mean_lanes={got['mean_lanes']}"
         + ("" if got["norm_lanes"] == got["mean_lanes"] else " (the two differ: --library-lanes takes one count for both; "
            "this build cannot be named by it)"))
    return 0 if got["norm_lanes"] == got["mean_lanes"] else 1


def _cmd_check_folds(a) -> int:
    """Recompute every fold the owner slots journalled, from the run's sealed genesis bank, with the pure-NumPy
    fold of mesh/runtime/expert_fold_oracle.py (nothing of the owner's fold code), and compare the result with
    (1) the state checksum the owner published for the version and (2) the state checksum every learner holds
    for every version it installed.  Exit 0 only when every comparison is exact and there was something to
    compare.  NOT independent of the owner: the evidence bytes are the journal's (the kit's native learner keeps
    no signed record of what it sent); the proof driver of the owner rung checks that part with the learners'
    own records.

    The order of two sums belongs to the build that FOLDED, and the recomputation follows it: the owner takes
    the norm of a contributor's matrix (the clip) and the mean of |master| (a scale update, every 8th version
    of an expert) with one call of the tensor library each, in single precision, and the library adds in an
    order that depends on its build and, for the mean of a large matrix, on the fold's thread count.  The
    state checksum compared here covers the scales, so a recomputation that adds in another order reports an
    honest owner at its first scale update (rehearsal r2 of the fleet kit: NumPy's mean, one rounding unit in
    a scale).  `--library-lanes measure` (the default) measures the order of THIS machine's library, which is
    the owner's when this command runs on an owner host or on a machine of the same build; `--library-lanes
    N` gives the count measured on the owner hosts (`prodshape_ctl.py library-order` there).  One order is
    followed, bit for bit: a wrong one gives divergences, never a match.  A run that seals the fixed-order
    fold arithmetic needs neither (the specification restates that rule)."""
    import numpy as np
    import torch

    from mesh.runtime import expert_owner_host_genesis as G
    from mesh.runtime import expert_owner_hosts as OH
    from mesh.runtime.expert_fold_oracle import KitFoldSpec
    from mesh.runtime.expert_owner_host import slot_shape
    from mesh.runtime.expert_owner_host_check import check_folds_from_journal_rows, codes_hash
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum

    work = Path(a.work_dir).resolve()
    lws = [Path(x).resolve() for x in (a.learner_work or [])]
    ro = _sealed_run_object(work)
    pol = OH.owner_hosting_policy(ro)
    if pol is None:
        _fail("check-folds: the run object seals no trusted owner hosts")
    env = ((ro.get("legacy_trunk_home") or {}).get("expert_lane_config") or {}).get("env") or {}
    shape = slot_shape(ro)
    sealed = str(env.get(G.SEALED_KEY, "") or "").strip().lower()
    if not sealed:
        _fail("check-folds: the run object seals no genesis bank (MESH_EVL_OWNER_HOST_GENESIS): the first versions are placeholders")
    bank = G.GenesisBank(work / GENESIS_BANK_DIR, sealed=sealed, shape=shape)
    if bank.adapter is None:
        _fail("check-folds: the sealed genesis bank records no adapter scale")
    order = _fold_order_of_the_owner_hosts(a, env)
    spec = KitFoldSpec(
        d_in=shape["d_in"], inter=shape["inter"], rank=shape["rank"], has_gate=False,
        adapter_alpha=float(bank.adapter["alpha"]), adapter_scaling=str(bank.adapter["scaling"]),
        merge_weighting=str(env.get("MESH_FEDERATED_RELORA_MERGE_WEIGHTING", "sqrt_assignment")),
        stale_lag_alpha=float(pol.stale_lag_alpha),
        robust_merge_mode=str(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE", "none")),
        robust_merge_multiplier=float(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MULTIPLIER", "3") or 3),
        robust_merge_min_clients=int(env.get("MESH_FEDERATED_RELORA_ROBUST_MERGE_MIN_CLIENTS", "4") or 4),
        outer_learning_rate=1.0, scale_policy="macro_ema", scale_update_every=8, scale_ema=0.9,
        ternary_24=str(env.get("MESH_TERNARY_24", "0")) == "1",
        hysteresis=float(env.get("MESH_TERNARY_24_HYSTERESIS", "0") or 0.0), persistent_heads=True,
        merge_client_chunk=int(env.get("MESH_FEDERATED_RELORA_OWNER_FOLD_CLIENT_CHUNK", "32") or 32),
        clip_norm_lanes=int(order["norm_lanes"]), scale_mean_lanes=int(order["mean_lanes"]),
        scale_mean_threads=int(order["threads"]),
        fold_arithmetic=(1 if order["kind"] == "sealed fixed order" else 0),
    )

    def first_version(layer, expert):
        up, dn, a_up, a_dn = bank.load(layer, expert)
        codes = [up.numpy().astype(np.int8), dn.numpy().astype(np.int8)]
        masters = [codes[0].astype(np.float32) * np.float32(a_up), codes[1].astype(np.float32) * np.float32(a_dn)]
        return masters, codes, [float(np.float32(a_up)), float(np.float32(a_dn))]

    journal_by_key: dict[str, list[dict]] = {}
    for _slot, entries in sorted(slot_journals(work).items()):
        for e in entries:
            journal_by_key.setdefault(str(e["wire_key"]), []).append(e)
    for wk in journal_by_key:
        journal_by_key[wk].sort(key=lambda e: int(e["new_version"]))
    keys = [(l, e) for l in range(shape["layers"]) for e in range(shape["experts"])]
    from mesh.runtime.expert_owner_host_check import census_check_for_run_object

    states, rep = check_folds_from_journal_rows(
        spec=spec, keys=keys, journal_by_key=journal_by_key, first_version=first_version,
        reanchor_lag=int(pol.reanchor_lag),
        census=census_check_for_run_object(ro))     # a sealed learner census: each row's cohort from the signed records
    div = rep["divergences"]

    def kit_checksums(codes, alphas, version: int) -> set[str]:
        # The kit's state checksum covers the codes, the two scales and a counter of scale updates; the counter
        # is not in the journal, so every value it can have at this version is tried (a SHA-256 does not match
        # by accident).
        flat = torch.from_numpy(np.concatenate([np.ascontiguousarray(c, dtype=np.int8).reshape(-1) for c in codes]))
        al = torch.tensor([np.float32(x) for x in alphas], dtype=torch.float32)
        return {federated_expert_state_checksum(flat, al, None, scale_version=sv) for sv in range(0, int(version) + 2)}

    by_version: dict[tuple[str, int], set[str]] = {}
    owner_compared = 0
    for wk, entries in journal_by_key.items():
        for e in entries:
            v = int(e["new_version"])
            if v not in states.get(wk, {}):
                continue
            codes, alphas = states[wk][v]
            got = kit_checksums(codes, alphas, v)
            by_version[(wk, v)] = got
            owner_compared += 1
            if str(e["new_checksum"]) not in got:
                div.append({"kind": "OWNER_PUBLISHED_OTHER_PARAMETERS", "wire_key": wk, "version": v,
                            "detail": f"owner {str(e['new_checksum'])[:16]}, recomputed codes {codes_hash(codes)[:16]}"})
    learner_compared, learners_with_installs = 0, 0
    for lw in lws:
        inst = learner_expert_installs(lw)
        learners_with_installs += 1 if inst else 0
        for wk, vers in inst.items():
            for v, cs in vers.items():
                want = by_version.get((wk, int(v)))
                if want is None:
                    div.append({"kind": "LEARNER_HOLDS_VERSION_NO_FOLD_EXPLAINS", "wire_key": wk, "version": int(v), "learner": lw.name})
                    continue
                learner_compared += 1
                if cs not in want:
                    div.append({"kind": "PARAMETERS_DIFFER", "wire_key": wk, "version": int(v), "learner": lw.name,
                                "detail": f"learner holds {cs[:16]}"})
    folds_by_slot = {str(s): sum(1 for e in ents if not e.get("rekey")) for s, ents in sorted(slot_journals(work).items())}
    exact = (not div and rep["folds_recomputed"] > 0 and owner_compared > 0 and learner_compared > 0
             and learners_with_installs == len(lws) and bool(lws))
    out = {
        "exact": bool(exact), "folds_by_slot": folds_by_slot, "folds_recomputed": rep["folds_recomputed"],
        "rows_folded": rep["rows_folded"], "keys_folded": rep["keys_folded"], "keys_checked": rep["keys_checked"],
        "keyframe_version_steps": rep["keyframe_version_steps"], "parameters_changed": rep["parameters_changed"],
        "rows_by_contributor": rep["contributors"],
        "versions_compared_with_the_owners_checksum": owner_compared,
        "versions_compared_with_what_learners_hold": learner_compared,
        "learners": len(lws), "learners_with_installed_versions": learners_with_installs,
        "adapter_scale": {"alpha": float(bank.adapter["alpha"]), "scaling": str(bank.adapter["scaling"]), "rank": int(bank.adapter["rank"])},
        "first_versions": "sealed genesis bank " + sealed[:16],
        "evidence_bytes_from": "the owner slots' journals (not from learners' signed records)",
        "fold_arithmetic": order,
        "divergences": div[:50], "divergence_count": len(div),
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    _say(f"CHECK_FOLDS exact={out['exact']} folds_by_slot={json.dumps(folds_by_slot, sort_keys=True)} "
         f"folds_recomputed={out['folds_recomputed']} rows_folded={out['rows_folded']} "
         f"compared_with_owner={owner_compared} compared_with_learners={learner_compared} "
         f"learners_with_installs={learners_with_installs}/{len(lws)} parameters_changed={out['parameters_changed']} "
         f"divergences={len(div)}")
    _say(f"CHECK_FOLDS_ARITHMETIC kind={order['kind']!r} norm_lanes={order['norm_lanes']} mean_lanes={order['mean_lanes']} "
         f"threads={order['threads']} source={order['source']!r} threads_from={order['threads_from']!r}")
    for d in div[:8]:
        _say(f"  DIVERGENCE {json.dumps(d, sort_keys=True)[:300]}")
    if div and order["kind"] == "library order" and order["source"] == "measured on this machine":
        _say("  NOTE the two library sums of a fold were recomputed in the order of THIS machine's tensor library "
             "(--library-lanes measure). If the owner hosts run another build, run `prodshape_ctl.py library-order` on "
             "one of them and give its count with --library-lanes; a version whose scale update was folded by "
             "another build is reported here even when the owner is honest.")
    return 0 if exact else 1


def _cmd_backbone_checkpoint(a) -> int:
    from ops.launch.fine3 import backbone_checkpoint as BC

    argv: list[str] = ["verify", "--checkpoint", str(a.checkpoint)] if a.verify else [
        "create",
        "--work-dir", str(a.work_dir),
        "--root-pub", str(a.root_pub),
        "--out", str(a.out),
        "--version", str(a.version),
    ]
    if not a.verify:
        if a.expert_max_version is not None:
            argv += ["--expert-max-version", str(a.expert_max_version)]
        for rd in (a.relay_dir or ()):
            argv += ["--relay-dir", str(rd)]
        if a.genesis_dir:
            argv += ["--genesis-dir", str(a.genesis_dir)]
        if a.offer_store:
            argv += ["--offer-store", str(a.offer_store)]
        if a.scratch:
            argv += ["--scratch", str(a.scratch)]
        argv += ["--threads", str(int(a.threads)), "--nice", str(int(a.nice))]
    return BC.main(argv)


def _cmd_export_inference(a) -> int:
    from ops.launch.fine3 import backbone_export_inference as BEI

    argv: list[str] = [
        "--checkpoint", str(a.checkpoint),
        "--out", str(a.out),
        "--attention-mode", str(a.attention_mode),
        "--disk-reserve-gb", str(int(a.disk_reserve_gb)),
        "--threads", str(int(a.threads)),
        "--nice", str(int(a.nice)),
    ]
    if a.compact:
        argv.append("--compact")
    return BEI.main(argv)


# ----------------------------------------------------------------------------------------------- policy readback
def production_refusals(run_object: dict) -> list[str]:
    """Every refusal the production rule gives the sealed run object, in order: the rule stops at its first, so
    the proof marker (the expected refusal of a proof run) is taken out of a COPY and the rule is asked again."""
    from mesh.control import production_policy as PP

    out: list[str] = []
    ro = dict(run_object)
    for _ in range(64):
        try:
            PP.enforce_run_object_policy(ro, production=True, where="policy-readback")
        except (PP.ProductionPolicyError, ValueError) as exc:
            msg = str(exc)
            out.append(msg)
            if ro.pop("proof_run", None) is not None and "production_launch" not in ro:
                ro["production_launch"] = True
                continue
        break
    return out


def _cmd_policy_readback(a) -> int:
    from mesh.wire import cbor, envelope

    work = Path(a.work_dir).resolve()
    body = envelope.open_envelope((work / "run" / "run-object.cbor").read_bytes())["body"]
    ro = cbor.decode(body) if isinstance(body, (bytes, bytearray)) else body
    mode = "production" if ro.get("production_launch") else ("proof" if ro.get("proof_run") else "unmarked")
    refusals = production_refusals(ro)
    _say(f"POLICY_READBACK run_mode={mode} refusals_under_the_production_rule={len(refusals)}")
    for r in refusals:
        _say(f"  REFUSAL {r[:400]}")
    lth = ro.get("legacy_trunk_home") or {}
    sealed = {k: (ro.get(k) is not None) for k in ("transport_security", "relay_tier_policy", "ownership_epochs",
                                                   "update_guards", "open_admission", "validator_quorum", "learner_tier")}
    _say(f"  SEALED {json.dumps(sealed, sort_keys=True)} outer_arithmetic={lth.get('outer_arithmetic')} "
         f"relay_egress_budget={json.dumps(lth.get('relay_egress_budget'), sort_keys=True)} "
         f"tokens_per_step={(ro.get('update_guards') or {}).get('tokens_per_step')} "
         f"physical_inner_lr_ppm={(ro.get('update_guards') or {}).get('physical_inner_lr_ppm')} "
         f"intake_caps={json.dumps({k: lth.get(k) for k in ('max_inc_per_learner_round', 'max_bytes_per_learner_round', 'max_pending_envelopes', 'max_pending_bytes')}, sort_keys=True)} "
         f"corrupt_quarantine_threshold={(ro.get('canon_corpus') or {}).get('corrupt_quarantine_threshold')}")
    want = 0 if mode == "production" else 1
    also = [k for k in (getattr(a, "proof_only_key", None) or ()) if k]
    if mode == "proof" and also:
        # A proof run that seals a key the table holds proof-only ON PURPOSE (the document's variant says which):
        # the production rule must refuse it for the proof marker and then for exactly that key, by name. The
        # rule stops at the first key it refuses, so nothing after that key is judged here.
        named = [r for r in refusals[1:] if any(k in r for k in also)]
        if not (len(refusals) == 2 and "proof" in refusals[0].lower() and len(named) == 1 and "proof-only" in named[0]):
            _say(f"POLICY_READBACK_DIFFERS: expected the proof marker and then the proof-only key {also}, by name")
            return 1
        _say(f"POLICY_READBACK_OK (the proof marker, then the proof-only key {also[0]} this variant seals on purpose; "
             "the production rule stops there)")
        return 0
    if mode == "proof" and not (len(refusals) == 1 and "proof" in refusals[0].lower()):
        _say("POLICY_READBACK_DIFFERS: a proof run of the production shape is refused for its proof marker and nothing else")
        return 1
    if mode == "production" and refusals:
        return 1
    _say(f"POLICY_READBACK_OK ({want} expected)")
    return 0


# ----------------------------------------------------------------------------------------------- stop
def _descendants(top: int) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    kids: dict[int, list[int]] = {}
    for ln in out.splitlines():
        try:
            pid, ppid = (int(x) for x in ln.split())
        except ValueError:
            continue
        kids.setdefault(ppid, []).append(pid)
    allp, frontier = [top], [top]
    while frontier:
        nxt = [k for p in frontier for k in kids.get(p, [])]
        allp += nxt
        frontier = nxt
    return allp


def stop_pid_file(pf: Path, *, grace_s: float = 5.0) -> list[int]:
    try:
        top = int(pf.read_text().strip())
    except (OSError, ValueError):
        return []
    pids = _descendants(top)
    for p in pids:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    dl = time.monotonic() + grace_s
    while time.monotonic() < dl:
        if not any(_pid_alive(p) for p in pids):
            break
        time.sleep(0.2)
    for p in pids:
        if _pid_alive(p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
    return pids


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _cmd_stop(a) -> int:
    work = Path(a.work_dir).resolve()
    if a.all:
        names = [p.stem for p in sorted(work.glob("*.pid"))]
        # learners first, the control store last
        names = ([n for n in names if n.startswith("learner")]
                 + [n for n in names if not n.startswith("learner") and n != "etcd"]
                 + [n for n in names if n == "etcd"])
    else:
        names = list(a.names)
    for n in names:
        pf = work / f"{n}.pid"
        if not pf.is_file():
            _say(f"STOP {n}: no pid file {pf}")
            continue
        pids = stop_pid_file(pf)
        _say(f"STOPPED {n} pids={pids}")
        if not a.keep_pid_file:
            pf.unlink(missing_ok=True)
    return 0


SIDECAR_GONE_S = 12.0


def _cmd_stop_learner(a) -> int:
    """End one learner's processes before its keeper starts it again, and put aside what the next start must
    not read as its own: the ended supervisor's exit file and the ended sidecar's log (kept under another
    name). The learner's identity, admission and state are not touched."""
    lw = Path(a.learner_work).resolve()
    pids = stop_pid_file(lw / "learner.pid") if (lw / "learner.pid").is_file() else []
    (lw / "volume/supervisor_exit.json").unlink(missing_ok=True)
    log = lw / "volume/logs/pxp2p.log"
    if log.is_file():
        n = 1
        while (log.parent / f"pxp2p.log.start_{n}").exists():
            n += 1
        log.rename(log.parent / f"pxp2p.log.start_{n}")
    _say(f"STOPPED learner pids={pids} work={lw}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template")
    t.add_argument("--port-base", type=int, default=PORT_BASE_DEFAULT,
                   help="base of the trusted roles' seven fixed ports, recorded in the work directory for every later command")
    t.add_argument("--shape", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--tokens-per-step", type=int, required=True,
                   help="accum rows x microbatch rows x sequence length of ONE learner step")
    t.add_argument("--physical-inner-lr-ppm", type=int, default=None,
                   help="highest learning rate of the sealed LR schedule, in millionths. A shape with a guard calibration "
                        "record: leave it out (the record's value is sealed) or give the record's value or more. A shape "
                        "without a record (proof runs only): required for a bound that fits the shape (default: the public "
                        "profile's 300)")
    t.add_argument("--physical-window-steps", type=int, default=None,
                   help="the learner's fragment period, for a shape WITHOUT a guard calibration record (proof runs only); "
                        "a shape with a record seals the record's value")
    t.add_argument("--checkpoint-min-free-gib", type=int, default=None)
    t.add_argument("--checkpoint-free", action="store_true", default=False,
                   help="seal legacy_trunk_home.checkpoint_free=True and omit local learner checkpoint cadence/floor")
    t.add_argument("--owner-host-slots", type=int, default=4)
    t.add_argument("--owner-fold-lean", choices=("on", "off"), default="on",
                   help="seal the owner slots' lean fold, MESH_EVL_OWNER_HOST_FOLD_LEAN (default on: the same bits "
                        "in about a third of the processor time; off: the kit's fold, as every template before)")
    t.add_argument("--signed-terms", action="store_true",
                   help="seal legacy_trunk_home.signed_terms: a trunk home leads a fragment only under a term a quorum of "
                        "the validators granted to its key; learners and relays verify the grant offline (REQUIRED "
                        "before anyone outside is invited: the owner's ruling of 2026-12-18)")
    t.add_argument("--set", action="append", default=[], metavar="dotted.key=JSON",
                   help="one more template key (the launch policy still judges it at finalize)")

    k = sub.add_parser("offhost-keys")
    k.add_argument("--out", required=True)

    c = sub.add_parser("cpu-inputs")
    c.add_argument("--out", required=True)
    c.add_argument("--shape", default="fine3_p2_e8_k2_d128_cpu")
    c.add_argument("--blocks-per-member", type=int, default=36,
                   help="blocks of 32,768 tokens built for each of the three corpus members (default 36: 108 learner "
                        "steps of the one-machine profile in all; a learner refused for an exhausted stage ends)")

    p = sub.add_parser("pins")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--pin-dir", required=True, help="a directory OUTSIDE the work tree")
    p.add_argument("--env-file", default="", help="append the run's public values to this shell file")

    s = sub.add_parser("sync")
    s.add_argument("--work-dir", required=True)
    s.add_argument("--to", default="", help="rsync destination of the work tree on the second host, e.g. host:/path/work")
    s.add_argument("--list-only", action="store_true")
    s.add_argument("--without-trunk-homes", action="store_true",
                   help="the second host runs no trunk home (the corpus replica only): no home key, no trunk genesis")
    s.add_argument("--host", default="", help="the second host's name as `prepare --per-host-certs-json` was told it (needed for a tree with per-host certificates: that host gets its own pairs and no other's)")

    w = sub.add_parser("wait")
    w.add_argument("--pin-dir", default="", help="directory OUTSIDE the work tree holding root.pub (roles term-signers, term-grants)")
    w.add_argument("role", choices=("term-signers", "term-grants", "etcd", "canon", "relays", "public-params", "admission", "ownership-validators",
                                    "owner-hosts", "trunk-homes", "reference-worker", "learner", "learner-start"))
    w.add_argument("--work-dir", required=True)
    w.add_argument("--timeout-s", type=float, default=180.0)
    w.add_argument("--allow-unbounded-control-store", action="store_true",
                   help="role etcd: accept a control store started with the launcher's short-run retention")
    w.add_argument("--urls", default="")
    w.add_argument("--url", default="")
    w.add_argument("--trust-root-sha256", default="")
    w.add_argument("--tls-ca-sha256", default="")
    w.add_argument("--validators", default="val-00,val-01,val-02")
    w.add_argument("--not-before", default="", help="role term-grants: an earlier term_status.json; every fragment must have the same home and no lower term")
    w.add_argument("--slots", type=int, default=4)
    w.add_argument("--host-dir", default="owner_host_0")
    w.add_argument("--ready-count", type=int, default=1,
                   help="owner-hosts: READY lines each slot log must hold (the logs are appended: 2 after one restart)")
    w.add_argument("--learner-work", default="")
    w.add_argument("--min-steps", type=int, default=1)
    w.add_argument("--min-trunk-updates", type=int, default=1)
    w.add_argument("--more-steps", type=int, default=0,
                   help="learner: require this many training steps MORE than at the last successful wait")

    wl = sub.add_parser("wait-expert-lane")
    wl.add_argument("--work-dir", required=True)
    wl.add_argument("--learner-work", action="append", default=[])
    wl.add_argument("--slots", type=int, default=4)
    wl.add_argument("--min-folds", type=int, default=1, help="folds of learner evidence every owner slot must have journalled")
    wl.add_argument("--min-installs", type=int, default=1, help="versions of an owner slot every named learner must have installed")
    wl.add_argument("--more", action="store_true", help="count from the last successful wait on this work directory")
    wl.add_argument("--each-learner-contributes", action="store_true",
                    help="also wait until every named learner's own evidence is in at least one fold")
    wl.add_argument("--timeout-s", type=float, default=1800.0)
    cf = sub.add_parser("check-folds")
    cf.add_argument("--work-dir", required=True)
    cf.add_argument("--learner-work", action="append", default=[])
    cf.add_argument("--fold-threads", type=int, default=4,
                    help="the owner host's --threads (the document starts it with 4); not used when the expert profile seals the count")
    cf.add_argument("--library-lanes", default="measure",
                    help="the order in which the OWNER HOSTS' tensor library adds (the fold's clip norm and scale mean): "
                         "`measure` (default) takes this machine's, right when this runs on an owner host or the same "
                         "build; else the count `prodshape_ctl.py library-order` prints on an owner host")
    sub.add_parser("library-order")
    cf.add_argument("--out", default="")

    m = sub.add_parser("summary")
    m.add_argument("--work-dir", required=True)
    m.add_argument("--learner-work", default="")
    m.add_argument("--learner-only", action="store_true", help="print the learner's line and nothing about the roles")

    pr = sub.add_parser("policy-readback")
    pr.add_argument("--work-dir", required=True)
    pr.add_argument("--proof-only-key", action="append", default=[],
                    help="a key this run seals on purpose although the table holds it proof-only (a variant of the "
                         "document): the read-back then expects the proof marker and that key's refusal, by name")

    x = sub.add_parser("stop")
    x.add_argument("--work-dir", required=True)
    x.add_argument("--all", action="store_true")
    x.add_argument("--keep-pid-file", action="store_true")
    x.add_argument("names", nargs="*")

    sl = sub.add_parser("stop-learner")
    sl.add_argument("--learner-work", required=True)

    def role_flags(p):
        p.add_argument("role", help=ROLE_HELP)
        p.add_argument("--work-dir", required=True)
        p.add_argument("--pin-dir", default="", help="directory OUTSIDE the work tree holding root.pub (every role but etcd)")
        p.add_argument("--host-a", default="127.0.0.1", help="address of the host with the relays, corpus origin and coordinator")
        p.add_argument("--etcd", default="", help="path of the etcd binary (role etcd)")
        p.add_argument("--voter-host", default="127.0.0.1", help="address the control store voters listen on (role etcd)")
        p.add_argument("--etcd-snapshot-count", type=int, default=None,
                       help=f"role etcd: a raft snapshot every N entries (default {PRODSHAPE_ETCD_SNAPSHOT_COUNT})")
        p.add_argument("--etcd-max-wals", type=int, default=None,
                       help=f"role etcd: write-ahead log files kept at least (default {PRODSHAPE_ETCD_MAX_WALS})")
        p.add_argument("--etcd-auto-compaction-retention", default=None,
                       help=f"role etcd: history kept, a duration (default {PRODSHAPE_ETCD_COMPACTION_RETENTION})")
        p.add_argument("--validators", type=int, default=3, help="number of admission signers (role admission-coordinator)")
        p.add_argument("--reference-backend", default="spark", choices=("synthetic", "native_cpu", "spark", "mlx"))
        p.add_argument("--cidx-max-bytes", type=int, default=None,
                       help="cap of the corpus origin's on-disk index cache in bytes (role canon-origin; default: the server's own, 40 GiB)")
        p.add_argument("--owner-slots-below", type=int, default=0,
                       help="role owner-host: run slot workers only for the slots numbered below N of those the map "
                            "gives this host (default 0: every slot; a host whose disk holds only some slots' banks)")
        p.add_argument("--validator-ids", default="",
                       help="role admission-coordinator: exactly these validators' signers (a comma list), in place of "
                            "the first --validators ones")
        p.add_argument("--moved", action="store_true",
                       help="role term-signer: start it at its second address WITHOUT the record file it had (a "
                            "validator host replaced); it recovers its floors from the other validators")

    st = sub.add_parser("start")
    role_flags(st)
    rs = sub.add_parser("restart")
    role_flags(rs)
    sub.add_parser("doc-commands")
    ohk = sub.add_parser("owner-host-key")
    ohk.add_argument("--work-dir", required=True)

    bc = sub.add_parser("backbone-checkpoint", help="Create or verify a trusted-side backbone checkpoint from published records")
    bc.add_argument("--work-dir", default="", help="Live run work directory (read-only)")
    bc.add_argument("--root-pub", default="", help="Pinned root.pub outside work-dir")
    bc.add_argument("--out", default="", help="Destination checkpoint directory (outside work-dir)")
    bc.add_argument("--version", default="latest", help="Target trunk version: integer N, 'min-head', 'cut:<N>', or 'latest'")
    bc.add_argument("--expert-max-version", type=int, default=None)
    bc.add_argument("--relay-dir", action="append", default=[])
    bc.add_argument("--genesis-dir", default="")
    bc.add_argument("--offer-store", default="")
    bc.add_argument("--scratch", default="")
    bc.add_argument("--threads", type=int, default=4, help="Bound CPU threads (default 4; 0 = unbounded)")
    bc.add_argument("--nice", type=int, default=10, help="POSIX niceness increment (default 10; 0 = unchanged)")
    bc.add_argument("--verify", action="store_true", help="Verify an existing backbone checkpoint instead of creating one")
    bc.add_argument("--checkpoint", default="", help="Checkpoint directory to verify (with --verify)")

    ei = sub.add_parser("export-inference", help="Export a release inference model from a verified backbone checkpoint")
    ei.add_argument("--checkpoint", required=True, help="Verified backbone checkpoint directory")
    ei.add_argument("--out", required=True, help="Destination inference export directory")
    ei.add_argument("--compact", action="store_true", help="Write compact release export (mesh-relay-compact-export:1)")
    ei.add_argument("--attention-mode", choices=("dense", "sparse"), default="dense")
    ei.add_argument("--disk-reserve-gb", type=int, default=0)
    ei.add_argument("--threads", type=int, default=4, help="Bound CPU threads (default 4; 0 = unbounded)")
    ei.add_argument("--nice", type=int, default=10, help="POSIX niceness increment (default 10; 0 = unchanged)")

    a = ap.parse_args(argv)
    return {"start": _cmd_start, "doc-commands": _cmd_doc_commands, "policy-readback": _cmd_policy_readback, "restart": _cmd_restart, "owner-host-key": _cmd_owner_host_key, "template": _cmd_template, "offhost-keys": _cmd_offhost_keys, "cpu-inputs": _cmd_cpu_inputs,
            "pins": _cmd_pins, "sync": _cmd_sync, "wait": _cmd_wait, "summary": _cmd_summary,
            "wait-expert-lane": _cmd_wait_expert_lane, "check-folds": _cmd_check_folds,
            "backbone-checkpoint": _cmd_backbone_checkpoint, "export-inference": _cmd_export_inference,
            "library-order": _cmd_library_order,
            "stop": _cmd_stop, "stop-learner": _cmd_stop_learner}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
