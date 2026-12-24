#!/usr/bin/env python3
"""The operator's one tool: from an inventory of blank hosts to a running, supervised control plane.

    fleetctl plan       check the inventory against the production rules; write the plan, the unit files, the
                        firewall rules and the two ceremony sheets (nothing is touched)
    fleetctl bootstrap  make every host ready (user, release, directories, units, firewall, limits) and make
                        the host-local keys on their own hosts
    fleetctl genesis    conduct the ceremony: sheet 1 (prepare) on the ceremony host, the control store voters,
                        sheet 2 (finalize), the root key pin on every host
    fleetctl up         distribute to each host what its roles read, then start the roles in order with a
                        health gate between the steps
    fleetctl status     every unit of every host, restarts, alarms

    also: keys, pin, distribute, audit-keys, stop, restart-role, replace-host, rotate, reenter, join-command,
          pause, resume, renew, gate

Every health gate runs ON the host it judges, through the same transport as everything else (plain ssh on
real hosts): the operator's machine needs no route to a role's port and the firewall opens none for it.
The kit never makes, reads or copies the root key: in a production run the two ceremony sheets are run by
the operator where the root key lives, and the kit only verifies the public half against the digest the
operator read from his own ceremony output.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ops.launch.fine3.fleet import hostcerts as HC  # noqa: E402 - one client and one corpus certificate per host
from ops.launch.fine3.fleet import keyaudit as KA  # noqa: E402 - which private file belongs on which host
from ops.launch.fine3.fleet import opsglue as OG  # noqa: E402 - the operations lane: status, watcher, pause, launch gate
from ops.launch.fine3.fleet import plan as PL  # noqa: E402

# start order (RUN_PRODUCTION_SHAPE.md section 6: corpus, relays, admission, validators, owner hosts, homes)
UP_PHASES = ("store", "dist", "relays", "validators", "gateway", "owners", "homes", "watch")
VALIDATOR_KINDS = ("admission-signer", "ownership-validator", "owner-assigner")
STOP_PHASES = ("watch", "owners", "homes", "dist", "validators", "gateway", "relays", "store")

# never leaves the ceremony host, whatever directory it is in
NEVER_NAMES = ("tls_ca.key", "root.seed", "validator.seed", "control-service.seed", "operator.seed", "qualifier.seed",
               "admission_coordinator.seed", "admission-coordinator.seed", "revocation_operator.seed",
               "revocation-operator.seed", "halt-resume-operator.seed", "store-admin.key")
COMMON_DIRS = ("run", "trunk_genesis", "canon_stage")
SKIP_TOP = re.compile(r".*\.(log|pid|tmp|part)$|^\.sync_files\.txt$")
ALARMS = ("RELAY_AUTHORITY_LOST", "HEAD_STALE", "STALE_HEAD_STILL_THERE", "circuit breaker tripped",
          "SIDECAR_START_BEHIND_ALARM", "BOOTSTRAP_SOURCE_REISSUE_ALARM", "RELAY_RECORD_REFUSED",
          "HOME_RESTART_REFUSED_HALTED_FRAGMENT", "REFUSED_MISSING_PINNED_ROOT_KEY", "low_disk_space")

SHAPE_DEFAULTS = {
    "fine3_p2_e8_k2_d128_cpu": {"ACCUM_ROWS": "16", "TOKENS_PER_STEP": "65536", "PHYS_LR_PPM": "50000",
                                "CKPT_MIN_FREE_GIB": "10", "OUTAGE_WAIT_S": "900", "REFUSED_ABANDON_S": "120",
                                "NO_PROGRESS_EXIT_S": "1800"},
    "*": {"ACCUM_ROWS": "16", "TOKENS_PER_STEP": "65536", "PHYS_LR_PPM": "300", "CKPT_MIN_FREE_GIB": "80",
          "OUTAGE_WAIT_S": "3600", "REFUSED_ABANDON_S": "120", "NO_PROGRESS_EXIT_S": "7200"},
}


def say(msg: str) -> None:
    print(msg, flush=True)


class Gate(SystemExit):
    def __init__(self, msg: str):
        print(f"GATE_FAILED {msg}", flush=True)
        super().__init__(1)


# ------------------------------------------------------------------------------------------- context
class Ctx:
    def __init__(self, a):
        self.plan_dir = Path(a.plan_dir).resolve()
        self.inventory = Path(a.inventory).resolve() if getattr(a, "inventory", None) else None
        self.repo = _REPO
        self._plan = None

    @property
    def plan(self) -> dict:
        if self._plan is None:
            pf = self.plan_dir / "plan.json"
            if not pf.is_file():
                raise SystemExit(f"{pf} is missing: run `fleetctl plan` first")
            self._plan = json.loads(pf.read_text())
        return self._plan

    def T(self, host: str):
        from ops.launch.fine3.fleet.transport import transport_for

        h = dict(self.plan["hosts"][host])
        return transport_for(h)

    def real(self) -> bool:
        return not self.plan["paths"]["prefix"]


def preamble(plan: dict) -> str:
    p = plan["paths"]
    return "\n".join([
        "set -eu",
        f"REL={shlex.quote(p['release'])}; WORK={shlex.quote(p['work'])}; PY={shlex.quote(p['python'])}",
        f"PIN={shlex.quote(p['root_pin'])}; ETC={shlex.quote(p['etc'])}; VAR={shlex.quote(p['var'])}",
        f"KEYS={shlex.quote(p['keys'])}; STATE={shlex.quote(p['state'])}; PXP2P={shlex.quote(p['pxp2p'])}",
        f"OWNER_STATE={shlex.quote(p.get('owner_state') or p['state'] + '/owner_state')}",
        "export PYTHONPATH=\"$REL\" PYTHONDONTWRITEBYTECODE=1",
        f"if [ -f {shlex.quote(p['host_env'])} ]; then set -a; . {shlex.quote(p['host_env'])}; set +a; fi",
        "cd \"$REL\" 2>/dev/null || true", ""])


def wrap(plan: dict, body: str, *, root: bool = False, user: str = "") -> str:
    """The script as root (or as one role's user) on a real host; as the calling user under a prefix, where
    there is no other user."""
    if plan["paths"]["prefix"]:
        return body
    who = f"-u {shlex.quote(user)} " if user and not root else ""
    return f"sudo -n {who}bash -s <<'__MESH_FLEET_EOF__'\n{body}\n__MESH_FLEET_EOF__\n"


def rsh(ctx: Ctx, host: str, body: str, *, timeout: float = 55.0, check: bool = True, root: bool = False,
        pre: bool = True, user: str = "") -> tuple[int, str]:
    script = wrap(ctx.plan, (preamble(ctx.plan) if pre else "set -eu\n") + body, root=root, user=user)
    rc, out = ctx.T(host).run(script, timeout=timeout)
    if check and rc != 0:
        raise Gate(f"{host}: exit {rc}: {out[-1200:]}")
    return rc, out


def rpy(ctx: Ctx, host: str, code: str, **kw) -> tuple[int, str]:
    return rsh(ctx, host, "\"$PY\" - <<'__PY__'\n" + code + "\n__PY__\n", **kw)


def wait_gate(ctx: Ctx, host: str, what: str, body: str, *, timeout_s: float, py: bool = False, every: float = 3.0) -> str:
    dl = time.monotonic() + timeout_s
    last = ""
    while True:
        rc, out = (rpy if py else rsh)(ctx, host, body, check=False)
        last = out.strip()
        if rc == 0:
            say(f"READY {what} [{host}] {last.splitlines()[-1][:200] if last else ''}")
            return last
        if time.monotonic() > dl:
            raise Gate(f"{what} [{host}] after {timeout_s:.0f}s: {last[-800:]}")
        time.sleep(every)


def ensure_supervisor(ctx: Ctx, host: str) -> str:
    """On hosts without systemd (a rehearsal under a prefix) the kit's shim is the supervisor: one daemon per
    host, started once. On a real host systemd is already there."""
    if ctx.real():
        return "systemd"
    p = ctx.plan["paths"]
    pat = f"[m]eshd daemon --plan {p['plan']}"
    rsh(ctx, host, f"pgrep -f {shlex.quote(pat)} > /dev/null || \"$PY\" -m ops.launch.fine3.fleet.meshd daemon "
                   f"--plan {shlex.quote(p['plan'])} --host {shlex.quote(host)} --detach", timeout=120)
    return "shim"


def units_of(plan: dict, host: str, phase: str | None = None) -> list[dict]:
    return [u for u in plan["hosts"][host]["units"] if phase is None or u["phase"] == phase]


def ctl(ctx: Ctx, host: str, verb: str, unit: str, *, check: bool = True, timeout: float = 150.0) -> tuple[int, str]:
    from ops.launch.fine3.fleet.meshd import ctl_command

    return rsh(ctx, host, ctl_command(ctx.plan, verb, unit), check=check, timeout=timeout, pre=False)


def unit_log(ctx: Ctx, host: str, unit: str, lines: int = 400) -> str:
    from ops.launch.fine3.fleet.meshd import log_command

    return rsh(ctx, host, log_command(ctx.plan, unit, lines), check=False, pre=False)[1]


# ------------------------------------------------------------------------------------------- plan
def ceremony_env(plan: dict, overrides: dict[str, str]) -> dict[str, str]:
    p = plan["paths"]
    env = {"REPO": p["release"], "PY": p["python"], "WORK": p["work"], "PIN_DIR": p["pin_dir"], "PXP2P": p["pxp2p"],
           "SHAPE": plan["shape"], "PRODUCTION_FLAG": "--production" if plan["production"] else "",
           "CANON_ROOT": "", "VAL_DIR": "", "MIX_WEIGHTS": "", "CIDX_DIR": "", "LR_SCHED": ""}
    # the admission cap is the plan's (inventory `max_nodes`, default 16: PL.MAX_NODES_WITHOUT_SIGNED_TERMS); a
    # class may not be given more than the cap
    cap = int(plan.get("max_nodes") or PL.MAX_NODES_WITHOUT_SIGNED_TERMS)
    env["MAX_NODES"] = str(cap)
    env["CLASS_LIMITS"] = f"spark-gb10-128={min(200, cap)},m5max-128={min(200, cap)}"
    env.update(SHAPE_DEFAULTS.get(plan["shape"], SHAPE_DEFAULTS["*"]))
    env.update(overrides)
    try:
        asked = int(str(env["MAX_NODES"]).strip())
    except ValueError:
        raise SystemExit(f"REFUSED_CEREMONY_VALUE: MAX_NODES={env['MAX_NODES']!r} is not a number")
    refusal = PL.signed_terms_refusal(plan, asked)      # a cap given on the command line is judged like the plan's
    if refusal:
        raise SystemExit(refusal)
    return env


def genesis_sheets(plan: dict, repo: Path) -> tuple[str, str]:
    """The two ceremony sheets (bash), run ON the ceremony host: (1) template and prepare, (2) finalize,
    the policy read-back and the root key pin. They follow RUN_PRODUCTION_SHAPE.md sections 4 to 6.0 of this
    tree, with the addresses of the plan."""
    req = PL.tree_requires(repo)
    s = plan["sealed"]
    keys = plan["operator_keys"]
    n_rel = len(plan["relays"])
    from ops.launch.fine3.fleet.mobility import sheet_lines  # noqa: PLC0415 - the lines of a plan with mobility=true

    mob = sheet_lines(plan)
    head = ["#!/bin/bash", "# written by `fleetctl plan`; run ON the ceremony host, as the service user", "set -eu",
            'C="$(cd "$(dirname "$0")" && pwd)"', '. "$C/ceremony.env"',
            'cd "$REPO"; export PYTHONPATH="$REPO" PYTHONDONTWRITEBYTECODE=1',
            ': "${CANON_ROOT:?set CANON_ROOT in ceremony.env}" "${VAL_DIR:?}" "${MIX_WEIGHTS:?}" "${CIDX_DIR:?}" "${LR_SCHED:?}"']
    tmpl = ['"$PY" ops/launch/fine3/prodshape_ctl.py template --shape "$SHAPE" --out "$WORK/template_production_shape.json" \\',
            '  --port-base 9600 --tokens-per-step "$TOKENS_PER_STEP" --physical-inner-lr-ppm "$PHYS_LR_PPM" \\',
            ('  --checkpoint-free' if plan.get("checkpoint_free") else '  --checkpoint-min-free-gib "$CKPT_MIN_FREE_GIB"')
            + f' --owner-host-slots {int(plan["owner_slots"])} \\',
            *(['  --signed-terms \\'] if plan.get("signed_terms") else []),
            '  --set relay_tier_policy.relay_session_recovery=true \\',
            '  --set relay_tier_policy.authority_loss_exit_s=120 \\',
            *([f"  --set 'relay_tier_policy.store_recovery={json.dumps(plan['store_recovery'], separators=(',', ':'))}' \\"]
              if plan.get("store_recovery") else []),
            *([f"  --set 'relay_tier_policy.blackout_reentry={json.dumps(plan['blackout_reentry'], separators=(',', ':'))}' \\"]
              if plan.get("blackout_reentry") else []),
            *([f"  --set 'relay_tier_policy.wide_area={json.dumps(plan['wide_area'], separators=(',', ':'))}' \\"]
              if plan.get("wide_area") else []),
            *([f"  --set timing.T_hb_max={int(plan['t_hb_max_ms'])} \\"] if int(plan.get("t_hb_max_ms") or 0) > 0 else []),
            *(['  --set \'legacy_trunk_home.expert_lane_config.env.MESH_EVL_OWNER_HOST_REPLICA="1"\' \\',
               '  --set \'legacy_trunk_home.expert_lane_config.env.MESH_EVL_OWNER_HOST_REPLICA_CKPT_EVERY="0"\' \\',
               '  --set \'legacy_trunk_home.expert_lane_config.env.MESH_EVL_OWNER_HOST_REPLICA_ACK_S="5"\' \\']
              if plan.get("owner_state_per_host") == PL.OWNER_STATE_REPLICATED else []),
            *mob["template"],
            f'  --set relay_tier_policy.relay_count={n_rel} \\',
            '  --set update_guards.recorded_ledger=true' + (' \\' if req["learner_tier"] else "")]
    if req["learner_tier"]:
        tmpl.append("  --set 'learner_tier={\"v\":1,\"enabled\":true,\"mode\":\"two_tier\",\"session_lease_ms\":60000,"
                    "\"vouch_period_ms\":10000,\"max_learners_per_relay\":512,\"allow_zero_learners\":true}'")
    sc = plan.get("small_cohort_reference")
    if isinstance(sc, dict) and sc.get("enabled"):
        tmpl[-1] += " \\"
        tmpl += [
            "  --set update_guards.spot_data_span=true \\",
            f"  --set update_guards.small_cohort_reference_max_cohort={int(sc['max_cohort'])} \\",
            f"  --set update_guards.small_cohort_reference_min_cosine_ppm={int(sc['min_cosine_ppm'])} \\",
            f"  --set update_guards.small_cohort_reference_timeout_ms={int(sc['timeout_ms'])}",
        ]
    # Seal relay worker processes when requested AND allowed by the tree's policy (or proof run)
    if int(plan.get("relay_workers") or 0) > 1:
        wp_cls = PL.mobility_classes(repo).get("relay_tier_policy.worker_processes", "UNKNOWN")
        try:
            from mesh.control import production_policy as _PP
            wp_cls = str(_PP.classify_key("relay_tier_policy.worker_processes").policy_class.name)
        except Exception:  # noqa: BLE001
            pass
        if not plan.get("production") or wp_cls in ("ALLOWED", "REQUIRED"):
            tmpl[-1] += " \\"
            tmpl.append(f"  --set relay_tier_policy.worker_processes={int(plan['relay_workers'])}")
    prep = ['"$PY" -u ops/launch/fine3/launch_common.py prepare $PRODUCTION_FLAG \\',
            '  --work-dir "$WORK" --template "$WORK/template_production_shape.json" --stage-only --run-pki \\',
            '  --canon-root "$CANON_ROOT" --val-dir "$VAL_DIR" --mix-weights-json "$MIX_WEIGHTS" \\',
            '  --cidx-cache-dir "$CIDX_DIR" --lr-schedule-json "$LR_SCHED" \\',
            f'  --block-server-urls "{",".join(s["block_server_urls"])}" \\',
            f'  --tls-san-ips "{",".join(s["tls_san_ips"])}" \\',
            '  --per-host-certs-json "$C/per_host_certs.json" \\',
            '  --blocks-per-grant 4 --eval-every-steps 25 --eval-windows-per-node 4 \\']
    for v in plan["validators"]:
        prep.append(f'  --validator-pubkey-json "$C/pubkeys/{v["id"]}.pub.json" \\')
    prep += [f'  --open-admission-quorum {int(plan["validator_quorum"])} --open-admission-max-nodes "$MAX_NODES" \\',
             '  --open-admission-class-limits "$CLASS_LIMITS" \\',
             f'  --revocation-operator-pubkey "{keys.get("revocation_operator_pub", "")}" \\',
             '  --coordinator-pubkey "$C/pubkeys/admission_coordinator.pub" \\',
             f'  --relay-count {n_rel} --relay-hosts "{",".join(s["relay_hosts"])}" \\',
             '  --pxp2p "$PXP2P" 2>&1 | tail -3']
    st = plan.get("standby_store")
    if st:
        st_addrs = ",".join(x for x in (st.get("address"), st.get("hostname")) if x)
        prep.append(f'"$PY" -m ops.launch.fine3.fleet.hostcerts standby-cert --work-dir "$WORK" --name {shlex.quote(st["name"])} --addresses {shlex.quote(st_addrs)}')
    prep.append('grep -q \'"ca_cert_path"\' "$WORK/prep_info.json" && echo "PREPARE_DONE"')
    ref_keygen = []
    if isinstance(sc, dict) and sc.get("enabled"):
        ref_keygen = [
            'mkdir -p "$WORK/keys"',
            '"$PY" -m mesh.guards.spot_corpus --keygen --seed-file "$WORK/keys/reference-corpus.seed" --pub-file "$WORK/keys/reference-corpus.pub" > "$WORK/keys/reference-corpus.id"',
            'cp "$WORK/keys/reference-corpus.pub" "$WORK/keys/canon-allow-reference.pub"',
            'echo "REFERENCE_CORPUS_KEY_READY"',
        ]
    one = head + ['mkdir -p "$WORK"'] + tmpl + prep + ref_keygen + [""]
    outage = ("relay_loss_wait_s=${OUTAGE_WAIT_S},refused_completion_abandon_s=${REFUSED_ABANDON_S},"
              "no_progress_exit_s=${NO_PROGRESS_EXIT_S},generation_from_records=on"
              + (",start_relay_majority=on,heads_orphan_import=on,heads_journal_resume=on" if plan.get("outage_heads_resume") else ""))
    ckpt_flag = "" if plan.get("checkpoint_free") else " --checkpoint-every-minutes 45"
    fin = ['ZSTD_LIB="$("$PY" -c \'from mesh.runtime.trunk_syncer import zblob; print(zblob.library_identity())\')"',
           'case "$ZSTD_LIB" in zstandard:*) ;; *) echo "NO_ZSTANDARD_LIBRARY in $PY"; exit 1;; esac',
           '"$PY" -u ops/launch/fine3/launch_common.py finalize $PRODUCTION_FLAG \\',
           '  --work-dir "$WORK" --template "$WORK/template_production_shape.json" \\',
           f'  --relay-ip "{s["relay_hosts"][0] if s["relay_hosts"] else ""}" \\',
           '  --relay-specs-json "$C/relay_specs.json" --trunk-home-specs-json "$C/trunk_home_specs.json" \\',
           f'  --trunk-homes {int(plan["trunk_homes"])} \\',
           f'  --accum-rows "$ACCUM_ROWS" --microbatch-rows 1 --rate-mib-s 50.0{ckpt_flag} \\',
           f'  --trunk-outage "{outage}" \\',
           '  --view-handoff-budget-s 60 --trunk-publication-zstd-level 1 \\',
           '  --trunk-publication-zstd-library "$ZSTD_LIB" --trunk-offer-coding compact1 \\']
    if req["halt_resume_pubkey"]:
        fin.append(f'  --trunk-halt-resume-pubkey "{keys.get("halt_resume_operator_pub", "")}" \\')
    fin += OG.sheet_pause_lines(plan, repo, halt_key_sealed=bool(req["halt_resume_pubkey"]))   # the operator pause, with that key
    if req["learner_tier"]:
        fin.append('  --experimental-learner-tier \\')
    fin += [*mob["finalize"],
            '  --owner-host-genesis-bank "$WORK/owner_genesis_bank" \\',
            '  --pxp2p "$PXP2P" 2>&1 | tail -3',
            'ls "$WORK/run/run-object.cbor" "$WORK/run/cluster-genesis.cbor" "$WORK/cluster_public.json" "$WORK/owner_genesis_bank/manifest.cbor" > /dev/null',
            *mob["after_finalize"],
            '"$PY" ops/launch/fine3/prodshape_ctl.py policy-readback --work-dir "$WORK"' + mob["readback"],
            '"$PY" ops/launch/fine3/prodshape_ctl.py pins --work-dir "$WORK" --pin-dir "$PIN_DIR" --env-file "$C/run_public.env" | grep -E "^(TRUST_ROOT_SHA256|TLS_CA_SHA256|PINS_READY)"',
            'echo "FINALIZE_DONE"']
    two = head + ['test -f "$WORK/etcd_info.json" || { echo "etcd_info.json is missing: fleetctl genesis writes it once the voters have a quorum"; exit 1; }'] + fin + [""]
    return "\n".join(one), "\n".join(two)


def plan_summary(plan: dict) -> str:
    out = [f"# Plan of run `{plan['run_name']}` (shape {plan['shape']}, {'production' if plan['production'] else 'PROOF'} run)", "",
           "## Who runs what", "", "| host | private | public | roles | units |", "|---|---|---|---|---|"]
    for n, h in plan["hosts"].items():
        out.append(f"| {n} | {h['private_addr'] or '-'} | {h['public_addr'] or '-'} | {', '.join(h['roles'])} | "
                   f"{', '.join(u['instance'] for u in h['units']) or '-'} |")
    out += ["", "## What each host accepts (everything else inbound is dropped)", "", "| host | port | from | why |", "|---|---|---|---|"]
    for n, h in plan["hosts"].items():
        for r in h["firewall"]:
            out.append(f"| {n} | {r['proto']}/{r['port']} | {', '.join(r['sources'])} | {r['why']} |")
    s = plan["sealed"]
    out += ["", "## Addresses the run object seals", "",
            f"- relays: {', '.join(f'{r['public_ip']}:{r['backbone_port']}' for r in plan['relays'])}",
            f"- corpus servers: {', '.join(s['block_server_urls'])}",
            f"- control store (private): {', '.join(s['etcd_endpoints'])}",
            f"- admission: {s['admission_url']}   public parameters: {', '.join(s['params_urls'])}",
            f"- trusted dialers reach relays at their private addresses: `{plan['dial_map'] or '(none: no relay has two addresses)'}`", ""]
    return "\n".join(out)


def cmd_plan(a) -> int:
    ctx = Ctx(a)
    try:
        inv = PL.load_inventory(ctx.inventory)
    except (PL.InventoryError, ValueError, OSError) as exc:
        say(f"REFUSED_INVENTORY: {exc}")
        return 1
    plan = PL.build_plan(inv)
    bad = PL.check_plan(plan, repo=ctx.repo)
    if bad:
        for b in bad:
            say(b)
        if not any(ctx.plan_dir.glob("plan.json")):
            ctx.plan_dir.mkdir(parents=True, exist_ok=True)
        (ctx.plan_dir / "refusals.txt").write_text("\n".join(bad) + "\n")
        say(f"PLAN_REFUSED refusals={len(bad)} (nothing was written but {ctx.plan_dir / 'refusals.txt'})")
        return 1
    (ctx.plan_dir / "refusals.txt").unlink(missing_ok=True)
    written = PL.write_plan(plan, ctx.plan_dir)
    over = dict(x.split("=", 1) for x in (a.ceremony or []))
    env = ceremony_env(plan, over)
    one, two = genesis_sheets(plan, ctx.repo)
    cd = ctx.plan_dir / "ceremony"
    cd.mkdir(exist_ok=True)
    (cd / "genesis_1_prepare.sh").write_text(one)
    (cd / "genesis_2_finalize.sh").write_text(two)
    (cd / "ceremony.env").write_text("".join(f"{k}={shlex.quote(v)}\n" for k, v in env.items()))
    (ctx.plan_dir / "PLAN_SUMMARY.md").write_text(plan_summary(plan))
    for w in PL.plan_warnings(plan):
        say(f"WARNING {w}")
    say(f"PLAN_OK hosts={len(plan['hosts'])} voters={len(plan['voters'])} validators={len(plan['validators'])} "
        f"quorum={plan['validator_quorum']} relays={len(plan['relays'])} homes={len(plan['homes'])} owners={len(plan['owners'])} "
        f"dist={len(plan['dist'])} files={len(written) + 4} dir={ctx.plan_dir}")
    return 0


# ------------------------------------------------------------------------------------------- bootstrap, keys
def _release(ctx: Ctx, a) -> tuple[dict, Path]:
    from ops.launch.fine3.fleet import release as RL

    rd = ctx.plan_dir / "release"
    if (rd / "release.json").is_file() and not getattr(a, "rebuild_release", False):
        return RL.load_release(rd), rd
    binaries: dict[str, dict[str, Path]] = {}
    for arch in ("x86_64", "aarch64"):
        px, et = getattr(a, f"pxp2p_{arch}", ""), getattr(a, f"etcd_{arch}", "")
        if px or et:
            if not (px and et):
                raise SystemExit(f"--pxp2p-{arch} and --etcd-{arch} are given together")
            binaries[arch] = {"pxp2p": Path(px), "etcd": Path(et)}
    need = {h["arch"] for h in ctx.plan["hosts"].values()}
    if need - set(binaries):
        raise SystemExit(f"REFUSED_NO_BINARIES: the inventory has hosts of {sorted(need - set(binaries))}: give "
                         "--pxp2p-<arch> (cargo build --release in pxp2p/ of THIS tree, on a machine of that arch) "
                         "and --etcd-<arch>")
    return RL.build_release(ctx.repo, rd, binaries=binaries), rd


def cmd_bootstrap(a) -> int:
    from ops.launch.fine3.fleet.bootstrap import bootstrap_host

    ctx = Ctx(a)
    plan = ctx.plan
    rel, rd = _release(ctx, a)
    hosts = [a.host] if a.host else list(plan["hosts"])
    rep_dir = ctx.plan_dir / "bootstrap_reports"
    rep_dir.mkdir(exist_ok=True)

    def one(h: str) -> dict:
        try:
            r = bootstrap_host(plan, h, rel, rd, ctx.T(h), check_only=bool(a.check))
        except Exception as exc:  # noqa: BLE001 - reported per host
            r = {"host": h, "refusals": [f"{type(exc).__name__}: {exc}"], "changed": [], "not_shown": [], "facts": {}}
        env = (plan.get("python") or {}).get("host_env") or {}
        if env and not r.get("refusals") and not a.check:
            ctx.T(h).put_bytes("".join(f"{k}={v}\n" for k, v in sorted(env.items())).encode(), plan["paths"]["host_env"])
        if not r.get("refusals") and not a.check:
            r["supervisor"] = ensure_supervisor(ctx, h)
        (rep_dir / f"{h}{'.check' if a.check else ''}.json").write_text(json.dumps(r, indent=1, sort_keys=True) + "\n")
        return r

    with ThreadPoolExecutor(max_workers=4) as ex:
        reports = list(ex.map(one, hosts))
    not_shown: list[str] = []
    bad = 0
    for r in reports:
        f = r.get("facts") or {}
        say(f"BOOTSTRAP {r['host']} changed={len(r.get('changed') or [])} refusals={len(r.get('refusals') or [])} "
            f"arch={f.get('arch')} cores={f.get('cores')} time_synced={f.get('time_synced')} systemd={f.get('systemd')}")
        for x in r.get("refusals") or []:
            say(f"  REFUSED {r['host']}: {str(x)[:400]}")
            bad += 1
        for x in r.get("not_shown") or []:
            if x not in not_shown:
                not_shown.append(x)
    (ctx.plan_dir / "not_shown.json").write_text(json.dumps(not_shown, indent=1) + "\n")
    say(f"BOOTSTRAP_{'CHECK_' if a.check else ''}DONE hosts={len(reports)} changed_total={sum(len(r.get('changed') or []) for r in reports)} "
        f"refusals={bad} not_shown={len(not_shown)}")
    if bad:
        return 1
    if not a.check and not a.no_keys and not a.host:
        return cmd_keys(a)
    return 0


COORD_KEYGEN = r'''
import os
from pathlib import Path
from mesh.wire import envelope
d = Path(os.environ["KEYDIR"]); d.mkdir(parents=True, exist_ok=True); os.chmod(d, 0o700)
s = d / "admission_coordinator.seed"
if not s.exists():
    fd = os.open(s, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600); os.write(fd, os.urandom(32)); os.close(fd)
pub = envelope.pubkey_of_seed(s.read_bytes()); (d / "admission_coordinator.pub").write_bytes(pub)
print("PUB", pub.hex())
'''


def cmd_keys(a) -> int:
    """Host-local keys, each made on ITS host and never copied off; only public halves come back."""
    ctx = Ctx(a)
    plan = ctx.plan
    pk = ctx.plan_dir / "pubkeys"
    pk.mkdir(exist_ok=True)
    for v in plan["validators"]:
        vd = f"$KEYS/validator/{v['id']}"
        _, out = rsh(ctx, v["host"], f"""
if [ ! -f "{vd}/{v['id']}.pub.json" ]; then
  mkdir -p "{vd}"; chmod 700 "{vd}"
  "$PY" -u ops/launch/fine3/launch_common.py init-validator --validator-id {v['id']} --validator-dir "{vd}" > /dev/null
fi
n=$(ls "{vd}" | grep -c '\\.seed$' || true); [ "$n" = 1 ] || {{ echo "validator dir holds $n seeds"; exit 1; }}
echo PUBJSON $(base64 -w0 "{vd}/{v['id']}.pub.json")
""", timeout=120, user="mesh-validator")
        raw = base64.b64decode(re.search(r"PUBJSON (\S+)", out).group(1))
        (pk / f"{v['id']}.pub.json").write_bytes(raw)
        say(f"KEY validator {v['id']} host={v['host']} made_on_its_host pub_sha256={hashlib.sha256(raw).hexdigest()[:16]}")
    for g in plan["gateways"]:
        _, out = rsh(ctx, g["host"], "export KEYDIR=\"$KEYS/admission_coordinator\"\n\"$PY\" - <<'__PY__'\n" + COORD_KEYGEN + "\n__PY__\n", timeout=120, user="mesh-gateway")
        pub = bytes.fromhex(re.search(r"PUB ([0-9a-f]{64})", out).group(1))
        (pk / "admission_coordinator.pub").write_bytes(pub)
        say(f"KEY admission_coordinator host={g['host']} made_on_its_host pub_sha256={hashlib.sha256(pub).hexdigest()[:16]}")
    owners = []
    for o in plan["owners"]:
        _, out = rsh(ctx, o["host"], """
mkdir -p "$KEYS/owner_host/key" "$STATE/owner_host/work" "$OWNER_STATE"; chmod 700 "$KEYS/owner_host" "$KEYS/owner_host/key"
"$PY" -u -m mesh.runtime.expert_owner_host keygen --host-key-dir "$KEYS/owner_host/key" | tail -1
""", timeout=120, user="mesh-owner")
        pub = out.strip().splitlines()[-1].strip()
        if not re.fullmatch(r"[0-9a-f]{64}", pub):
            raise Gate(f"owner host keygen on {o['host']}: {out[-300:]}")
        owners.append(pub)
        say(f"KEY owner_host host={o['host']} made_on_its_host pub={pub[:16]}")
    (pk / "owner_hosts_allowed.txt").write_text("\n".join(owners) + "\n")
    allowed = shlex.quote(plan["paths"]["etc"] + "/owner_hosts_allowed.txt")
    for v in plan["validators"]:
        rsh(ctx, v["host"], f"cat > {allowed} <<'__A__'\n" + "\n".join(owners) + "\n__A__\nchmod 644 " + allowed, root=True, pre=False)
    say(f"KEYS_DONE validators={len(plan['validators'])} coordinators={len(plan['gateways'])} owner_hosts={len(owners)} "
        "(the root key, the revocation operator key and the halt operator key are not made or read by the kit)")
    return 0


# ------------------------------------------------------------------------------------------- distribute
def select_files(plan: dict, host: str, files: list[str], private: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """(files of the ceremony work tree this host gets, private files withheld from it).

    ``files``: every regular file of the work tree, relative. ``private``: path or directory prefix -> the hosts
    that own it (their own keys). A file under a private prefix goes to its owners only. Anything that looks
    like a key and has no owner goes to nobody."""
    h = plan["hosts"][host]
    roles = set(h["roles"])
    out, withheld = [], []
    owned_prefixes = sorted(private, key=len, reverse=True)
    for f in files:
        name = f.rsplit("/", 1)[-1]
        top = f.split("/", 1)[0]
        if name in NEVER_NAMES:
            continue
        if f.startswith("keys/"):
            # of the ceremony's key directory only public halves leave, plus keys/canon-replica.seed to replica hosts
            # and keys/reference-corpus.seed to home hosts only
            if name.endswith(".pub"):
                out.append(f)
            elif f == "keys/canon-replica.seed":
                (out if host in KA.replica_hosts(plan) else withheld).append(f)
            elif f == "keys/reference-corpus.seed":
                (out if host in KA.home_hosts(plan) else withheld).append(f)
            else:
                withheld.append(f)
            continue
        if any(f.startswith(f"volumes/relay-{r['index']}/") for r in plan["relays"] if r.get("runtime")):
            continue        # a relay key made during the run: its volume was made on its own host, the ceremony's copy is the lost relay's
        owner = next((p for p in owned_prefixes if f == p or f.startswith(p.rstrip("/") + "/")), None)
        if owner is not None:
            (out if host in private[owner] else withheld).append(f)
            continue
        if KA.looks_private(f):         # a key (or a kept older copy of one) that the map gives to nobody
            withheld.append(f)
            continue
        if "/" not in f:
            if not SKIP_TOP.match(f):
                out.append(f)
        elif top in COMMON_DIRS or top in ("pki", "tls"):
            out.append(f)
        elif top == "owner_genesis_bank" and "owner" in roles:
            out.append(f)
        elif top == "export" and "home" in roles:
            out.append(f)
    return sorted(set(out)), sorted(set(withheld))


PRIVATE_MAP = r'''
import json, os
from pathlib import Path
work = Path(os.environ["WORK"])
plan = json.loads(Path(os.environ["PLAN"]).read_text())
priv, users = {}, {}
def rel(p):
    p = Path(p)
    try: return str(p.resolve().relative_to(work.resolve()))
    except ValueError: return None
def own(path, hosts, user):
    r = rel(path)
    if r:
        priv[r] = sorted(set(priv.get(r, []) + list(hosts))); users[r] = user
pki = json.loads((work / "cluster_info.json").read_text()).get("tls_pki") or {} if (work / "cluster_info.json").is_file() else {}
prep = json.loads((work / "prep_info.json").read_text()).get("pki") or {}
def key_of(section, i):
    c = (pki.get(section) or {}).get(str(i)) or (prep.get(section) or {}).get(str(i)) or {}
    return c.get("key_path")
for v in plan["voters"]:
    if key_of("etcd_voters", v["index"]): own(key_of("etcd_voters", v["index"]), [v["host"]], "mesh-voter")
st = plan.get("standby_store")
if st:
    sk = key_of("etcd_voters", st["name"]) or (work / "pki" / "etcd_voters" / f"{st['name']}.key")
    if Path(sk).is_file(): own(sk, [st["host"]], "mesh-voter")
for r in plan["relays"]:
    own(work / "volumes" / f"relay-{r['index']}", [r["host"]], "mesh-relay")
    if key_of("relays", r["index"]): own(key_of("relays", r["index"]), [r["host"]], "mesh-relay")
for v in plan["validators"]:
    own(work / "pki" / "validators" / f"{v['id']}.key", [v["host"]], "mesh-validator")
adm = pki.get("admission") or prep.get("admission") or {}
adm_signers = adm.get("signers") if isinstance(adm, dict) and isinstance(adm.get("signers"), dict) else {}
for v in plan["validators"]:
    sc = adm_signers.get(v["id"]) or {}
    if sc.get("key_path"):
        own(sc["key_path"], [v["host"]], "mesh-validator")
    else:
        kp = work / "pki" / "admission" / f"admission-signer-{v['id']}.key"
        if kp.is_file():
            own(kp, [v["host"]], "mesh-validator")
gw_hosts = [g["host"] for g in plan.get("gateways") or []]
if gw_hosts:
    adm_coord = adm.get("coordinator") if isinstance(adm, dict) and isinstance(adm.get("coordinator"), dict) else {}
    if adm_coord.get("key_path"):
        own(adm_coord["key_path"], gw_hosts, "mesh-gateway")
    elif (work / "pki" / "admission" / "admission-coordinator.key").is_file():
        own(work / "pki" / "admission" / "admission-coordinator.key", gw_hosts, "mesh-gateway")
    adm_cli = adm.get("coordinator_client") if isinstance(adm, dict) and isinstance(adm.get("coordinator_client"), dict) else {}
    if adm_cli.get("key_path"):
        own(adm_cli["key_path"], gw_hosts, "mesh-gateway")
    elif (work / "pki" / "admission" / "admission-coordinator-client.key").is_file():
        own(work / "pki" / "admission" / "admission-coordinator-client.key", gw_hosts, "mesh-gateway")
if (work / "attestation_releases").is_dir():
    rel_val_hosts = sorted({r["host"] for r in plan["relays"]} | {v["host"] for v in plan["validators"]})
    own(work / "attestation_releases", rel_val_hosts, "")
for h in plan["homes"]:
    own(work / "trunk_home_keys" / f"home-{h['home_index']}.key", [h["host"]], "mesh-home")
    if key_of("trunk_homes", h["home_index"]): own(key_of("trunk_homes", h["home_index"]), [h["host"]], "mesh-home")
if (work / "keys" / "reference-corpus.seed").is_file():
    own(work / "keys" / "reference-corpus.seed", sorted({h["host"] for h in plan["homes"]}), "mesh-home")
cc = (pki.get("control_client") or prep.get("control_client") or {})
# a tree made with a certificate per host (fleet/hostcerts.py): the file at the standard path is the ceremony host's
# own, every other host's stands under hosts/<host>/ and goes to that host alone; the origin's corpus key goes to the
# origin alone. A tree made before that: one client key for every host, one corpus key for every corpus host.
cc_hosts, tls_hosts = work / "pki" / "control_client" / "hosts", work / "tls" / "hosts"
cc_roles = work / "pki" / "control_client" / "roles"
per_host = cc_hosts.is_dir() or tls_hosts.is_dir()
cer = [plan["ceremony"]]
if cc.get("key_path"): own(cc["key_path"], cer if per_host else sorted(plan["hosts"]), "")      # every trusted role: readable by the group
if (work / "pki" / "control_client" / "store-admin.key").is_file():
    own(work / "pki" / "control_client" / "store-admin.key", cer, "")
if (work / "pki" / "control_client" / "store-admin.crt").is_file():
    own(work / "pki" / "control_client" / "store-admin.crt", cer, "")
if (work / "pki" / "control_client" / "role-owner.key").is_file():
    own(work / "pki" / "control_client" / "role-owner.key", cer, "mesh-owner")
if (work / "pki" / "control_client" / "role-owner.crt").is_file():
    own(work / "pki" / "control_client" / "role-owner.crt", cer, "mesh-owner")
if (work / "pki" / "control_client" / "role-home.key").is_file():
    own(work / "pki" / "control_client" / "role-home.key", cer, "mesh-home")
if (work / "pki" / "control_client" / "role-home.crt").is_file():
    own(work / "pki" / "control_client" / "role-home.crt", cer, "mesh-home")
dist = [d["host"] for d in plan["dist"]]
origins = [d["host"] for d in plan["dist"] if d["kind"] == "origin"]
for p in (work / "tls").glob("*.key"): own(p, (origins if p.name == "canon-origin.key" else cer) if per_host else dist, "mesh-dist")
if per_host:        # the ceremony host's own pairs at the standard paths: their certificates stay with their keys
    if cc.get("cert_path"): own(cc["cert_path"], cer, "")
    if (work / "tls" / "canon-replica.crt").is_file(): own(work / "tls" / "canon-replica.crt", cer, "mesh-dist")
for base, user in ((cc_hosts, ""), (tls_hosts, "mesh-dist")):
    if base.is_dir():
        for d in sorted(base.iterdir()):
            if d.is_dir(): own(d, [d.name] if d.name in plan["hosts"] else [], user)
if cc_roles.is_dir():
    for d in sorted(cc_roles.iterdir()):
        if not d.is_dir():
            continue
        holders = [d.name] if d.name in plan["hosts"] else []
        for f in sorted(d.iterdir()):
            if f.is_file():
                u = "mesh-home" if f.name.startswith("role-home") else "mesh-owner"
                own(f, holders, u)
files = [str(p.relative_to(work)) for p in sorted(work.rglob("*")) if p.is_file() and not p.is_symlink()
         and not str(p.relative_to(work)).startswith(("etcd/", "trunk_home_state/", "logs/", "canon_server_state/"))]
print("MAP " + json.dumps({"private": priv, "users": users, "files": files, "per_host": per_host}))
'''


def _pipe_tree(ctx: Ctx, src_host: str, dst_host: str, files: list[str], *, timeout: float = 3600.0) -> None:
    """Stream the listed files of the work tree from the ceremony host to ``dst_host`` through this machine."""
    plan = ctx.plan
    work = shlex.quote(plan["paths"]["work"])
    src, dst = ctx.T(src_host), ctx.T(dst_host)
    lst = "\n".join(files) + "\n"
    listing = f"{plan['paths']['var']}/xfer_{dst_host}.lst"
    rsh(ctx, src_host, f"cat > {shlex.quote(listing)} <<'__L__'\n{lst}__L__\n", pre=False)
    out_cmd = wrap(plan, f"tar -C {work} -cf - --files-from {shlex.quote(listing)}")
    # --skip-old-files: a file the host already holds is never overwritten (a relay's volume and a home's state
    # are live; the ceremony's copy of them is older)
    in_cmd = wrap(plan, f"mkdir -p {work} && tar -C {work} -xf - --no-same-owner --skip-old-files")
    p = subprocess.Popen(src._argv(out_cmd, True), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rc, out, err = dst.exec(in_cmd, stdin=p.stdout, timeout=timeout)
    p.stdout.close()
    serr = p.stderr.read().decode("utf-8", "replace")
    if p.wait() != 0 or rc != 0:
        raise Gate(f"distribute {src_host} -> {dst_host}: tar out exit {p.returncode} {serr[-300:]}; tar in exit {rc} {(out + err)[-300:]!r}")
    rsh(ctx, src_host, f"rm -f {shlex.quote(listing)}", pre=False)


def _work_map(ctx: Ctx) -> dict:
    cer = ctx.plan["ceremony"]
    _, out = rsh(ctx, cer, f"export WORK PLAN={shlex.quote(ctx.plan['paths']['plan'])}\n\"$PY\" - <<'__PY__'\n" + PRIVATE_MAP + "\n__PY__\n", timeout=300)
    return KA.refine_map(ctx.plan, json.loads(out[out.index("MAP ") + 4:].splitlines()[0]))


BULK_DIRS = ("trunk_genesis/", "owner_genesis_bank/", "canon_stage/", "export/")


def distribute(ctx: Ctx, hosts: list[str] | None = None, *, only_store: bool = False, no_bulk: bool = False) -> None:
    plan = ctx.plan
    cer = plan["ceremony"]
    m = _work_map(ctx)
    crl = ""
    if HC.CRL in m["files"]:
        # the run's list of revoked control store client certificates (public): the voters read it on their own hosts at
        # every new connection, and it CHANGES (hostcerts issue --replace, revoke). The copy below never overwrites, so
        # the list is carried apart, whole, and moved into place.
        _, out = rsh(ctx, cer, _env_py({}, f"import base64, os; print('CRL ' + base64.b64encode(open(os.environ['WORK'] + '/{HC.CRL}', 'rb').read()).decode())"))
        crl = out[out.index("CRL ") + 4:].split()[0]
    for h in hosts or [n for n in plan["hosts"] if n != cer]:
        if h == cer:
            continue
        files, withheld = select_files(plan, h, m["files"], m["private"])
        if only_store:
            files = [f for f in files if f == "prep_info.json" or f.startswith("pki/")]
        if no_bulk:
            files = [f for f in files if not f.startswith(BULK_DIRS)]
        if not files:
            continue
        if m.get("per_host"):
            # the copy never overwrites a file the host holds; its own client and corpus pairs under hosts/<host>/ are
            # the one exception (a pair issued again on the ceremony host must arrive): they are taken away first and
            # come back with the copy. The installed copies at the standard paths stay until the new ones are put.
            rsh(ctx, h, HC.clear_own_shell(plan["paths"]["work"], h, files), pre=False)
        _pipe_tree(ctx, cer, h, files)
        if m.get("per_host"):
            # the host's own client and corpus pairs to the paths its launchers read (fleet/hostcerts.py)
            rsh(ctx, h, HC.install_shell(plan["paths"]["work"], h))
        if crl and HC.CRL in files:
            rsh(ctx, h, _env_py({}, "import base64, os\n"
                                    f"p = os.environ['WORK'] + '/{HC.CRL}'; os.makedirs(os.path.dirname(p), exist_ok=True)\n"
                                    f"open(p + '.tmp', 'wb').write(base64.b64decode('{crl}')); os.chmod(p + '.tmp', 0o644); os.replace(p + '.tmp', p)\n"
                                    "print('CLIENT_CRL_PUT')"))
        names = " -o ".join(f"-name {shlex.quote(n)}" for n in NEVER_NAMES)
        _, out = rsh(ctx, h, f"find \"$WORK\" -type f \\( {names} \\) | head -5; echo FOUND_END")
        bad = [ln for ln in out.splitlines() if ln.strip() and "FOUND_END" not in ln]
        if bad:
            raise Gate(f"distribute: a file that must never leave the ceremony host is on {h}: {bad}")
        own = "not applied (a rehearsal under a prefix has one user)"
        if ctx.real():
            lines = [f"[ -e {shlex.quote(d['path'])} ] && chown -R {d['owner']}:{d['group']} {shlex.quote(d['path'])} && chmod {d['mode']} {shlex.quote(d['path'])} || true"
                     for d in plan["hosts"][h]["dirs"] if d["owner"] != "root"]
            g, w = plan["service_group"], plan["paths"]["work"]
            for rel, owners in m["private"].items():
                if h in owners:
                    u = (m.get("users") or {}).get(rel) or "root"
                    q = shlex.quote(f"{w}/{rel}")
                    lines.append(f"[ -e {q} ] && chown -R {u}:{g} {q} && chmod -R {'g+rX,o-rwx' if u == 'root' else 'go-rwx'} {q} || true")
            for src, dst in (HC.install_pairs(h) if m.get("per_host") else ()):
                ent = KA.owner_of(m["private"], src)      # the installed copy of this host's own pair: its source's user
                if ent is not None and h in m["private"][ent]:
                    u = (m.get("users") or {}).get(ent) or "root"
                    q = shlex.quote(f"{w}/{dst}")
                    lines.append(f"[ -e {q} ] && chown {u}:{g} {q} && chmod {'g+rX,o-rwx' if u == 'root' else 'go-rwx'} {q} || true")
            rsh(ctx, h, f"chgrp -R {plan['service_group']} \"$WORK\" && chmod -R g+rX \"$WORK\"\n" + "\n".join(lines), timeout=600)
            own = "each role's material owned by its user"
        say(f"DISTRIBUTED {h} files={len(files)} private_files_withheld={len(withheld)} forbidden_names_found=0 ownership={own}")


def apply_ceremony_owners(ctx: Ctx) -> None:
    """On the ceremony host the roles' own directories inside the work tree exist only after the ceremony."""
    plan = ctx.plan
    cer = plan["ceremony"]
    late = plan["hosts"][cer].get("owned_after_ceremony") or []
    lines = []
    if ctx.real() and late:
        lines = [f"[ -e {shlex.quote(d['path'])} ] && chown -R {d['owner']}:{d['group']} {shlex.quote(d['path'])} && chmod {d['mode']} {shlex.quote(d['path'])} || true"
                 for d in late]
    if ctx.real():
        # the ceremony tree holds the root seed, the CA key and every OTHER host's keys: after the tree is made readable
        # by the service group, each private file goes to the one role of this host that reads it, or to nobody
        lines = (lines if late else []) + KA.ceremony_lines(plan, _work_map(ctx))
        rsh(ctx, cer, f"chgrp -R {plan['service_group']} \"$WORK\" && chmod -R g+rX \"$WORK\"\n" + "\n".join(lines), timeout=600)


def cmd_distribute(a) -> int:
    ctx = Ctx(a)
    distribute(ctx, [a.host] if a.host else None)
    if KA.audit(sys.modules[__name__], ctx):
        return 2
    say("DISTRIBUTE_DONE (the corpus is not copied by the kit: it must be at the path of CANON_ROOT on the ceremony "
        "host and on the corpus origin)")
    return 0


# ------------------------------------------------------------------------------------------- gates
STORE_GATE = r'''
import json, os, sys
from pathlib import Path
from mesh.control.client import EtcdControlStore
from mesh.runtime.backbone import tls as B
work = Path(os.environ["WORK"]); plan = json.loads(Path(os.environ["PLAN"]).read_text())
pki = json.loads((work / "prep_info.json").read_text())["pki"]; cc = pki["control_client"]
ctx = B.make_etcd_ssl_context(ca_path=str(pki["ca_cert_path"]), cert_path=str(cc["cert_path"]), key_path=str(cc["key_path"]))
ids = {}
down = {}
for v in plan["voters"]:
    try:
        st = EtcdControlStore([v["client_url"]], timeout=3.0, ssl_context=ctx); st.get("__probe__"); ids[v["name"]] = format(int(st.cluster_id), "x")
    except Exception as exc:
        down[v["name"]] = type(exc).__name__
need = len(plan["voters"]) if os.environ.get("NEED_ALL", "1") == "1" else len(plan["voters"]) // 2 + 1
if len(ids) < need or len(set(ids.values())) != 1 or "0" in ids.values():
    print("voters disagree, are too few or have no cluster id:", ids, "not answering:", down); sys.exit(1)
cid = next(iter(ids.values()))
if os.environ.get("WRITE_INFO") == "1":
    P = plan["ports"]
    info = {"cluster_id_hex": cid, "endpoints": [v["client_url"] for v in plan["voters"]],
            "nodes": [{"name": v["name"], "client": v["client_url"], "peer": v["peer_url"], "metrics": v["metrics_url"],
                       "data": plan["paths"]["state"] + "/voter/etcd/" + v["name"]} for v in plan["voters"]],
            "client_ports": [v["client_port"] for v in plan["voters"]], "etcd_bin": plan["paths"]["etcd"], "tls_enabled": True,
            "written_by": "fleetctl genesis (the voters run on their own hosts)"}
    (work / "etcd_info.json").write_text(json.dumps(info, indent=2))
print(f"{len(ids)} of {len(plan['voters'])} voters answer, one cluster id {cid}" + (f"; NOT answering: {sorted(down)}" if down else ""))
'''

HTTP_GATE = r'''
import json, os, ssl, sys, urllib.request
ok = True
for url in os.environ["URLS"].split(","):
    try:
        if url.startswith("https"):
            ctx = ssl.create_default_context(cafile=os.environ["CA"])
            cc = os.environ.get("CLIENT_CERT") or os.environ.get("CERT", "")
            ck = os.environ.get("CLIENT_KEY") or os.environ.get("KEY", "")
            if cc and ck and os.path.isfile(cc) and os.path.isfile(ck):
                ctx.load_cert_chain(certfile=cc, keyfile=ck)
        else:
            ctx = None
        with urllib.request.urlopen(url, timeout=5, context=ctx) as r:
            body = r.read(8 << 20).decode("utf-8", "replace")
            need = os.environ.get("NEED", "")
            if r.status != 200 or (need and need not in body.replace(" ", "")):
                ok = False; print(url, r.status, body[:200])
    except Exception as exc:
        ok = False; print(url, type(exc).__name__, exc)
if not ok: sys.exit(1)
print("answered 200:", os.environ["URLS"])
'''


def _env_py(env: dict[str, str], code: str) -> str:
    ex = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
    return f"export WORK {ex}\n\"$PY\" - <<'__PY__'\n{code}\n__PY__\n"


def gate_store(ctx: Ctx, *, write_info: bool = False, timeout_s: float = 120.0, need_all: bool = True,
               hosts: list[str] | None = None) -> None:
    plan = ctx.plan
    hosts = hosts or ([plan["ceremony"]] if write_info else sorted({v["host"] for v in plan["voters"]}))
    for h in hosts:
        wait_gate(ctx, h, "control store quorum", _env_py({"PLAN": plan["paths"]["plan"], "WRITE_INFO": "1" if write_info else "0",
                                                          "NEED_ALL": "1" if need_all else "0"}, STORE_GATE), timeout_s=timeout_s)


def _ca(plan: dict) -> str:
    return plan["paths"]["work"] + "/pki/tls_ca.crt"


def _adm_client(plan: dict) -> dict[str, str]:
    w = plan["paths"]["work"] + "/pki/admission"
    return {"CLIENT_CERT": w + "/admission-coordinator-client.crt", "CLIENT_KEY": w + "/admission-coordinator-client.key"}


def _unit_active(plan: dict, unit: str) -> str:
    """A shell line that fails, with the unit's last log lines, when the unit is not active."""
    from ops.launch.fine3.fleet.meshd import ctl_command, log_command

    return (f"{ctl_command(plan, 'is-active', unit)} > /dev/null || {{ echo 'unit {unit} is not active'; "
            f"{log_command(plan, unit, 5)}; exit 1; }}")


def _log_gate(ctx: Ctx, host: str, unit: str, token: str, what: str, timeout_s: float) -> None:
    from ops.launch.fine3.fleet.meshd import ctl_command, log_command

    body = (f"{ctl_command(ctx.plan, 'is-active', unit)} > /dev/null || {{ echo 'unit {unit} is not active'; "
            f"{log_command(ctx.plan, unit, 5)}; exit 1; }}\n"
            f"{log_command(ctx.plan, unit, 4000)} | grep -m1 -F -- {shlex.quote(token)} || {{ echo 'no {token} yet'; "
            f"{log_command(ctx.plan, unit, 3)}; exit 1; }}")
    wait_gate(ctx, host, what, body, timeout_s=timeout_s)


SIDECAR_DOWN = "SIDECAR_START_RETRY|SIDECAR_START_DEFERRED|sidecar startup refused|sidecar publication failed|dynamic relay stopped"


def sidecar_gate(r: dict) -> str:
    """A relay is ready when its SIDECAR serves, not when its ports once answered: the launcher's ready line is
    printed when both ports answered once, and a sidecar that ends at every start opens its port each time
    (rehearsal r6: `up` passed every gate with no sidecar of any relay running; learners could not join). The
    relay's own log must hold none of the sidecar's start failures in its last lines, and the sidecar's port must
    answer."""
    log = f"\"$WORK\"/relay-{r['index']}.log"
    return (f"if tail -n 12 {log} 2>/dev/null | grep -E -m1 {shlex.quote(SIDECAR_DOWN)}; then "
            f"echo 'the sidecar of relay {r['index']} is not serving (its last start failed)'; exit 1; fi\n"
            f"\"$PY\" -c 'import socket; socket.create_connection((\"{r['private_ip']}\", {r['discovery_port']}), 3).close(); "
            f"print(\"sidecar port {r['discovery_port']} answers and the relay log shows no failed start\")'")


def gate_phase(ctx: Ctx, phase: str, *, only_host: str | None = None, skip_kinds: tuple = (), timeout_scale: float = 1.0,
               only_kinds: tuple = ()) -> None:
    """``only_kinds`` (restart-role): of a validator's units only these are judged. A unit that was NOT started again
    is not asked for its start line: after hours that line is no longer among the lines the gate reads (rehearsal
    r5: every restart of an admission signer waited 120 s for the untouched ownership validator and failed)."""
    want = lambda kind: not only_kinds or kind in only_kinds  # noqa: E731
    plan = ctx.plan
    P = plan["ports"]
    p = plan["paths"]
    if phase == "validators" and "admission-signer" in skip_kinds:
        return
    if phase == "gateway" and "admission-coordinator" in skip_kinds:
        return
    if phase == "store":
        if only_host is None:
            gate_store(ctx)
        elif "voter" not in skip_kinds:
            gate_store(ctx, hosts=[only_host])
        else:
            gate_store(ctx, hosts=[only_host], need_all=False)
        st = plan.get("standby_store")
        if st and "store-standby" not in skip_kinds and only_host in (None, st["host"]):
            unit = PL.unit_name(plan, "store-standby:0")
            wait_gate(ctx, st["host"], "standby store member", f"""
{_unit_active(plan, unit)}
"$PY" -c 'import socket; socket.create_connection(("{st["address"]}", {st["client_port"]}), 3).close(); print("standby store listening on {st["address"]}:{st["client_port"]}")'""", timeout_s=120)
    elif phase == "relays":
        for r in plan["relays"]:
            if only_host in (None, r["host"]):
                _log_gate(ctx, r["host"], PL.unit_name(plan, f"relay:{r['index']}"), "RELAY_READY index=", f"relay {r['index']}", 600 * timeout_scale)
                wait_gate(ctx, r["host"], f"relay {r['index']} sidecar serves", sidecar_gate(r), timeout_s=300 * timeout_scale, every=5.0)
    elif phase == "validators":
        for v in plan["validators"]:
            if only_host in (None, v["host"]):
                if want("admission-signer"):
                    if v["signer_url"].startswith("https://") and plan.get("gateways"):
                        probe_host = plan["gateways"][0]["host"]
                        wait_gate(ctx, probe_host, f"admission signer {v['id']}",
                                  _env_py({"URLS": v["signer_url"] + "/healthz", "CA": _ca(plan), **_adm_client(plan)}, HTTP_GATE),
                                  timeout_s=90)
                    elif v["signer_url"].startswith("https://"):
                        wait_gate(ctx, v["host"], f"admission signer {v['id']} (TLS listener)", f"""
{_unit_active(plan, PL.unit_name(plan, f"admission-signer:{v['id']}"))}
"$PY" -c 'import socket; socket.create_connection(("{v["address"]}", {P["admission_signer"]}), 3).close(); print("listening on {v["address"]}:{P["admission_signer"]}")'""", timeout_s=90)
                    else:
                        wait_gate(ctx, v["host"], f"admission signer {v['id']}", _env_py({"URLS": v["signer_url"] + "/healthz", "CA": _ca(plan)}, HTTP_GATE), timeout_s=90)
                if plan.get("signed_terms") and want("term-signer"):
                    _log_gate(ctx, v["host"], PL.unit_name(plan, f"term-signer:{v['id']}"), "TERM_SIGNER_READY", f"term signer {v['id']}", 120)
                if v.get("rotated_in"):
                    continue    # no ownership validator and no relay membership validator: both read the sealed set
                if want("ownership-validator"):
                    _log_gate(ctx, v["host"], PL.unit_name(plan, f"ownership-validator:{v['id']}"), "VALIDATOR_READY", f"ownership validator {v['id']}", 120)
                if PL.needs_relay_validators(plan) and want("relay-validator"):
                    wait_gate(ctx, v["host"], f"relay membership validator {v['id']}", f"""
{_unit_active(plan, PL.unit_name(plan, f"relay-validator:{v['id']}"))}
"$PY" -c 'import socket; socket.create_connection(("{v['address']}", {P['relay_validator']}), 3).close(); print("listening on {v['address']}:{P['relay_validator']}")'""", timeout_s=120)
    elif phase == "gateway":
        for g in plan["gateways"]:
            if only_host not in (None, g["host"]):
                continue
            urls = ",".join(v["signer_url"] + "/healthz" for v in plan["validators"])
            wait_gate(ctx, g["host"], "signers reached from the gateway, through their firewalls",
                      _env_py({"URLS": urls, "CA": _ca(plan), **_adm_client(plan)}, HTTP_GATE), timeout_s=90)
            coord_scheme = "https" if str(g.get("admission_url", "")).startswith("https://") else "http"
            wait_gate(ctx, g["host"], "admission coordinator",
                      _env_py({"URLS": f"{coord_scheme}://127.0.0.1:{P['admission_coordinator']}/healthz", "CA": _ca(plan)}, HTTP_GATE), timeout_s=90)
            wait_gate(ctx, g["host"], "public parameters under both pins", f"""
TR=$(sha256sum "$PIN" | cut -d' ' -f1)
CA=$("$PY" -c 'import sys; from mesh.runtime.backbone.tls import cert_der_sha256; print(cert_der_sha256(open(sys.argv[1],"rb").read()).hex())' {shlex.quote(_ca(plan))})
"$PY" ops/launch/fine3/prodshape_ctl.py wait public-params --work-dir "$WORK" --url https://127.0.0.1:{P['public_params']} --trust-root-sha256 "$TR" --tls-ca-sha256 "$CA" --timeout-s 5
""", timeout_s=120)
    elif phase == "dist":
        for d in plan["dist"]:
            if only_host not in (None, d["host"]):
                continue
            wait_gate(ctx, d["host"], f"corpus {d['kind']}", _env_py({"URLS": f"https://127.0.0.1:{d['canon_port']}/healthz", "CA": _ca(plan)}, HTTP_GATE), timeout_s=180)
            if d["kind"] == "replica":
              wait_gate(ctx, d["host"], "release server and blob mirror ports", f"""
"$PY" -c 'import socket,sys
for p in ({P['release']},{P['blob_mirror']}):
    socket.create_connection(("127.0.0.1",p),3).close()
print("ports open")'""", timeout_s=60)
        if only_host is None and plan["dist"]:
            # on a replica host: the check signs as a replica (keys/canon-replica.seed), which the origin does not hold
            o = next((d for d in plan["dist"] if d["kind"] == "replica"), plan["dist"][0])
            urls = ",".join(d["trusted_canon_url"] for d in plan["dist"])
            wait_gate(ctx, o["host"], "a real block fetched and verified from every corpus server",
                      f"\"$PY\" -u ops/launch/fine3/launch_common.py verify-canon-servers --work-dir \"$WORK\" --root-pub \"$PIN\" --urls {shlex.quote(urls)} | cut -c1-200",
                      timeout_s=180, every=10)
        # what each server last SAW of its member store and its origin (`/healthz` is 200 whenever the process lives);
        # passive, so it is asked after the fetch above
        OG.gate_deep(sys.modules[__name__], ctx, only_host=only_host, after_fetch=only_host is None)
    elif phase == "watch":
        OG.gate_watch(sys.modules[__name__], ctx, only_host=only_host)
    elif phase == "homes":
        for h in plan["homes"]:
            if only_host in (None, h["host"]):
                wait_gate(ctx, h["host"], f"trunk home {h['home_index']} started",
                          _env_py({"URLS": f"http://127.0.0.1:{h['status_port']}/status", "CA": _ca(plan), "NEED": '"started":true'}, HTTP_GATE), timeout_s=600 * timeout_scale)
        sc = plan.get("small_cohort_reference")
        want_native_ref = (isinstance(sc, dict) and sc.get("enabled")) or (
            str((plan.get("python") or {}).get("reference_backend") or "") == "native_cpu"
        )
        if want_native_ref:
            for hh in sorted({h["host"] for h in plan["homes"]}):
                if only_host in (None, hh):
                    rw_unit = PL.unit_name(plan, "reference-worker")
                    rw_status = p["state"] + "/reference_worker.status.json"
                    wait_gate(
                        ctx,
                        hh,
                        "reference worker (native_cpu)",
                        f"{_unit_active(plan, rw_unit)}\n"
                        '"$PY" -c '
                        + shlex.quote(
                            f"import json; d = json.loads(open({rw_status!r}).read()); "
                            "assert d.get('backend') == 'native_cpu', d; "
                            "print('backend=native_cpu kinds=' + json.dumps(d.get('kinds', {})))"
                        ),
                        timeout_s=180 * timeout_scale,
                    )
    elif phase == "owners":
        if only_host is None:      # (an assigner counts the maps it published since ITS start: asked only at the fleet's start)
            vals = plan["validators"]
            dl = time.monotonic() + 240
            while True:
                got = [v["id"] for v in vals if rsh(ctx, v["host"], f"grep -q '\"maps_published\": *[1-9]' {shlex.quote(p['state'])}/owner_assigner_{v['id']}.status.json", check=False)[0] == 0]
                if got:
                    say(f"READY owner map published by {got}")
                    break
                if time.monotonic() > dl:
                    raise Gate("owner map: no assigner published it within 240 s")
                time.sleep(3)
        n = int(plan["owner_slots"])
        cnt = ("c=0; for f in \"$STATE\"/owner_host/work/slot_*.log; do grep -q '] READY relay=' \"$f\" 2>/dev/null && c=$((c+1)); done; echo SLOTS $c")
        if only_host is None and plan["owners"]:
            dl = time.monotonic() + 420
            while True:
                per = {o["host"]: int((re.search(r"SLOTS (\d+)", rsh(ctx, o["host"], cnt, check=False)[1]) or [0, 0])[1]) for o in plan["owners"]}
                if sum(per.values()) >= n:
                    say(f"READY owner slots registered at a relay: {sum(per.values())} (needed {n}) by host {json.dumps(per, sort_keys=True)}")
                    break
                if time.monotonic() > dl:
                    raise Gate(f"owner slots: {per} of {n} registered at a relay within 420 s")
                time.sleep(4)
        elif only_host is not None and any(o["host"] == only_host for o in plan["owners"]):
            unit = PL.unit_name(plan, f"owner-host:{next(o['index'] for o in plan['owners'] if o['host'] == only_host)}")
            time.sleep(8)
            if ctl(ctx, only_host, "is-active", unit, check=False)[0] != 0:
                raise Gate(f"owner host unit {unit} on {only_host} is not active: {unit_log(ctx, only_host, unit, 5)[-400:]}")
            say(f"READY owner host process on {only_host} is running (its slots follow the validators' map)")
    else:
        raise SystemExit(f"unknown phase {phase}")


def source_reissues(ctx: Ctx) -> int:
    """The ceremony's OTHER ten-minute document: the root-signed list of bootstrap relays (run/bootstrap-source.cbor,
    signed by `finalize` with the peer records' lifetime). A relay's sidecar is not started with an expired one;
    under the sealed relay tier policy it waits for copies that a quorum of the SEALED validators signed afresh
    (mesh/discovery/source_reissue.py; one hour each). Nothing but the root key can extend the document itself,
    and the root key is used once. So: every validator signs its copy on its own host with its own key
    (`launch_common.py source-reissue --once`), and the signed copies, which are public, are placed where each
    relay reads them. A relay checks every copy against the sealed validator keys and the root's original.
    Returns how many validators signed."""
    plan = ctx.plan
    got: dict[str, str] = {}
    for v in plan["validators"]:
        if v.get("rotated_in"):
            continue        # a re-issue is checked against the SEALED set
        vid = v["id"]
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", vid):
            continue
        vdir = shlex.quote(f"{plan['paths']['keys']}/validator/{vid}")
        user = next((u.get("user") or "" for u in units_of(plan, v["host"]) if u["instance"] == f"admission-signer:{vid}"), "")
        rc, out = rsh(ctx, v["host"], f"""
O="$STATE/source_reissue"; mkdir -p "$O"
"$PY" -u "$REL/ops/launch/fine3/launch_common.py" source-reissue --validator-id {vid} --validator-dir {vdir} --run-dir "$WORK/run" --root-pub "$PIN" --out-dir "$O" --once > "$O/{vid}.out" 2>&1 || {{ tail -2 "$O/{vid}.out"; exit 1; }}
echo "B64 $(base64 -w0 "$O/{vid}.cbor")"
""", check=False, user=user)
        m = re.search(r"^B64 ([A-Za-z0-9+/=]+)$", out, re.M)
        if rc == 0 and m:
            got[vid] = m.group(1)
        else:
            say(f"SOURCE_REISSUE_NOT_SIGNED {v['host']} validator {vid}: {out.strip()[-200:]}")
    relay_hosts = sorted({r["host"] for r in plan["relays"]})
    if got:
        blob = 'D="$WORK/run/bootstrap-source-reissue"; mkdir -p "$D"\n' + "".join(
            f'echo {b} | base64 -d > "$D/.{vid}.part" && chmod 644 "$D/.{vid}.part" && mv -f "$D/.{vid}.part" "$D/{vid}.cbor"\n' for vid, b in sorted(got.items()))
        if ctx.real():
            blob += f'chown -R {plan["service_user"]} "$D"\n'
        for h in relay_hosts:
            rsh(ctx, h, blob, root=True)
    say(f"SOURCE_REISSUES signed_by={len(got)} of {len(plan['validators'])} validators (a relay needs {plan['validator_quorum']} sealed ones) "
        f"placed_on={relay_hosts if got else []} valid_for_s=3600")
    return len(got)


def cmd_source_reissue(a) -> int:
    ctx = Ctx(a)
    return 0 if source_reissues(ctx) >= int(ctx.plan["validator_quorum"] or 1) else 2


def relay_records(ctx: Ctx, *, only_host: str | None = None) -> None:
    """Every relay host issues its relay's own peer record (its own node key, on its own host) BEFORE the first
    relay is started: the genesis is installed only when every relay whose first record has expired vouches again.
    The unit does the same before each start; this makes all of them present for the first one."""
    plan = ctx.plan
    for r in plan["relays"]:
        if only_host not in (None, r["host"]):
            continue
        if r.get("runtime"):
            continue        # a relay key admitted during the run: no record of the ceremony (role_exec relay-record says the same)
        unit = PL.unit_name(plan, f"relay:{r['index']}")
        if ctl(ctx, r["host"], "is-active", unit, check=False)[0] == 0:
            continue
        user = next((u.get("user") or "" for u in units_of(plan, r["host"]) if u["unit"] == unit), "")
        rc, out = rsh(ctx, r["host"], f"\"$PY\" -u -m ops.launch.fine3.fleet.relay_record --work-dir \"$WORK\" --relay-index {r['index']}",
                      check=False, user=user)
        line = next((ln for ln in out.splitlines() if ln.startswith("RELAY_RECORD_")), out.strip()[-300:])
        say(f"{r['host']} relay {r['index']}: {line}")
        if rc != 0:
            raise Gate(f"{r['host']}: relay {r['index']} has no live peer record of its own: {line}")


def ensure_term_floors(ctx: Ctx, *, only_host: str | None = None) -> None:
    """Write each validator's term-floor record (term 0 at genesis) on its own host when absent (never overwrites)."""
    plan = ctx.plan
    if not plan.get("signed_terms"):
        return
    for v in plan["validators"]:
        if only_host not in (None, v["host"]):
            continue
        vid = v["id"]
        vdir = f"$KEYS/validator/{vid}"
        user = next((u.get("user") or "" for u in units_of(plan, v["host"]) if u["instance"] == f"term-signer:{vid}"), "")
        rsh(ctx, v["host"], f"""
if [ ! -f "{vdir}/term_signer/terms.json" ]; then
  "$PY" -u "$REL/ops/launch/fine3/launch_common.py" term-floor --work-dir "$WORK" --root-pub "$PIN" \
    --validator-id {shlex.quote(vid)} --validator-dir "{vdir}" --term 0
fi""", timeout=120, user=user)
        say(f"TERM_FLOOR_OK {v['host']} validator={vid}")


def register_standby_store(ctx: Ctx) -> None:
    """Register the non-voting standby store member with the voter quorum (idempotent: already registered is ok)."""
    plan = ctx.plan
    st = plan.get("standby_store")
    if not st:
        return
    eps = ",".join(plan["sealed"]["etcd_endpoints"])
    ca = _ca(plan)
    if plan.get("store_role_auth"):
        # MemberAddAsLearner requires etcd root role under RBAC; run on the ceremony host with store-admin cert.
        run_host = plan["ceremony"]
        cc_crt = plan["paths"]["work"] + "/pki/control_client/store-admin.crt"
        cc_key = plan["paths"]["work"] + "/pki/control_client/store-admin.key"
    else:
        run_host = st["host"]
        cc_crt = plan["paths"]["work"] + "/pki/control_client/control-client.crt"
        cc_key = plan["paths"]["work"] + "/pki/control_client/control-client.key"
    rsh(ctx, run_host, f"""
export MESH_ETCD_TLS_CA={shlex.quote(ca)} MESH_ETCD_TLS_CERT={shlex.quote(cc_crt)} MESH_ETCD_TLS_KEY={shlex.quote(cc_key)}
"$PY" -u "$REL/ops/launch/fine3/store_replica.py" add --endpoints {shlex.quote(eps)} --peer-url {shlex.quote(st["peer_url"])}
""", timeout=120)
    say(f"STANDBY_REGISTERED host={st['host']} peer_url={st['peer_url']}")


def start_phase(ctx: Ctx, phase: str, *, only_host: str | None = None, skip_kinds: tuple = ()) -> None:
    plan = ctx.plan
    if phase == "relays" and "relay" not in skip_kinds:
        source_reissues(ctx)
        relay_records(ctx, only_host=only_host)
    if phase == "validators" and "term-signer" not in skip_kinds:
        ensure_term_floors(ctx, only_host=only_host)
    # In store phase, start voters first, ensure quorum, then register & start standby store member
    if phase == "store" and plan.get("standby_store") and "store-standby" not in skip_kinds:
        for h in plan["hosts"]:
            if only_host not in (None, h):
                continue
            for u in units_of(plan, h, phase):
                if u["kind"] == "store-standby" or u["kind"] in skip_kinds:
                    continue
                if ctl(ctx, h, "is-active", u["unit"], check=False)[0] != 0:
                    ctl(ctx, h, "start", u["unit"])
                    say(f"STARTED {h} {u['unit']}")
        if only_host is None:
            gate_store(ctx)
            register_standby_store(ctx)
        st = plan["standby_store"]
        if only_host in (None, st["host"]):
            u_name = PL.unit_name(plan, "store-standby:0")
            if ctl(ctx, st["host"], "is-active", u_name, check=False)[0] != 0:
                ctl(ctx, st["host"], "start", u_name)
                say(f"STARTED {st['host']} {u_name}")
        return
    if phase == "owners" and only_host is None and len(plan.get("owners") or []) > 1 and "owner-host" not in skip_kinds:
        # Start every owner-host first and wait for all planned owner hosts to register their liveness leases
        # before starting owner-assigners, so initial slot placement stripes evenly across all hosts (not just the
        # host nearest the control store).
        for h in plan["hosts"]:
            for u in units_of(plan, h, phase):
                if u["kind"] != "owner-host" or u["kind"] in skip_kinds:
                    continue
                if ctl(ctx, h, "is-active", u["unit"], check=False)[0] == 0:
                    say(f"RUNNING {h} {u['unit']}")
                else:
                    ctl(ctx, h, "start", u["unit"])
                    say(f"STARTED {h} {u['unit']}")
        need_hosts = len(plan["owners"])
        eps = ",".join(plan["sealed"]["etcd_endpoints"])
        ca = _ca(plan)
        cc_crt = plan["paths"]["work"] + "/pki/control_client/control-client.crt"
        cc_key = plan["paths"]["work"] + "/pki/control_client/control-client.key"
        owner_reg_probe = _env_py(
            {"NEED": str(need_hosts), "EPS": eps, "CA": ca, "CERT": cc_crt, "KEY": cc_key},
            "import os, sys; from pathlib import Path; "
            "from mesh.control import schema as S; from mesh.control.client import EtcdControlStore; "
            "from mesh.runtime import expert_owner_hosts as OH; from mesh.runtime.backbone import tls as B; "
            "from mesh.wire import envelope; "
            "ro = S.RUN_OBJECTS.decode(envelope.open_envelope((Path(os.environ['WORK']) / 'run/run-object.cbor').read_bytes())['body']); "
            "ctx = B.make_etcd_ssl_context(ca_path=os.environ['CA'], cert_path=os.environ['CERT'], key_path=os.environ['KEY']); "
            "st = EtcdControlStore(os.environ['EPS'].split(','), timeout=5.0, ssl_context=ctx); "
            "n = len(OH.live_hosts(st, ro['run_id'])); need = int(os.environ['NEED']); "
            "print(f'live owner hosts={n} needed={need}'); sys.exit(0 if n >= need else 1)",
        )
        wait_gate(ctx, plan["ceremony"], f"all {need_hosts} owner hosts registered", owner_reg_probe, timeout_s=90.0)
        for h in plan["hosts"]:
            for u in units_of(plan, h, phase):
                if u["kind"] == "owner-host" or u["kind"] in skip_kinds:
                    continue
                if ctl(ctx, h, "is-active", u["unit"], check=False)[0] == 0:
                    say(f"RUNNING {h} {u['unit']}")
                else:
                    ctl(ctx, h, "start", u["unit"])
                    say(f"STARTED {h} {u['unit']}")
        return
    for h in plan["hosts"]:
        if only_host not in (None, h):
            continue
        for u in units_of(plan, h, phase):
            if u["kind"] in skip_kinds:
                say(f"NOT_STARTED {h} {u['unit']} (not restored)")
                continue
            rc, out = ctl(ctx, h, "is-active", u["unit"], check=False)
            if rc == 0:
                say(f"RUNNING {h} {u['unit']}")
                continue
            ctl(ctx, h, "start", u["unit"])
            say(f"STARTED {h} {u['unit']}")


# ------------------------------------------------------------------------------------------- genesis, pin
def pin(ctx: Ctx, digest: str, hosts: list[str] | None = None) -> None:
    plan = ctx.plan
    digest = digest.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise SystemExit("--trust-root-sha256: 64 hex characters, as printed by YOUR ceremony (TRUST_ROOT_SHA256=...)")
    _, out = rsh(ctx, plan["ceremony"], "base64 -w0 \"$WORK/trust/root.pub\"; echo")
    pub = base64.b64decode(out.strip().splitlines()[-1])
    if hashlib.sha256(pub).hexdigest() != digest:
        raise Gate(f"REFUSED_ROOT_PIN_MISMATCH: the root public key on the ceremony host has sha256 {hashlib.sha256(pub).hexdigest()}, "
                   f"the operator's ceremony said {digest}")
    b64 = base64.b64encode(pub).decode()
    pd, rp = shlex.quote(plan["paths"]["pin_dir"]), shlex.quote(plan["paths"]["root_pin"])
    for h in hosts or list(plan["hosts"]):
        _, out = rsh(ctx, h, f"""
mkdir -p {pd}
if [ -f {rp} ]; then
  [ "$(sha256sum {rp} | cut -d' ' -f1)" = {digest} ] || {{ echo REFUSED_ROOT_PIN_MISMATCH existing pin differs; exit 1; }}
else
  echo {b64} | base64 -d > {rp}.part; chmod 444 {rp}.part; mv -f {rp}.part {rp}
fi
[ "$(sha256sum {rp} | cut -d' ' -f1)" = {digest} ] && echo PIN_OK""", root=True, pre=False)
        say(f"PINNED {h} root_pub_sha256={digest[:16]} verified_on_host={'PIN_OK' in out}")


def cmd_pin(a) -> int:
    pin(Ctx(a), a.trust_root_sha256, [a.host] if a.host else None)
    return 0


def cmd_genesis(a) -> int:
    ctx = Ctx(a)
    plan = ctx.plan
    cer = plan["ceremony"]
    cd = plan["paths"]["etc"] + "/ceremony"
    prod = bool(plan["production"])
    if prod and a.execute:
        raise SystemExit("REFUSED: --execute on a production run. The sheets make and use the root key: the operator "
                         "runs them himself on the ceremony host.")
    # (a) the sheets and their inputs to the ceremony host
    local = ctx.plan_dir / "ceremony"
    files = {f"{cd}/{n}": (local / n).read_bytes() for n in ("genesis_1_prepare.sh", "genesis_2_finalize.sh", "ceremony.env")}
    files[f"{cd}/relay_specs.json"] = (ctx.plan_dir / "relay_specs.json").read_bytes()
    files[f"{cd}/trunk_home_specs.json"] = (ctx.plan_dir / "trunk_home_specs.json").read_bytes()
    files[f"{cd}/per_host_certs.json"] = (ctx.plan_dir / "per_host_certs.json").read_bytes()
    for f in sorted((ctx.plan_dir / "pubkeys").glob("*")):
        files[f"{cd}/pubkeys/{f.name}"] = f.read_bytes()
    blob = "".join(f"mkdir -p {shlex.quote(str(Path(k).parent))}; echo {base64.b64encode(v).decode()} | base64 -d > {shlex.quote(k)}\n" for k, v in files.items())
    rsh(ctx, cer, blob + f"chmod 755 {shlex.quote(cd)}/*.sh\n" + ("" if not ctx.real() else f"chown -R {plan['service_user']} {shlex.quote(cd)}\n"), root=True, pre=False)
    say(f"CEREMONY_INPUTS_PLACED host={cer} dir={cd} files={len(files)}")
    one, two = f"bash {cd}/genesis_1_prepare.sh", f"bash {cd}/genesis_2_finalize.sh"
    have_prep = rsh(ctx, cer, "test -f \"$WORK/prep_info.json\"", check=False)[0] == 0
    if not have_prep:
        if not a.execute:
            say(f"RUN_ON_THE_CEREMONY_HOST ({cer}, as user {plan['service_user']}): {one}")
            say("then run `fleetctl genesis` again (it continues with the control store)")
            return 0 if a.after_prepare is False else 1
        _, out = rsh(ctx, cer, one, timeout=float(a.ceremony_timeout_s))
        say("SHEET_1 " + " | ".join(out.strip().splitlines()[-3:])[:600])
        if "PREPARE_DONE" not in out:
            raise Gate(f"prepare did not finish: {out[-1500:]}")
    # (c) the control store: its material, the voters, the quorum, etcd_info.json on the ceremony host
    if rsh(ctx, cer, "test -f \"$WORK/etcd_info.json\"", check=False)[0] != 0:
        distribute(ctx, sorted({v["host"] for v in plan["voters"]}), only_store=True)
        start_phase(ctx, "store", skip_kinds=("store-standby",))
        gate_store(ctx)
        gate_store(ctx, write_info=True)
        say(f"CONTROL_STORE_INFO_WRITTEN host={cer} file={plan['paths']['work']}/etcd_info.json")
    # (d) finalize, then the pin
    digest = (a.trust_root_sha256 or "").strip()
    if rsh(ctx, cer, "test -f \"$WORK/run/run-object.cbor\" -a -f \"$PIN\"", check=False)[0] != 0:
        if not a.execute:
            say(f"RUN_ON_THE_CEREMONY_HOST ({cer}, as user {plan['service_user']}): {two}")
            say("then: fleetctl genesis --trust-root-sha256 <the TRUST_ROOT_SHA256 YOUR run of the sheet printed>")
            return 0
        _, out = rsh(ctx, cer, two, timeout=float(a.ceremony_timeout_s))
        say("SHEET_2 " + " | ".join(ln for ln in out.strip().splitlines() if re.match(r"(POLICY_|  REFUSAL|TRUST_ROOT|TLS_CA|PINS_READY|FINALIZE_DONE|\[finalize\] RUN_DIR)", ln))[:1500])
        if "FINALIZE_DONE" not in out:
            raise Gate(f"finalize did not finish: {out[-2000:]}")
        m = re.search(r"TRUST_ROOT_SHA256=([0-9a-f]{64})", out)
        digest = digest or (m.group(1) if m else "")
    if not digest:
        if prod:
            say("GENESIS_WAITS: give --trust-root-sha256 <hex> as YOUR run of sheet 2 printed it; the kit does not read it for you")
            return 1
        _, out = rsh(ctx, cer, f"grep -o \"TRUST_ROOT_SHA256='[0-9a-f]*'\" {cd}/run_public.env")
        digest = re.search(r"([0-9a-f]{64})", out).group(1)
    pin(ctx, digest)
    if plan.get("store_role_auth"):
        etcdctl = str(Path(plan["paths"]["etcd"]).with_name("etcdctl"))
        owners_list = sorted({o["host"] for o in plan.get("owners") or ()})
        homes_list = sorted({hm["host"] for hm in plan.get("homes") or ()})
        py_certs = (
            "import json, os; from pathlib import Path; from ops.launch.fine3.fleet import hostcerts as HC; "
            "w = Path(os.environ['WORK']); pki = json.loads((w / 'prep_info.json').read_text())['pki']; "
            "HC.issue_store_admin(w, pki); "
            f"[HC.issue_role_client(w, pki, host=h, role='owner', is_self=(h == {cer!r})) for h in {owners_list!r}]; "
            f"[HC.issue_role_client(w, pki, host=h, role='home', is_self=(h == {cer!r})) for h in {homes_list!r}]; "
            "print('STORE_ROLE_CERTS_ISSUED')"
        )
        rsh(ctx, cer, _env_py({}, py_certs), timeout=180)
        _, out_rbac = rsh(
            ctx, cer,
            f"\"$PY\" -m mesh.control.store_role_auth enable --plan {shlex.quote(plan['paths']['plan'])} "
            f"--work \"$WORK\" --etcdctl {shlex.quote(etcdctl)}",
            timeout=180,
        )
        for ln in out_rbac.splitlines():
            if "STORE_ROLE_AUTH_" in ln:
                say(ln)
    # The relays' first peer records are made by `finalize` and live ten minutes (launch_common.py finalize:
    # peer_expiry_unix_ms = now + 595000; a peer record cannot live longer, mesh/discovery/records.py). The ceremony
    # has no clock for that any more: before a relay is started its host issues the relay's own record with the
    # relay's own key (relay_records; mesh/control/relay_first_record.py), however long ago finalize was.
    _, age = rsh(ctx, cer, "echo AGE $(( $(date +%s) - $(stat -c %Y \"$WORK/run/run-object.cbor\") ))")
    age_s = int(re.search(r"AGE (\d+)", age).group(1))
    say(f"CEREMONY_AGE finalize_ended_s_ago={age_s}")
    if a.no_relay_start:
        say("RELAYS_NOT_STARTED (--no-relay-start): `fleetctl up` starts them, each with a record its own host issues")
    else:
        relay_hosts = sorted({r["host"] for r in plan["relays"]})
        distribute(ctx, relay_hosts, no_bulk=True)
        apply_ceremony_owners(ctx)
        start_phase(ctx, "relays")
        gate_phase(ctx, "relays")
        say(f"RELAYS_STARTED finalize_to_relay_start_s<={age_s + 60}")
    say(f"GENESIS_DONE trust_root_sha256={digest}")
    return 0


# ------------------------------------------------------------------------------------------- up, status, stop
def cmd_up(a) -> int:
    ctx = Ctx(a)
    if not a.no_distribute:
        distribute(ctx)
        apply_ceremony_owners(ctx)
    if not a.no_audit and KA.audit(sys.modules[__name__], ctx):
        raise Gate("a host holds a private file that is not its own (the lines above); nothing was started. "
                   "`fleetctl audit-keys --verbose` lists every private file; --no-audit starts the roles all the same")
    for phase in UP_PHASES:
        say(f"PHASE {phase}")
        start_phase(ctx, phase)
        gate_phase(ctx, phase)
    say("UP_DONE every phase passed its gate")
    rc = status(ctx)
    if a.no_gate:
        return rc
    # the launch checklist of the operations lane, for the internal stage, run on the ceremony host
    if OG.gate(sys.modules[__name__], ctx, "internal")[0] == 1:
        say("UP_NO_GO every role is up and the launch checklist says NO-GO for the internal stage (the NO-GO lines above): "
            "this fleet is not to be opened to learners. `fleetctl gate --stage internal` runs the checklist again; "
            "`fleetctl up --no-gate` leaves it out")
        return 6
    return rc


def host_status(ctx: Ctx, host: str) -> list[dict]:
    from ops.launch.fine3.fleet.meshd import ctl_command, log_command

    plan = ctx.plan
    rows = []
    body = []
    for u in units_of(plan, host):
        show = ctl_command(plan, "show", u["unit"]) + (" -p ActiveState -p NRestarts -p ExecMainStatus" if ctx.real() else "")
        body.append(f"echo '@@UNIT {u['unit']}'; {show} 2>&1 | tr '\\n' ' '; echo; echo '@@LOG'; {log_command(plan, u['unit'], 300)} 2>&1 | grep -E -- {shlex.quote('|'.join(ALARMS))} | tail -3; echo '@@LAST'; {log_command(plan, u['unit'], 1)} 2>&1 | cut -c1-160")
    body.append(f"echo '@@DISK'; df -BG --output=avail {shlex.quote(plan['paths']['var'])} | tail -1")
    try:
        rc, out = ctx.T(host).run(wrap(plan, "\n".join(body)), timeout=50)
    except Exception as exc:  # noqa: BLE001
        rc, out = 255, f"{type(exc).__name__}: {exc}"
    if rc != 0 and "@@UNIT" not in out:
        return [{"host": host, "unit": "*", "state": "HOST_UNREACHABLE", "restarts": None, "alarms": [out.strip()[-160:]], "last": ""}]
    for chunk in out.split("@@UNIT ")[1:]:
        head, _, rest = chunk.partition("@@LOG")
        alarms, _, last = rest.partition("@@LAST")
        last, _, disk = last.partition("@@DISK")
        name, _, show = head.strip().partition("\n")
        state, restarts = "?", None
        try:
            d = json.loads(show)
            state, restarts = d.get("state"), d.get("restarts")
        except ValueError:
            m = re.search(r"ActiveState=(\S+)", show)
            n = re.search(r"NRestarts=(\d+)", show)
            state, restarts = (m.group(1) if m else show.strip()[:40]), (int(n.group(1)) if n else None)
        rows.append({"host": host, "unit": name.strip(), "state": state, "restarts": restarts,
                     "alarms": sorted({t for t in ALARMS for ln in alarms.splitlines() if t in ln}),
                     "last": last.strip()[:120], "disk_avail": disk.strip()})
    return rows


RESTART_LOOP_STEP = 3


def restart_loops(memo: Path, rows: list[dict], now: float | None = None) -> None:
    """A unit that ends and is started again every few seconds reads "active" whenever it is looked at (rehearsal
    r5: an owner map assigner, 338 starts). The restart counts of the previous `status` are kept beside the plan:
    a unit whose count grew by RESTART_LOOP_STEP or more since then (within the last hour) gets the alarm
    RESTART_LOOP and is not ok."""
    now = time.time() if now is None else now
    try:
        prev = json.loads(memo.read_text())
    except (OSError, ValueError):
        prev = {}
    cur = {}
    for r in rows:
        if not isinstance(r.get("restarts"), int):
            continue
        key = f"{r['host']}/{r['unit']}"
        cur[key] = {"restarts": r["restarts"], "t": now}
        was = prev.get(key)
        if was and now - float(was["t"]) <= 3600 and r["restarts"] - int(was["restarts"]) >= RESTART_LOOP_STEP:
            r["alarms"] = sorted(set(r["alarms"]) | {f"RESTART_LOOP(+{r['restarts'] - int(was['restarts'])})"})
    try:
        memo.write_text(json.dumps(cur, sort_keys=True))
    except OSError:
        pass


def status(ctx: Ctx) -> int:
    plan = ctx.plan
    with ThreadPoolExecutor(max_workers=6) as ex:
        allrows = list(ex.map(lambda h: host_status(ctx, h), [h for h in plan["hosts"] if plan["hosts"][h]["units"]]))
    bad = 0
    restart_loops(ctx.plan_dir / "status_restarts.json", [r for rows in allrows for r in rows])
    say(f"{'host':<10} {'unit':<52} {'state':<16} restarts alarms")
    for rows in allrows:
        for r in rows:
            ok = r["state"] == "active" and not r["alarms"]
            bad += 0 if ok else 1
            say(f"{r['host']:<10} {r['unit']:<52} {str(r['state']):<16} {str(r['restarts']):<8} {','.join(r['alarms']) or '-'}")
    for w in PL.plan_warnings(plan):
        say(f"WARNING {w}")
    say(f"STATUS units={sum(len(r) for r in allrows)} not_ok={bad} supervisor={'systemd' if ctx.real() else 'the kit shim (no systemd on these hosts)'}")
    return 0 if bad == 0 else 2


def cmd_status(a) -> int:
    return status(Ctx(a))


def stop_order(plan: dict, *, host: str | None = None, role: str | None = None) -> list[tuple[str, str]]:
    """(host, unit) in stop order: what depends on others first, the control store last."""
    out = []
    for phase in STOP_PHASES:
        for h in plan["hosts"]:
            if host not in (None, h):
                continue
            for u in reversed(units_of(plan, h, phase)):
                if role in (None, u["kind"]):
                    out.append((h, u["unit"]))
    return out


def cmd_stop(a) -> int:
    ctx = Ctx(a)
    if not (a.all or a.host or a.role):
        raise SystemExit("stop: --all, --host H or --role KIND")
    for h, unit in stop_order(ctx.plan, host=a.host, role=a.role):
        rc, out = ctl(ctx, h, "stop", unit, check=False)
        say(f"STOPPED {h} {unit} rc={rc}")
    return 0


def _find_unit(plan: dict, host: str, instance: str) -> dict:
    for u in units_of(plan, host):
        if u["instance"] == instance:
            return u
    raise SystemExit(f"{instance!r} is not planned on {host}; planned: {[u['instance'] for u in units_of(plan, host)]}")


def cmd_restart_role(a) -> int:
    ctx = Ctx(a)
    if a.instance == "voter":
        # Restart every voter unit on a.host together before waiting for quorum (all 3 voters share one host)
        v_units = [u for u in units_of(ctx.plan, a.host) if u["kind"] == "voter"]
        if not v_units:
            raise SystemExit(f"'voter' is not planned on {a.host}")
        for u in v_units:
            ctl(ctx, a.host, "restart", u["unit"])
            say(f"RESTARTED {a.host} {u['unit']}")
        gate_phase(ctx, "store", only_host=a.host, only_kinds=("voter",))
        return 0
    u = _find_unit(ctx.plan, a.host, a.instance)
    ctl(ctx, a.host, "restart", u["unit"])
    say(f"RESTARTED {a.host} {u['unit']}")
    gate_phase(ctx, u["phase"], only_host=a.host, only_kinds=(u["kind"],))
    return 0


# ------------------------------------------------------------------------------------------- replace, rotate, resume
SEALED_KEYS = r'''
import json, os
from pathlib import Path
from ops.launch.fine3.prodshape_ctl import _sealed_run_object
ro = _sealed_run_object(Path(os.environ["WORK"]))
rtp = ro.get("relay_tier_policy") or {}; lth = ro.get("legacy_trunk_home") or {}
print("SEALED " + json.dumps({"voter_url_records": bool(rtp.get("voter_url_records")), "follow_store_members": bool(rtp.get("follow_store_members")),
    "genesis_relays_ordinary": bool(rtp.get("genesis_relays_ordinary")), "relay_cert_renewal": bool(rtp.get("relay_cert_renewal")),
    "control_member_cert_renewal": bool(rtp.get("control_member_cert_renewal")),
    "head_signer_replacement": bool(rtp.get("head_signer_replacement")),
    "store_role_auth": bool(rtp.get("store_role_auth")),
    "relay_ids": bool(lth.get("relay_ids")),
    "validator_rotation": bool((ro.get("validator_quorum") or {}).get("rotation")), "halt_resume_pubkey": bool(lth.get("halt_resume_pubkey"))}))
'''


def sealed_keys(ctx: Ctx) -> dict:
    _, out = rsh(ctx, ctx.plan["ceremony"], _env_py({}, SEALED_KEYS), timeout=120)
    return json.loads(out[out.index("SEALED ") + 7:].splitlines()[0])


def replace_refusals(plan: dict, host: str, *, new_addresses: bool, sealed: dict) -> list[str]:
    """Why this host cannot be replaced at NEW addresses (empty: no address changes, or it can)."""
    roles = plan["hosts"][host]["roles"]
    bad = []
    if not new_addresses:
        return bad
    if "relay" in roles:
        missing = [k for k in ("relay_ids", "genesis_relays_ordinary") if not sealed.get(k)]
        bad.append("REFUSED_NEW_ADDRESS_RELAY: a relay at a NEW address is a new relay key admitted by the validators "
                   "(RUNBOOK_UNDER_ATTACK.md section 1: fleet_ops.py relay init, certify, record, admit, seat). This plan "
                   "starts no relay membership validators"
                   + (f", and the run does not seal {missing} (without relay_ids a trunk seat cannot move)" if missing else "")
                   + ". Re-attach the old addresses to the new machine and replace at the same addresses.")
    for r, why in (("voter", "its peer address is in the store's member list and in every client's endpoint list"),
                   ("dist", "the corpus URLs are sealed in the run object"),
                   ("corpus-origin", "every replica was started with this origin address"),
                   ("gateway", "learners were given this admission address; the public parameters use this host's relay certificate"),
                   ("validator", "the coordinator dials the signer at the planned address: plan again and restart the coordinator")):
        if r in roles:
            bad.append(f"REFUSED_NEW_ADDRESS_{r.upper().replace('-', '_')}: {why}")
    if not bad:
        bad.append("REFUSED_NEW_ADDRESS: a new address of a client-only host changes the firewall of every host it dials: "
                   "edit the inventory, `fleetctl plan`, `fleetctl bootstrap`, then replace at the planned addresses")
    return bad


STORE_LOST = ("CONTROL_STORE_LOST: the lost host held a majority of the control store's voters (voters_on_one_host: all of them). "
              "The store's data is gone with the machine: admissions, relay membership, leases and every committed head lived "
              "there, and nothing in this tree rebuilds a control store from the other hosts. THE RUN CANNOT CONTINUE: stop "
              "the fleet (`fleetctl stop --all`), keep the homes' and owners' state for a restart from the last checkpoint, "
              "and make a new ceremony. Nothing on this host is replaced")


def store_lost(plan: dict, host: str) -> bool:
    """Did the control store lose its quorum with this host?"""
    here = sum(1 for v in plan["voters"] if v["host"] == host)
    return here > 0 and len(plan["voters"]) - here < len(plan["voters"]) // 2 + 1


def not_restorable(plan: dict, host: str, *, restored_keys: bool, sealed: dict) -> dict[str, str]:
    """unit kind -> why a role of a lost host is NOT brought back by a replacement at the same addresses.
    Everything else on the host is (relays with their keys and an EMPTY store, homes from the relays'
    checkpoints, an owner host with a NEW key, corpus replicas, mirrors)."""
    roles = plan["hosts"][host]["roles"]
    out: dict[str, str] = {}
    if "validator" in roles and not restored_keys:
        why = ("VALIDATOR_KEY_LOST: the validator's key lived only on the lost host and its public half is sealed; restore "
               "the key directory from the operator's backup and run again with --restored-keys, or replace the KEY with "
               "`fleetctl rotate validator`" + ("" if sealed.get("validator_rotation") else
                                                " (NOT possible in this run: it does not seal validator_quorum.rotation)"))
        for k in VALIDATOR_KINDS:
            out[k] = why
    if "gateway" in roles and not restored_keys:
        out["admission-coordinator"] = ("COORDINATOR_KEY_LOST: the admission coordinator's key lived only on the lost host and "
                                        "its public half is sealed; restore it from the operator's backup (--restored-keys)")
    if "voter" in roles and store_lost(plan, host):
        out["voter"] = STORE_LOST
    elif "voter" in roles and not (sealed.get("voter_url_records") and sealed.get("follow_store_members")):
        out["voter"] = ("VOTER_REPLACE_NOT_SEALED: the lost member's data is gone and replacing a control store member needs a "
                        "run that seals relay_tier_policy.voter_url_records and follow_store_members (fleet_ops.py voter "
                        "replace); this run does not: the store stays one voter short")
    elif "voter" in roles:
        out["voter"] = ("VOTER_REPLACE_BY_HAND: run `fleet_ops.py voter replace --phase prepare`, start the unit with "
                        f"{plan['paths']['state']}/voter/JOIN_EXISTING present, then `--phase promote` (RUNBOOK_UNDER_ATTACK.md "
                        "section 2); the kit does not do it")
    return out


def cmd_replace_host(a) -> int:
    ctx = Ctx(a)
    plan = ctx.plan
    host = a.host
    if host not in plan["hosts"]:
        raise SystemExit(f"unknown host {host}")
    if host == plan["ceremony"]:
        say("REFUSED_CEREMONY_HOST_LOST: the ceremony tree (the run's CA key, every role's material) lived on this host; "
            "restore it from the operator's backup first")
        return 1
    if store_lost(plan, host):
        say(f"REFUSED_{STORE_LOST}")
        say(f"REPLACE_REFUSED host={host} refusals=1")
        return 1
    sealed = sealed_keys(ctx)
    if plan.get("mobility"):
        # the whole fleet back: a new relay key admitted by the validators, the home, a rotated validator (replace.py)
        from ops.launch.fine3.fleet.replace import Replacement  # noqa: PLC0415

        return Replacement(sys.modules[__name__], ctx, a, sealed).run()
    bad = replace_refusals(plan, host, new_addresses=bool(a.new_private_addr or a.new_public_addr), sealed=sealed)
    for b in bad:
        say(b)
    if bad:
        say(f"REPLACE_REFUSED host={host} refusals={len(bad)}")
        return 1
    skip = not_restorable(plan, host, restored_keys=bool(a.restored_keys), sealed=sealed)
    for k, why in sorted(skip.items()):
        say(f"NOT_RESTORED {host} {k}: {why}")
    if a.dry_run:
        say(f"REPLACE_DRY_RUN host={host} roles={plan['hosts'][host]['roles']} path=same-addresses new_ssh={a.new_ssh} "
            f"not_restored={sorted(skip)}")
        return 0
    if not a.new_ssh:
        raise SystemExit("--new-ssh: how the new machine is reached")
    # the same role host on a new machine: only the way to reach it changes
    plan["hosts"][host]["ssh"] = a.new_ssh
    (ctx.plan_dir / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    if ctx.inventory and ctx.inventory.is_file():
        inv = json.loads(ctx.inventory.read_text())
        for h in inv["hosts"]:
            if h["name"] == host:
                h["ssh"] = a.new_ssh
        ctx.inventory.write_text(json.dumps(inv, indent=1) + "\n")
    say(f"REPLACE {host}: path=same-addresses (the addresses were attached to a new machine); new ssh {a.new_ssh}")
    from ops.launch.fine3.fleet.bootstrap import bootstrap_host

    rel, rd = _release(ctx, a)
    rep = bootstrap_host(plan, host, rel, rd, ctx.T(host))
    if rep.get("refusals"):
        raise Gate(f"bootstrap of the new machine refused: {rep['refusals']}")
    env = (plan.get("python") or {}).get("host_env") or {}
    if env:
        ctx.T(host).put_bytes("".join(f"{k}={v}\n" for k, v in sorted(env.items())).encode(), plan["paths"]["host_env"])
    ensure_supervisor(ctx, host)
    say(f"REPLACE {host}: bootstrapped changed={len(rep.get('changed') or [])}")
    _, out = rsh(ctx, plan["ceremony"], "sha256sum \"$PIN\" | cut -d' ' -f1")
    pin(ctx, out.strip().splitlines()[-1], [host])
    if any(o["host"] == host for o in plan["owners"]):
        say("REPLACE: the owner host of this machine gets a NEW key; the validators' allowed lists are rewritten and the "
            "assigners restarted")
        _owner_rekey(ctx, host)
    distribute(ctx, [host])
    skip_kinds = tuple(skip)
    failed: dict[str, str] = {}
    for phase in UP_PHASES:
        mine = [u for u in units_of(plan, host, phase) if u["kind"] not in skip_kinds]
        if not mine:
            continue
        start_phase(ctx, phase, only_host=host, skip_kinds=skip_kinds)
        try:
            gate_phase(ctx, phase, only_host=host, skip_kinds=skip_kinds, timeout_scale=0.4)
        except Gate:
            tail = unit_log(ctx, host, mine[0]["unit"], 3).strip().splitlines()
            for u in mine:
                failed[u["kind"]] = (tail[-1][:300] if tail else "its gate did not pass")
            say(f"FAILED_TO_RESTORE {host} phase={phase} units={[u['instance'] for u in mine]}: {failed[mine[0]['kind']]}")
    restored = sorted({u["kind"] for u in units_of(plan, host)} - set(skip) - set(failed))
    say(f"REPLACE_DONE host={host} restored={restored} not_restored={sorted(skip)} failed_to_restore={sorted(failed)}")
    if "relay" in failed:
        say("RELAY_NOT_RESTORED: a relay cannot be started again from the ceremony's copy of its volume once its first peer "
            "record has expired (ten minutes after finalize): its peer record sequence lived only on the lost disk. In this "
            "tree a lost relay is replaced by a NEW relay key admitted by the validators (RUNBOOK_UNDER_ATTACK.md section 1), "
            "which this plan cannot do (no relay membership validators; see REFUSED_NEW_ADDRESS_RELAY).")
    status(ctx)
    return 4 if failed else (3 if skip else 0)


def _owner_rekey(ctx: Ctx, host: str) -> None:
    """A replaced owner host has a new key: make it there, add it to every living validator's allowed list
    (the old key stays listed: its host is gone and cannot use it), restart the assigners so they read the list."""
    plan = ctx.plan
    _, out = rsh(ctx, host, """
mkdir -p "$KEYS/owner_host/key" "$STATE/owner_host/work" "$OWNER_STATE"; chmod 700 "$KEYS/owner_host" "$KEYS/owner_host/key"
"$PY" -u -m mesh.runtime.expert_owner_host keygen --host-key-dir "$KEYS/owner_host/key" | tail -1
""", timeout=120, user="mesh-owner")
    pub = out.strip().splitlines()[-1].strip()
    if not re.fullmatch(r"[0-9a-f]{64}", pub):
        raise Gate(f"owner host keygen on {host}: {out[-300:]}")
    f = ctx.plan_dir / "pubkeys" / "owner_hosts_allowed.txt"
    have = f.read_text().split() if f.is_file() else []
    if pub not in have:
        have.append(pub)
    f.write_text("\n".join(have) + "\n")
    allowed = shlex.quote(plan["paths"]["etc"] + "/owner_hosts_allowed.txt")
    for v in plan["validators"]:
        rc, _ = rsh(ctx, v["host"], f"cat > {allowed} <<'__A__'\n" + "\n".join(have) + "\n__A__\nchmod 644 " + allowed, root=True, pre=False, check=False)
        if rc == 0 and v["host"] != host:
            ctl(ctx, v["host"], "restart", PL.unit_name(plan, f"owner-assigner:{v['id']}"), check=False)
    say(f"KEY owner_host host={host} NEW key pub={pub[:16]} allowed_list_entries={len(have)}")


def _real_line(plan: dict, line: str) -> str:
    """A host script line with the plan's paths written out: what the operator types on the host himself."""
    p = plan["paths"]
    for var, val in (("$REL", p["release"]), ("$PY", p["python"]), ("$WORK", p["work"]), ("$PIN", p["root_pin"])):
        line = line.replace(var, val)
    return line


def rotate_step(plan: dict, remove: str, add_json: str) -> str:
    """The operator's rotation step of this tree for a run with a pinned root key and a TLS control store
    (RUN_PRODUCTION_SHAPE.md section 8.2), run on the ceremony host: one validator out, one in, every signer
    that stays is asked for its signature. Without ``--dry-run`` it needs ``--operator-seed-file``."""
    urls = " ".join(f"--validator-url {v['signer_url']}" for v in plan["validators"] if v["id"] != remove)
    return (f"\"$PY\" -u ops/launch/fine3/launch_common.py validator-rotate --work-dir \"$WORK\" --root-pub \"$PIN\" "
            f"--remove {shlex.quote(remove)} --add-pubkey-json {shlex.quote(add_json)} {urls}")


def cmd_rotate(a) -> int:
    ctx = Ctx(a)
    sealed = sealed_keys(ctx)
    say("ROTATE what this tree offers: a validator KEY (launch_common.py validator-rotate, one key per step, ordered with the "
        "run's operator key and signed by a quorum of the validators that stay); relay keys by admitting a new relay and "
        "retiring the old (fleet_ops.py relay ...; `fleetctl replace-host` does both for a lost host). NOT rotatable in a run: "
        "the root key, the run's CA, home keys (home_pubkeys are sealed), the admission coordinator key, the revocation and "
        "halt operator keys.")
    if a.what != "validator":
        return 0
    if not sealed.get("validator_rotation"):
        say("REFUSED_ROTATION_NOT_SEALED: this run does not seal validator_quorum.rotation; a lost validator key cannot be "
            "replaced in this run (two of three keep admissions going)")
        return 1
    plan = ctx.plan
    cer = plan["ceremony"]
    ids = [v["id"] for v in plan["validators"]]
    if not (a.remove and a.add_id):
        say("REFUSED_ROTATE_ARGUMENTS: --remove and --add-id are both needed (one validator out, one in)")
        return 1
    if a.remove not in ids:
        say(f"REFUSED_UNKNOWN_VALIDATOR: {a.remove} is not a validator of the plan ({', '.join(ids)})")
        return 1
    if not re.fullmatch(r"val-\d\d", a.add_id):
        say(f"REFUSED_VALIDATOR_ID: {a.add_id!r}: the form val-NN is required")
        return 1
    if a.add_id in ids:
        say(f"REFUSED_VALIDATOR_ID_TAKEN: {a.add_id} is a validator of the plan already: a new key gets a new id")
        return 1
    # the step runs on the ceremony host and asks every signer that stays: their firewalls must accept that host
    src = plan["hosts"][cer]["private_addr"] or plan["hosts"][cer]["public_addr"]
    port = plan["ports"]["admission_signer"]
    closed = [v["host"] for v in plan["validators"] if v["id"] != a.remove and v["host"] != cer and not PL.fw_allows(plan, v["host"], src, port)]
    if closed:
        say(f"REFUSED_SIGNERS_NOT_REACHABLE: the ceremony host {cer} ({src}) is not accepted on the admission signer port {port} "
            f"of {', '.join(closed)}: the plan was made without host mobility (inventory `mobility`), which opens it")
        return 1
    pj = a.add_pubkey_json or f"{plan['paths']['etc']}/ceremony/pubkeys/{a.add_id}.pub.json"
    if rsh(ctx, cer, f"test -f {shlex.quote(pj)}", check=False, pre=False)[0] != 0:
        say(f"REFUSED_NO_NEW_VALIDATOR_KEY: {pj} is not on {cer}. Make the key ON the new validator's host (launch_common.py "
            f"init-validator --validator-id {a.add_id} --validator-dir {plan['paths']['keys']}/validator/{a.add_id}) and copy its "
            f"{a.add_id}.pub.json (the PUBLIC half) to that path, or name it with --add-pubkey-json")
        return 1
    base = rotate_step(plan, a.remove, pj)
    rc, out = rsh(ctx, cer, base + " --dry-run", timeout=120, check=False)
    say("ROTATE_DRY_RUN " + out.strip()[-800:])
    if rc != 0 or "VALIDATOR_ROTATED " not in out:
        say(f"REFUSED_ROTATION_DRY_RUN: the dry run of the step ended with exit {rc}: nothing was ordered")
        return 1
    theirs = (f"RUN_WHERE_THE_OPERATOR_KEY_IS ({cer}): cd \"$REL\" && PYTHONPATH=\"$REL\" {base} "
              "--operator-seed-file <the seed of operator_keys.halt_resume_operator_pub>")
    if plan["production"] or not a.execute:
        say(_real_line(plan, theirs))
        if a.execute:
            say("REFUSED_EXECUTE_ON_PRODUCTION: the operator's key stays in the vault: the kit orders no rotation in a "
                "production run; run the line above yourself")
            return 1
        say("ROTATE_NOT_EXECUTED (a dry run; `--execute --operator-seed-file <path on the ceremony host>` runs the step in a proof run)")
        return 0
    if not a.operator_seed_file:
        say("REFUSED_NO_OPERATOR_SEED: --execute needs --operator-seed-file (the path, ON the ceremony host, of the seed of "
            "operator_keys.halt_resume_operator_pub): a rotation is ordered with the operator's key")
        return 1
    rc, out = rsh(ctx, cer, f"{base} --operator-seed-file {shlex.quote(a.operator_seed_file)}", timeout=240, check=False)
    if rc != 0 or "VALIDATOR_ROTATED " not in out:
        say(f"ROTATE_FAILED exit {rc}: {out.strip()[-800:]}")
        return 1
    say("ROTATE_DONE " + out.strip()[-800:])
    say(f"ROTATE_NEXT the plan still names {a.remove}: the new validator's units, the coordinator's signer list and the firewalls "
        "follow the plan (`fleetctl replace-host` does the whole replacement of a lost host, this step included)")
    return 0


def cmd_reenter(a) -> int:
    """(Was `fleetctl resume` until the operations lane's pause and resume took that word.) After an outage of EVERY relay the committed head is stale and no relay can publish the next one: the
    operator issues the root-signed, single-use re-entry record where the root key lives."""
    ctx = Ctx(a)
    plan = ctx.plan
    line = ("cd \"$REL\" && \"$PY\" -m ops.launch.fine3.production_launch authorize-blackout-resume --work-dir \"$WORK\" "
            "--root-seed \"$WORK/keys/root.seed\" --ttl-s 600")
    # The tree's command refuses while a relay is alive, but it looks on ITS machine only (pid files and loopback ports
    # of the one-machine layout): the relays of a fleet are asked for here, each on its own host.
    alive, unknown = [], []
    for r in plan["relays"]:
        unit = PL.unit_name(plan, f"relay:{r['index']}")
        rc, _ = ctl(ctx, r["host"], "is-active", unit, check=False)
        if rc == 0:
            alive.append(f"{r['host']}:{unit}")
        elif rc in (124, 127, 255):
            unknown.append(f"{r['host']}:{unit}")
    then = "then start the relays within 600 s (`fleetctl up --no-distribute`): the record is single-use and expires"
    if alive or unknown:
        say(f"AFTER_EVERY_RELAY_IS_DOWN ({plan['ceremony']}): {_real_line(plan, line)}")
        if alive:
            say(f"REFUSED_RELAYS_ALIVE: {', '.join(alive)} still run: the re-entry record is for a fleet whose EVERY relay is "
                "down. `fleetctl stop --role relay` first")
        else:
            say(f"REFUSED_RELAYS_UNKNOWN: {', '.join(unknown)} could not be asked (the host does not answer): a relay that still "
                "runs there would be overtaken by the record. Reach the host, or make sure it is off, and run again")
        return 1
    if not a.execute or plan["production"]:
        say(f"RUN_WHERE_THE_ROOT_KEY_LIVES ({plan['ceremony']}): {_real_line(plan, line)}")
        say(f"no relay unit of the plan is running; {then}")
        if a.execute:
            say("REFUSED_EXECUTE_ON_PRODUCTION: the kit runs nothing with the root key in a production run; run the line above "
                "yourself where the root seed is (give its path with --root-seed if it is no longer in the work tree)")
            return 1
        return 0
    rc, out = rsh(ctx, plan["ceremony"], line, timeout=120, check=False)
    if rc != 0 or "BLACKOUT_REENTRY_AUTHORIZED" not in out:
        say(f"REENTER_FAILED exit {rc}: {out.strip()[-600:]}")
        return 1
    say("REENTER " + out.strip()[-600:])
    say(then)
    return 0


def _store_restore_mark_script(plan: dict, target_host: str, *, from_snapshot: str, bump_revision: int, etcdctl: str) -> str:
    """Shell script run on ``target_host``: restore 3 voter data dirs from the standby DB (or snapshot) with
    revision bumped + compacted, start the 3 restored voters privately on loopback, run `store_recovery mark`,
    and end the temporary voters by exact recorded pid."""
    p = plan["paths"]
    st = plan.get("standby_store") or {}
    st_name = st.get("name", "standby-0")
    st_dir = f"{p['state']}/standby_store/etcd/{st_name}"
    vdir = f"{p['state']}/voter"
    token = f"mesh-{plan['run_name']}"
    voter_args = " ".join(
        "--voter " + shlex.quote(f"{v['name']}={v['peer_url']}={vdir}/etcd/{v['name']}")
        for v in plan["voters"]
    )
    src_flag = (f"--from-snapshot {shlex.quote(from_snapshot)}"
                if from_snapshot else f"--from {shlex.quote(st_dir)}")
    etcdctl_bin = etcdctl or f"{p['bin']}/etcdctl"
    ca = f"{p['work']}/pki/tls_ca.crt"
    if plan.get("store_role_auth"):
        # Under etcd RBAC, control-client-<host> is read-only; mark writes /<run_id>/services/0/store-restore/pending.
        # Use store-admin on the ceremony host or this target host's own relay cert (ROLE_RELAY has /<run_id>/ RW).
        host_relays = [r for r in plan.get("relays") or () if r.get("host") == target_host]
        if target_host == plan.get("ceremony"):
            cc_crt = f"{p['work']}/pki/control_client/store-admin.crt"
            cc_key = f"{p['work']}/pki/control_client/store-admin.key"
        elif host_relays:
            ridx = int(host_relays[0]["index"])
            cc_crt = f"{p['work']}/pki/relays/relay-{ridx}.crt"
            cc_key = f"{p['work']}/pki/relays/relay-{ridx}.key"
        else:
            cc_crt = f"{p['work']}/pki/control_client/control-client.crt"
            cc_key = f"{p['work']}/pki/control_client/control-client.key"
    else:
        cc_crt = f"{p['work']}/pki/control_client/control-client.crt"
        cc_key = f"{p['work']}/pki/control_client/control-client.key"
    priv_ports = [2579 + 10 * i for i in range(len(plan["voters"]))]
    priv_eps = ",".join(f"https://127.0.0.1:{pt}" for pt in priv_ports)
    target_ip = plan["hosts"][target_host]["private_addr"] or plan["hosts"][target_host]["public_addr"] or "127.0.0.1"
    # Peers bind target_host's private IP (matching repointed voter names) while client endpoints stay strictly on 127.0.0.1
    start_lines = []
    for i, v in enumerate(plan["voters"]):
        vname = v["name"]
        vdata = f"{vdir}/etcd/{vname}"
        vlog = f"{vdir}/mark_{vname}.log"
        start_lines.append(
            f"V{i}_CERT=\"$($PY -c 'import json, os; d=json.load(open(os.environ[\"WORK\"] + \"/prep_info.json\"))[\"pki\"][\"etcd_voters\"][\"{i}\"]; print(d[\"cert_path\"])')\"\n"
            f"V{i}_KEY=\"$($PY -c 'import json, os; d=json.load(open(os.environ[\"WORK\"] + \"/prep_info.json\"))[\"pki\"][\"etcd_voters\"][\"{i}\"]; print(d[\"key_path\"])')\"\n"
            f"\"{p['etcd']}\" --name {shlex.quote(vname)} --data-dir {shlex.quote(vdata)} "
            f"--listen-client-urls https://127.0.0.1:{priv_ports[i]} --advertise-client-urls https://127.0.0.1:{priv_ports[i]} "
            f"--listen-peer-urls https://{target_ip}:{v['peer_port']} --initial-advertise-peer-urls {shlex.quote(v['peer_url'])} "
            f"--initial-cluster {shlex.quote(plan['sealed']['initial_cluster'])} "
            f"--initial-cluster-token {shlex.quote(token)} --initial-cluster-state existing "
            f"--trusted-ca-file {shlex.quote(ca)} --cert-file \"$V{i}_CERT\" --key-file \"$V{i}_KEY\" --client-cert-auth=true "
            f"--peer-trusted-ca-file {shlex.quote(ca)} --peer-cert-file \"$V{i}_CERT\" --peer-key-file \"$V{i}_KEY\" --peer-client-cert-auth=true "
            f"--log-level error > {shlex.quote(vlog)} 2>&1 </dev/null &\n"
            f"PIDS=\"$PIDS $!\""
        )
    return "\n".join([
        "export WORK PIN",
        f"mkdir -p {shlex.quote(vdir + '/etcd')}",
        f"ETCDCTL={shlex.quote(etcdctl_bin)}",
        'if [ ! -x "$ETCDCTL" ]; then ETCDCTL="$(command -v etcdctl || true)"; fi',
        '[ -n "$ETCDCTL" ] && [ -x "$ETCDCTL" ] || { echo "REFUSED_NO_ETCDCTL: install etcdctl or pass --etcdctl"; exit 1; }',
        f"export MESH_ETCD_TLS_CA={shlex.quote(ca)} MESH_ETCD_TLS_CERT={shlex.quote(cc_crt)} MESH_ETCD_TLS_KEY={shlex.quote(cc_key)} MESH_ROOT_PUBKEY_PATH={shlex.quote(p['root_pin'])}",
        f"\"$PY\" -u \"$REL/ops/launch/fine3/store_replica.py\" restore --etcdctl \"$ETCDCTL\" {src_flag} "
        f"--token {shlex.quote(token)} --bump-revision {int(bump_revision)} {voter_args}",
        'PIDS=""',
        'cleanup() { for pid in $PIDS; do kill "$pid" 2>/dev/null || true; done; sleep 1; for pid in $PIDS; do kill -9 "$pid" 2>/dev/null || true; done; }',
        'trap cleanup EXIT',
        *start_lines,
        f"""REV="$("$PY" - <<'__REV__'
import os, time
from mesh.control.client import EtcdControlStore
from mesh.runtime.backbone import tls as B
ctx = B.make_etcd_ssl_context(ca_path=os.environ["MESH_ETCD_TLS_CA"], cert_path=os.environ["MESH_ETCD_TLS_CERT"], key_path=os.environ["MESH_ETCD_TLS_KEY"])
eps = {json.dumps(priv_eps.split(","))}
dl = time.monotonic() + 60.0
while True:
    try:
        st = EtcdControlStore(eps, timeout=3.0, ssl_context=ctx)
        print(int(st.revision()))
        break
    except Exception as exc:
        if time.monotonic() > dl:
            raise SystemExit(f"private restored voters did not answer: {{exc}}")
        time.sleep(0.3)
__REV__
)" """,
        f"CONTENT_REV=$(( REV - {int(bump_revision)} ))",
        f"\"$PY\" -u -m mesh.control.store_recovery mark --run-dir \"$WORK/run\" --etcd-endpoints {shlex.quote(priv_eps)} "
        f"--content-revision \"$CONTENT_REV\" --bump-revision {int(bump_revision)}",
        "cleanup",
        'trap - EXIT',
        'echo "STORE_RESTORE_MARKED rev=$REV content_rev=$CONTENT_REV"',
    ])


def cmd_store_restore(a) -> int:
    """Restore the three control-store voters onto the standby host (or --target-host) from the standby's
    database (or --from-snapshot), mark `store-restore/pending` on private loopback endpoints, verify the voter
    names point to the target host, install voter units + TLS pairs, and start the restored voters."""
    ctx = Ctx(a)
    plan = ctx.plan
    st = plan.get("standby_store")
    target = a.target_host or (st["host"] if st else "")
    if not target or target not in plan["hosts"]:
        raise SystemExit("REFUSED_NO_TARGET_HOST: name --target-host or plan a store-standby host")
    cer = plan["ceremony"]
    if target == cer:
        pass
    # 1. Stop standby unit on target host so its boltdb file is quiescent
    if st and st["host"] == target:
        ctl(ctx, target, "stop", PL.unit_name(plan, "store-standby:0"), check=False)
        say(f"STORE_RESTORE stopped standby on {target}")
    # 2. Ensure target host holds the voters' TLS pairs from the ceremony host
    if target != cer:
        m = _work_map(ctx)
        voter_files = [f for f in m["files"] if f == "prep_info.json" or f.startswith("pki/etcd_voters/")]
        if voter_files:
            _pipe_tree(ctx, cer, target, voter_files)
            say(f"STORE_RESTORE copied {len(voter_files)} voter TLS file(s) from {cer} to {target}")
    # 3. Restore + private mark
    script = _store_restore_mark_script(plan, target, from_snapshot=a.from_snapshot, bump_revision=int(a.bump_revision),
                                        etcdctl=a.etcdctl)
    rc, out = rsh(ctx, target, script, timeout=300, root=True)
    say("STORE_RESTORE_STEP " + (out.strip().splitlines()[-1] if out.strip() else ""))
    if "STORE_RESTORE_MARKED" not in out:
        raise Gate(f"store-restore mark did not complete on {target}: {out[-800:]}")
    # 4. Update plan voters to target host and write units there
    old_voter_hosts = {v["host"] for v in plan["voters"]}
    target_ip = plan["hosts"][target]["private_addr"] or plan["hosts"][target]["public_addr"]
    for v in plan["voters"]:
        v["host"] = target
        v["address"] = target_ip
    if "voter" not in plan["hosts"][target]["roles"]:
        plan["hosts"][target]["roles"].append("voter")
    # Ensure voter units exist on target host
    existing_insts = {u["instance"] for u in plan["hosts"][target]["units"]}
    for v in plan["voters"]:
        inst = f"voter:{v['index']}"
        if inst not in existing_insts:
            plan["hosts"][target]["units"].insert(0, {
                "instance": inst, "kind": "voter", "unit": PL.unit_name(plan, inst),
                "restart": "always", "restart_sec": 2, "phase": "store", "user": "mesh-voter",
            })
    (ctx.plan_dir / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    # Write updated plan.json and voter unit files onto target host
    plan_b64 = base64.b64encode((ctx.plan_dir / "plan.json").read_bytes()).decode()
    unit_cmds = [f"echo {plan_b64} | base64 -d > {shlex.quote(plan['paths']['plan'])}"]
    for v in plan["voters"]:
        u = next(x for x in plan["hosts"][target]["units"] if x["instance"] == f"voter:{v['index']}")
        ub64 = base64.b64encode(PL.render_unit(plan, target, u).encode()).decode()
        unit_cmds.append(f"echo {ub64} | base64 -d > {shlex.quote(plan['paths']['units'] + '/' + u['unit'])}")
    if ctx.real():
        unit_cmds.append("systemctl daemon-reload")
    unit_cmds.append(f"touch {shlex.quote(plan['paths']['state'] + '/voter/JOIN_EXISTING')}")
    rsh(ctx, target, "\n".join(unit_cmds) + "\n", root=True, pre=False)
    if a.mark_only:
        say(f"STORE_RESTORE_MARKED_ONLY target={target}: repoint voter names ({[v.get('hostname') for v in plan['voters']]}) "
            f"to {target_ip} on all surviving hosts, then start voter units and run `fleetctl store-authorize`")
        return 0
    # 5. Start the three restored voters on target host and wait for quorum
    for v in plan["voters"]:
        u_name = PL.unit_name(plan, f"voter:{v['index']}")
        ctl(ctx, target, "start", u_name)
        say(f"STARTED {target} {u_name}")
    gate_store(ctx, hosts=[target], timeout_s=120.0)
    say(f"STORE_RESTORE_DONE target={target} replaced_hosts={sorted(old_voter_hosts)} target_ip={target_ip}")
    say("NEXT: run `fleetctl store-authorize --plan-dir " + str(ctx.plan_dir) + "` to sign the operator restore statement")
    return 0


def cmd_store_authorize(a) -> int:
    """Issue (proof run with --execute) or print (production) the operator's signed store-restore statement
    (`python -m mesh.control.store_recovery authorize`), signed with the vault halt-resume operator key."""
    ctx = Ctx(a)
    plan = ctx.plan
    cer = plan["ceremony"]
    eps = ",".join(plan["sealed"]["etcd_endpoints"])
    ca = _ca(plan)
    if plan.get("store_role_auth"):
        cc_crt = plan["paths"]["work"] + "/pki/control_client/store-admin.crt"
        cc_key = plan["paths"]["work"] + "/pki/control_client/store-admin.key"
    else:
        cc_crt = plan["paths"]["work"] + "/pki/control_client/control-client.crt"
        cc_key = plan["paths"]["work"] + "/pki/control_client/control-client.key"
    lost_arg = f" --last-lost-head-seq {int(a.last_lost_head_seq)}" if a.last_lost_head_seq is not None else ""
    pin_path = plan["paths"]["root_pin"]
    env_prefix = (
        f"MESH_ETCD_TLS_CA={shlex.quote(ca)} MESH_ETCD_TLS_CERT={shlex.quote(cc_crt)} "
        f"MESH_ETCD_TLS_KEY={shlex.quote(cc_key)} MESH_ROOT_PUBKEY_PATH={shlex.quote(pin_path)}"
    )
    base = (
        f"{env_prefix} "
        f"\"$PY\" -u -m mesh.control.store_recovery authorize --run-dir \"$WORK/run\" "
        f"--etcd-endpoints {shlex.quote(eps)}{lost_arg}"
    )
    theirs = (f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}): cd \"$REL\" && PYTHONPATH=\"$REL\" {base} "
              "--operator-key <path to vault halt-resume-operator.seed>")
    if plan["production"] or not a.execute:
        say(_real_line(plan, theirs))
        say("REMINDER: re-issue any learner/relay revocation published in the lost window (unpublished engineering notes §0 item 6)")
        if a.execute:
            say("REFUSED_EXECUTE_ON_PRODUCTION: the halt-resume operator key stays in the vault: the kit signs nothing "
                "in a production run; run the line above yourself where the key lives")
            return 1
        say("STORE_AUTHORIZE_NOT_EXECUTED (run the line above where the halt-resume operator key lives, then verify with `mesh.control.store_recovery log`)")
        return 0
    if not a.operator_seed_file:
        say("REFUSED_NO_OPERATOR_SEED: --execute needs --operator-seed-file (the halt-resume operator seed ON the ceremony host)")
        return 1
    cmd = f"{base} --operator-key {shlex.quote(a.operator_seed_file)}"
    rc, out = rsh(ctx, cer, cmd, timeout=120, check=False)
    for ln in out.strip().splitlines()[-20:]:
        say(ln)
    if rc != 0:
        say(f"STORE_AUTHORIZE_FAILED exit={rc}")
        return rc
    log_cmd = (
        f"{env_prefix} "
        f"\"$PY\" -u -m mesh.control.store_recovery log --run-dir \"$WORK/run\" "
        f"--etcd-endpoints {shlex.quote(eps)}"
    )
    rc2, out2 = rsh(ctx, cer, log_cmd, timeout=60, check=False)
    say("STORE_RECOVERY_LOG " + " | ".join(out2.strip().splitlines()[-5:]))
    say(f"STORE_AUTHORIZE_DONE log_exit={rc2}")
    return 0 if rc2 == 0 else rc2


def cmd_join_command(a) -> int:
    ctx = Ctx(a)
    plan = ctx.plan
    cer, cd = plan["ceremony"], plan["paths"]["etc"] + "/ceremony"
    _, out = rsh(ctx, cer, f"cat {cd}/run_public.env", pre=False)
    vals = dict(re.findall(r"export (\w+)='([^']*)'", out))
    params, adm = plan["sealed"]["params_urls"][0], plan["sealed"]["admission_url"]
    # learners are served by the replicas' hosts (release server, blob mirror), never by the corpus origin, which
    # is the first entry of the list and has neither
    served = [d for d in plan["dist"] if d["kind"] == "replica"]
    mirrors = [d["mirror_url"] for d in served if d.get("mirror_url")]
    try:
        from ops.launch.fine3.fleet.volunteer.joincmd import join_command

        if not served:
            raise RuntimeError("the plan has no distribution host")
        rel = served[0]["release_url"]
        _, sums = rsh(ctx, served[0]["host"], f"cat {shlex.quote(plan['paths']['serve'])}/release/*.sha256 2>/dev/null || true", pre=False)
        osn = "macos" if a.os == "mac" else "linux"
        m = re.search(r"([0-9a-f]{64})\s+\S*" + osn, sums)
        if not m:
            raise RuntimeError(f"no learner release for {osn} is on the release server yet (build_learner_release.py)")
        say(join_command(rel, m.group(1), params, vals["TRUST_ROOT_SHA256"], vals["TLS_CA_SHA256"], adm, osn,
                         blob_mirror_urls=mirrors))
    except Exception as exc:  # noqa: BLE001
        say(f"# the packaged installer is not available ({type(exc).__name__}: {exc}); the join client of RUN_PRODUCTION_SHAPE.md section 7:")
        say(f"python -u ops/launch/fine3/learner_join.py --name <name> --work-dir <dir> --relay-url {params} "
            f"--trust-root-sha256 {vals.get('TRUST_ROOT_SHA256')} --tls-ca-sha256 {vals.get('TLS_CA_SHA256')} --admission-url {adm} "
            "--capacity-class <class> --backend <backend> --repo-root <checkout> --python-bin <python> --pxp2p <sidecar> --run-foreground"
            + "".join(f" --blob-mirror-url {u}" for u in mirrors))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    from ops.launch.fine3.fleet import preflight as PF  # noqa: PLC0415 - registers `preflight` (its code is in its own file)

    PF.register(sub)

    def common(name, inv=False):
        p = sub.add_parser(name)
        p.add_argument("--plan-dir", required=True)
        p.add_argument("--inventory", required=inv, default=None)
        return p

    def release_flags(p):
        for arch in ("x86_64", "aarch64"):
            p.add_argument(f"--pxp2p-{arch}", default="")
            p.add_argument(f"--etcd-{arch}", default="")
        p.add_argument("--rebuild-release", action="store_true")

    p = common("plan", inv=True)
    p.add_argument("--ceremony", action="append", default=[], metavar="NAME=VALUE",
                   help="a value of ceremony.env (CANON_ROOT, VAL_DIR, MIX_WEIGHTS, CIDX_DIR, LR_SCHED, ...)")
    from ops.launch.fine3.fleet import explain as EX  # noqa: PLC0415 - registers `plan --explain` (its code is in its own file)

    EX.register(p, cmd_plan)
    p = common("bootstrap")
    p.add_argument("--host", default="")
    p.add_argument("--check", action="store_true", help="change nothing; report what would change")
    p.add_argument("--no-keys", action="store_true")
    release_flags(p)
    common("keys")
    p = common("genesis")
    p.add_argument("--execute", action="store_true", help="proof runs only: run the two sheets on the ceremony host")
    p.add_argument("--after-prepare", action="store_true")
    p.add_argument("--trust-root-sha256", default="")
    p.add_argument("--ceremony-timeout-s", type=float, default=3600.0)
    p.add_argument("--no-relay-start", action="store_true", help="end after the pin; `fleetctl up` starts the relays")
    p = common("pin")
    p.add_argument("--trust-root-sha256", required=True)
    p.add_argument("--host", default="")
    p = common("distribute")
    p.add_argument("--host", default="")
    p = common("up")
    p.add_argument("--no-distribute", action="store_true")
    p.add_argument("--no-audit", action="store_true", help="start the roles even when the key audit flags a file")
    p.add_argument("--no-gate", action="store_true", help="do not end with the launch checklist (`fleetctl gate`)")
    KA.register(sub)
    OG.register(sub)        # status, pause, resume, gate
    from ops.launch.fine3.fleet import renew as RN  # noqa: PLC0415 - registers `renew` (its code is in its own file)

    RN.register(sub)
    common("source-reissue")
    p = common("stop")
    p.add_argument("--all", action="store_true")
    p.add_argument("--host", default=None)
    p.add_argument("--role", default=None)
    p = common("restart-role")
    p.add_argument("instance")
    p.add_argument("--host", required=True)
    p = common("replace-host")
    p.add_argument("--host", required=True, help="the role host of the plan whose machine is gone")
    p.add_argument("--new-ssh", default="", help="how the new machine is reached (same addresses)")
    p.add_argument("--new-private-addr", default="")
    p.add_argument("--new-public-addr", default="")
    p.add_argument("--restored-keys", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true", help="proof runs only: run the steps that need an operator seed through "
                   "the transport (otherwise each is printed for the operator and the command waits)")
    p.add_argument("--operator-seed-file", default="", help="the run operator's seed ON the ceremony host (relay role "
                   "certificates, the retirement of a lost relay's record); default: the ceremony's keys/operator.seed")
    p.add_argument("--rotation-seed-file", default="", help="the seed of operator_keys.halt_resume_operator_pub ON the "
                   "ceremony host: it orders a validator rotation")
    p.add_argument("--rotate-validator", action="store_true", help="replace the lost validator by a new key (a rotation ordered "
                   "with the operator key). NOT the default: in this tree the relays' sidecars refuse the first head after an "
                   "admission the new validator signed (rehearsal r5)")
    release_flags(p)
    p = common("rotate")
    p.add_argument("what", choices=("validator", "notes"))
    p.add_argument("--remove", default="")
    p.add_argument("--add-id", default="")
    p.add_argument("--add-pubkey-hex", default="", help="not used: the step reads the new validator's <id>.pub.json")
    p.add_argument("--add-pubkey-json", default="", help="the new validator's <id>.pub.json ON the ceremony host "
                   "(default: <etc>/ceremony/pubkeys/<add-id>.pub.json)")
    p.add_argument("--operator-seed-file", default="", help="proof runs with --execute: the operator key's seed ON the ceremony host")
    p.add_argument("--execute", action="store_true")
    p = common("reenter")
    p.add_argument("--execute", action="store_true")
    p = common("store-restore")
    p.add_argument("--target-host", default="", help="host taking over the three voters (default: standby store host)")
    p.add_argument("--from-snapshot", default="", help="snapshot file path on target host instead of standby data dir")
    p.add_argument("--bump-revision", type=int, default=1_000_000, help="raise restored store revision by this much (default 1,000,000)")
    p.add_argument("--etcdctl", default="", help="etcdctl binary path on target host (default <bin>/etcdctl or PATH)")
    p.add_argument("--mark-only", action="store_true", help="stop after marking store-restore/pending so operator can repoint DNS first")
    p = common("store-authorize")
    p.add_argument("--last-lost-head-seq", type=int, default=None, help="newest head seq seen by any surviving relay/validator (default: restored + 1)")
    p.add_argument("--operator-seed-file", default="", help="proof runs with --execute: halt-resume operator seed ON ceremony host")
    p.add_argument("--execute", action="store_true")
    p = common("join-command")
    p.add_argument("--os", choices=("linux", "mac"), required=True)
    a = ap.parse_args(argv)
    if getattr(a, "run", None):     # a subcommand registered by its own module
        return a.run(a)
    return {"plan": cmd_plan, "bootstrap": cmd_bootstrap, "keys": cmd_keys, "genesis": cmd_genesis, "pin": cmd_pin,
            "distribute": cmd_distribute, "up": cmd_up, "source-reissue": cmd_source_reissue, "stop": cmd_stop,
            "restart-role": cmd_restart_role, "replace-host": cmd_replace_host, "rotate": cmd_rotate,
            "reenter": cmd_reenter, "store-restore": cmd_store_restore, "store-authorize": cmd_store_authorize,
            "join-command": cmd_join_command}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
