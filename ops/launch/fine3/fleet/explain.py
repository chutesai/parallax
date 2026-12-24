#!/usr/bin/env python3
"""``fleetctl plan --explain``: a dry run that says, host by host and in order, exactly what ``bootstrap``,
``genesis``, ``distribute`` and ``up`` will do there.

Nothing is touched and, without ``--plan-dir``, nothing is written. The text is made from the same objects the
commands use: the plan (``plan.build_plan``), the unit files (``plan.render_unit``), the role command lines
(``role_exec.role_argv``, asked without a work tree: a path that is only known after the ceremony is printed as
``<... after the ceremony>``), the firewall rules of the plan, and ``fleetctl.select_files`` for what is
copied to a host and what never is. A plan that the check refuses is explained too: the refusals come first
and the exit code is 1.

What is a MODEL here, and said so in the output: the list of files of the ceremony's work tree. The real
list is read on the ceremony host after the ceremony; the model holds the names the ceremony makes for this
plan, and the selection itself is the kit's own function.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from ops.launch.fine3.fleet import plan as PL  # noqa: E402

PY = "<python>"

# the check that must pass after each start phase (fleetctl.gate_phase), in the operator's words
GATES = {
    "store": "every control store voter answers on its own host and all report ONE cluster id",
    "dist": "each corpus server answers its health page; the release and blob mirror ports are open; one real block is "
            "fetched from every corpus server and verified against the pinned root key; then each server's deep health page says its last look at its member store and (a replica) its origin did not fail",
    "relays": "each relay's unit is active and its log holds RELAY_READY",
    "validators": "each admission signer answers its health page; each ownership validator's log holds VALIDATOR_READY",
    "gateway": "from the gateway host every signer is reached through its firewall; the admission coordinator answers; the "
               "public parameters are served and verify under both pins (root key, run CA)",
    "owners": "an owner map is published by an assigner; the owner slots are registered at a relay",
    "homes": "each trunk home's status page says started (and when small_cohort_reference is enabled, reference-worker reports backend=native_cpu)",
    "watch": "the alarms watcher of this host is active and has written a HEARTBEAT line to its log",
}


# ------------------------------------------------------------------------------------------- role command lines
class _After(dict):
    """A value that is only known after the ceremony (a certificate path read from the work tree)."""

    def __init__(self, trail: tuple = ()):
        super().__init__()
        self._trail = trail

    def __missing__(self, key):
        return _After(self._trail + (str(key),))

    def get(self, key, default=None):
        return self[key]

    def __str__(self) -> str:
        return f"<{'.'.join(self._trail)}: after the ceremony>"

    __repr__ = __str__

    def __bool__(self) -> bool:
        return True


@contextlib.contextmanager
def _no_work_tree(role_exec_module):
    """Ask ``role_argv`` for a command line on a machine that holds no work tree, and let it write nothing:
    inside this block the module's ``Path`` makes no directory, every file "is there" except the marker of a
    voter that joins an existing store, and a JSON file of the work tree reads as placeholders."""
    base = type(Path())

    class DryPath(base):  # noqa: D401 - a path that neither reads nor writes
        def mkdir(self, *a, **k):
            return None

        def is_file(self):
            return True

        def exists(self):
            return self.name != "JOIN_EXISTING"

    saved = (role_exec_module.Path, role_exec_module._json)
    role_exec_module.Path = DryPath
    role_exec_module._json = lambda path: _After((Path(str(path)).name,))
    try:
        yield
    finally:
        role_exec_module.Path, role_exec_module._json = saved


def role_command(plan: dict, host: str, instance: str) -> tuple[str, list[str]]:
    """(the command line the unit's role will run, the names of the variables added to its environment).
    When it cannot be built here the first value says why."""
    from ops.launch.fine3.fleet import role_exec as RE

    try:
        with _no_work_tree(RE):
            argv, env = RE.role_argv(plan, host, instance, python=PY)
    except SystemExit as exc:
        return f"(built on the host when the role starts; here: {exc})", []
    except Exception as exc:  # noqa: BLE001 - a dry run never stops for one command line
        return f"(built on the host when the role starts; here: {type(exc).__name__}: {exc})", []
    return " ".join(str(x) for x in argv), sorted(env)


# ------------------------------------------------------------------------------------------- pieces
def real_path(plan: dict, host: str, path: str) -> str:
    """Where a path of the plan really lives on this host (the bulky trees are links onto ``data_dir``)."""
    h, p = plan["hosts"][host], plan["paths"]
    if not h.get("data_dir"):
        return path
    for name in ("work", "state", "serve"):
        if path == p[name] or path.startswith(p[name] + "/"):
            return f"{h['data_dir']}/{plan['run_name']}/{name}{path[len(p[name]):]}"
    return path


def _who(plan: dict, source: str) -> str:
    if source == PL.WORLD:
        return "anywhere (learners)"
    if source in plan["mgmt_cidrs"]:
        return f"{source} (the operator's range, mgmt_cidrs)"
    names = sorted(n for n, h in plan["hosts"].items()
                   if source in (f"{h['private_addr']}/32", f"{h['public_addr']}/32"))
    return f"{source.removesuffix('/32')} ({', '.join(names)})" if names else source


def rule_sentence(plan: dict, rule: dict) -> str:
    """One firewall rule as a sentence."""
    world = PL.WORLD in rule["sources"]
    srcs = ", ".join(_who(plan, s) for s in rule["sources"])
    return f"accepts {rule['proto'].upper()} {rule['port']} from {srcs}{'' if world else ' only'}: {rule['why']}"


def unit_lines(plan: dict, host: str, unit: dict) -> list[str]:
    text = PL.render_unit(plan, host, unit)
    kv: dict[str, list[str]] = {}
    for ln in text.splitlines():
        k, sep, v = ln.partition("=")
        if sep:
            kv.setdefault(k, []).append(v)

    def one(k: str) -> str:
        return (kv.get(k) or [""])[0]

    restart = {"always": "started again after ANY exit", "on-failure": "started again after a failure only"}.get(one("Restart"), one("Restart"))
    bits = [f"user {one('User')}", f"Restart={one('Restart')} ({restart}, after {one('RestartSec')} s, no start limit)",
            f"CPUs {one('CPUAffinity') or 'not pinned'}",
            f"memory ceiling {one('MemoryMax') or 'none'}" + (f", CPU quota {one('CPUQuota')}" if one("CPUQuota") else ""),
            f"open files {one('LimitNOFILE')}"]
    out = [f"  unit {unit['unit']}: " + "; ".join(bits) + "; enabled by bootstrap, started by `up`"]
    if one("ExecStartPre"):
        out.append(f"      before each start: {one('ExecStartPre').split(' ')[-1]} (exit {one('RestartPreventExitStatus')} = not started "
                   "and not retried: its log shows a halted fragment and the run seals no halt operator key)")
    cmd, env = role_command(plan, host, unit["instance"])
    out.append(f"      runs: {cmd}")
    if env:
        out.append(f"      with: {', '.join(env)} (the relays' sealed public addresses dialled at their private ones)")
    return out


def model_work_tree(plan: dict) -> tuple[list[str], dict[str, list[str]]]:
    """(files, private map) of the ceremony's work tree AS A MODEL for this plan: the names the ceremony makes,
    and which host owns each private one (the kit reads the real map on the ceremony host:
    ``fleetctl.PRIVATE_MAP``; the test keeps this model equal to that code's answer)."""
    files = ["prep_info.json", "cluster_info.json", "cluster_public.json", "etcd_info.json",
             "run/run-object.cbor", "run/cluster-genesis.cbor", "trust/root.pub",
             "keys/root.seed", "keys/control-service.seed", "keys/control-service.pub", "keys/canon-replica.seed",
             "pki/tls_ca.crt", "pki/tls_ca.key", "pki/control_client/cert.pem", "pki/control_client/key.pem",
             "trunk_genesis/<the genesis blobs>", "canon_stage/<the corpus manifest>", "owner_genesis_bank/manifest.cbor",
             "tls/canon-origin.crt", "tls/canon-origin.key"]
    # one control store client key and one corpus server key PER HOST (the first sheet's `prepare
    # --per-host-certs-json`, fleet/hostcerts.py): the ceremony host's own client key at the standard path, every
    # other host's under hosts/<host>/ (installed at the standard path ON that host by `distribute`); the origin's
    # corpus key to the origin, each replica host's own under tls/hosts/<host>/
    cer = plan.get("ceremony") or ""
    private: dict[str, list[str]] = {"pki/control_client/key.pem": [cer],
                                     "tls/canon-origin.key": sorted({d["host"] for d in plan["dist"] if d["kind"] == "origin"})}
    for h in sorted(plan["hosts"]):
        if h != cer:
            files += [f"pki/control_client/hosts/{h}/control-client.crt", f"pki/control_client/hosts/{h}/control-client.key"]
            private[f"pki/control_client/hosts/{h}"] = [h]
    for h in sorted({d["host"] for d in plan["dist"] if d["kind"] == "replica"}):
        files += [f"tls/hosts/{h}/canon-replica.crt", f"tls/hosts/{h}/canon-replica.key"]
        private[f"tls/hosts/{h}"] = [h]
    for v in plan["voters"]:
        files += [f"pki/etcd_voters/{v['index']}/cert.pem", f"pki/etcd_voters/{v['index']}/key.pem"]
        private[f"pki/etcd_voters/{v['index']}/key.pem"] = [v["host"]]
    st = plan.get("standby_store")
    if st:
        files += [f"pki/etcd_voters/{st['name']}.crt", f"pki/etcd_voters/{st['name']}.key"]
        private[f"pki/etcd_voters/{st['name']}.key"] = [st["host"]]
    for v in plan["validators"]:
        # admission signer server TLS pair
        files += [f"pki/admission/admission-signer-{v['id']}.crt", f"pki/admission/admission-signer-{v['id']}.key"]
        private[f"pki/admission/admission-signer-{v['id']}.key"] = [v["host"]]
        # the server certificate of a relay membership validator: issued by the second sheet when the plan has
        # host mobility; its key is the validator host's whether or not the file exists
        private[f"pki/validators/{v['id']}.key"] = [v["host"]]
        if PL.needs_relay_validators(plan):
            files += [f"pki/validators/{v['id']}.crt", f"pki/validators/{v['id']}.key"]
    gw_hosts = [g["host"] for g in plan.get("gateways") or []]
    if gw_hosts:
        files += ["pki/admission/admission-coordinator.crt", "pki/admission/admission-coordinator.key",
                  "pki/admission/admission-coordinator-client.crt", "pki/admission/admission-coordinator-client.key"]
        private["pki/admission/admission-coordinator.key"] = gw_hosts
        private["pki/admission/admission-coordinator-client.key"] = gw_hosts
    for r in plan["relays"]:
        files += [f"pki/relays/{r['index']}/cert.pem", f"pki/relays/{r['index']}/key.pem",
                  f"volumes/relay-{r['index']}/node.key", f"volumes/relay-{r['index']}/control.key"]
        private[f"pki/relays/{r['index']}/key.pem"] = [r["host"]]
        private[f"volumes/relay-{r['index']}"] = [r["host"]]
    for h in plan["homes"]:
        i = h["home_index"]
        files += [f"trunk_home_keys/home-{i}.key", f"pki/trunk_homes/home-{i}.crt", f"pki/trunk_homes/home-{i}.key"]
        private[f"trunk_home_keys/home-{i}.key"] = [h["host"]]
        private[f"pki/trunk_homes/home-{i}.key"] = [h["host"]]
    if isinstance(plan.get("small_cohort_reference"), dict) and plan["small_cohort_reference"].get("enabled"):
        files += ["keys/reference-corpus.seed", "keys/reference-corpus.pub", "keys/canon-allow-reference.pub",
                  "export/export_meta.json"]
        private["keys/reference-corpus.seed"] = sorted({h["host"] for h in plan["homes"]})
    return files, private


def _is_private_name(f: str, private: dict) -> bool:
    return any(f == p or f.startswith(p.rstrip("/") + "/") for p in private) or f.endswith((".key", ".seed"))


# ------------------------------------------------------------------------------------------- the text
def explain(plan: dict, refusals: list[str] | None = None) -> list[str]:
    from ops.launch.fine3.fleet import bootstrap as BS
    from ops.launch.fine3.fleet import fleetctl as FC

    p, run = plan["paths"], plan["run_name"]
    prod = bool(plan["production"])
    cer = plan.get("ceremony") or ""
    real = not p["prefix"]
    out: list[str] = []
    for r in refusals or []:
        out.append(r)
    if refusals:
        out += [f"EXPLAIN_OF_A_REFUSED_PLAN refusals={len(refusals)}: `fleetctl plan` writes nothing for this inventory and no "
                "other command will run; what follows is what the kit WOULD do with it", ""]
    out += [f"# What the kit will do for run `{run}` (shape {plan['shape']}, {'PRODUCTION' if prod else 'PROOF'} run). "
            "A dry run: no host was contacted.",
            f"# {PY} is {p['python']}; system steps run through `sudo -n`" + ("" if real else " (NOT here: paths.prefix is set, a rehearsal without root)") + ".",
            *[f"WARNING {w}" for w in FC.PL.plan_warnings(plan)],
            "",
            "== ORDER ==",
            "1. bootstrap   every host, repeatable: users, directories, release, interpreter, units (enabled, not started), "
            "firewall, limits; then the keys that belong to a host are made ON that host",
            "2. genesis     the ceremony on " + (cer or "(NO CEREMONY HOST)") + ": sheet 1 (prepare), the voters and their quorum, "
            "sheet 2 (finalize), the root key pin on every host, the relays at once",
            "3. up          distribute (each host gets only what its roles read), then start by phase, a gate after each: "
            + " -> ".join(FC.UP_PHASES),
            ""]
    files, private = model_work_tree(plan)
    total_units = 0
    for host, h in plan["hosts"].items():
        out += [f"== HOST {host} ==",
                f"  reached as: {h['ssh'] or '(NO ssh TARGET)'}   arch {h['arch']}   private {h['private_addr'] or '-'}   "
                f"public {h['public_addr'] or '-'}" + (f" ({'on its interface' if h['public_on_nic'] else 'translated in front of the host'})" if h["public_addr"] else ""),
                f"  roles: {', '.join(h['roles'])}",
                "", "-- bootstrap on this host --"]
        users = BS.host_users(plan, host)
        out.append(f"  group {plan.get('service_group') or '-'} and users {', '.join(users) or '-'}: made when absent "
                   "(system accounts, no login shell, no home directory)")
        for d in h.get("dirs") or []:
            rp = real_path(plan, host, d["path"])
            out.append(f"  directory {d['path']}  {d['owner']}:{d['group']} {d['mode']}"
                       + (f"  -> really {rp}" + (" (a link onto data_dir)" if d["path"] in (p["work"], p["state"], p["serve"]) else "")
                          if rp != d["path"] else ""))
        for d in h.get("owned_after_ceremony") or []:
            rp = real_path(plan, host, d["path"])
            out.append(f"  directory {d['path']}  {d['owner']}:{d['group']} {d['mode']}  made by the ceremony, owner set after it"
                       + (f"  -> really {rp}" if rp != d["path"] else ""))
        if not h.get("data_dir"):
            out.append("  (no data_dir in the inventory: the work tree, the role state and the served files are on the root disk)")
        out += [f"  release: the stamped tree of this checkout, its digest checked BEFORE unpacking, at {p['releases']}/<stamp>; "
                f"{p['release']} links to it",
                f"  binaries: {p['pxp2p']} and {p['etcd']} ({h['arch']}), each installed only when its digest is the release's",
                "  interpreter: " + (f"python mode 'existing': {p['python']} becomes a wrapper of {h.get('python_bin') or '(NO python_bin)'}"
                                     if (plan.get("python") or {}).get("mode") == "existing" else
                                     f"python mode 'uv': uv {BS.UV['version']} (digest pinned) is fetched, then `uv sync --frozen` of the "
                                     f"release's lock file into {p['venv']}"),
                f"  the plan itself at {p['plan']} (the units read it)"]
        for u in h["units"]:
            out += unit_lines(plan, host, u)
            total_units += 1
        out.append(f"  unit mesh-{run}-firewall.service: applies {p['firewall']} at boot, before the network; every role unit requires it")
        out.append("  firewall: inbound and forwarded traffic dropped unless listed (loopback, answers to our own connections and "
                   "rate-limited ping are accepted); every IPv6 inbound connection dropped; outbound open. Not applied when the "
                   "rules would cut the ssh connection that applies them.")
        for r in h["firewall"]:
            out.append("    " + rule_sentence(plan, r))
        out.append("  sysctl: " + "; ".join(f"{k} = {v}" for k, v in sorted(h["sysctl"].items())))
        out.append("  journal: at most 8 GiB, 20 GiB kept free, 14 days; refused when timedatectl does not say the clock is synchronised")
        # keys
        out += ["", "-- keys MADE on this host (by `bootstrap`, as the role's user; only the public half leaves it) --"]
        made = []
        for v in plan["validators"]:
            if v["host"] == host:
                made.append(f"  validator key {v['id']} in {p['keys']}/validator/{v['id']} (user mesh-validator)")
        for g in plan["gateways"]:
            if g["host"] == host:
                made.append(f"  admission coordinator key in {p['keys']}/admission_coordinator (user mesh-gateway)")
        for o in plan["owners"]:
            if o["host"] == host:
                made.append(f"  expert owner host key in {p['keys']}/owner_host/key (user mesh-owner)")
        out += made or ["  none"]
        if any(v["host"] == host for v in plan["validators"]):
            out.append(f"  (written here, public: {p['etc']}/owner_hosts_allowed.txt, the owner hosts' public keys)")
        # genesis
        out += ["", "-- genesis on this host --"]
        if host == cer:
            cd = f"{p['etc']}/ceremony"
            out.append(f"  placed in {cd}: genesis_1_prepare.sh, genesis_2_finalize.sh, ceremony.env, relay_specs.json, "
                       "trunk_home_specs.json and the public keys collected by bootstrap")
            if prod:
                out += [f"  YOU run, as user {plan['service_user']}: bash {cd}/genesis_1_prepare.sh   (makes the root key and the run CA here)",
                        f"  YOU run, after the voters have a quorum: bash {cd}/genesis_2_finalize.sh   (prints TRUST_ROOT_SHA256)",
                        "  the kit runs neither of them and is refused `--execute` on a production run"]
            else:
                out.append(f"  the kit runs both sheets here only with `genesis --execute` (a proof run): bash {cd}/genesis_1_prepare.sh, "
                           f"then bash {cd}/genesis_2_finalize.sh")
            out.append(f"  written by the kit once the voters agree: {p['work']}/etcd_info.json")
        voters_here = [v for v in plan["voters"] if v["host"] == host]
        if voters_here:
            out.append("  after sheet 1: prep_info.json and pki/ are copied here (this host's voter key, no other), then started: "
                       + ", ".join(f"voter:{v['index']}" for v in voters_here) + f"; gate: {GATES['store']}")
        out.append(f"  after sheet 2: the root PUBLIC key is placed at {p['root_pin']} (read-only) and its sha256 compared with the "
                   "digest " + ("YOU type from your own ceremony output" if prod else "of the ceremony") + "; a different pin already there is refused")
        relays_here = [r for r in plan["relays"] if r["host"] == host]
        if relays_here:
            out.append("  after the pin, however long ago finalize was (the validators sign fresh copies of the root-signed relay list "
                       "and this host issues each relay's own peer record with the relay's own key first): the small files are copied here and started: "
                       + ", ".join(f"relay:{r['index']}" for r in relays_here) + f"; gate: {GATES['relays']}")
        # distribute
        out += ["", "-- distribute to this host (MODEL of the ceremony's work tree; the selection is the kit's own) --"]
        if host == cer:
            out.append("  nothing is copied: this is the ceremony host, the work tree is made here")
        else:
            got, withheld = FC.select_files(plan, host, files, private)
            own = [f for f in got if _is_private_name(f, private)]
            common = [f for f in got if f not in own]
            never = sorted((set(files) - set(got)))
            out.append("  COPIED, public or shared by every trusted role: " + (", ".join(common) or "none"))
            out.append("  COPIED, this host's own private files: " + (", ".join(own) or "none"))
            out.append("  NEVER copied here: " + (", ".join(never) or "none"))
            out.append("  a file this host already holds is not overwritten; after the copy the kit looks for a forbidden name "
                       "on this host and stops if it finds one")
        # up
        out += ["", "-- up on this host (start order; a unit that already runs is left alone) --"]
        known = set(FC.UP_PHASES)
        for phase in list(FC.UP_PHASES) + sorted({u["phase"] for u in h["units"]} - known):
            mine = [u["instance"] for u in h["units"] if u["phase"] == phase]
            if mine:
                gate = GATES.get(phase, "(no gate text for this phase: see fleetctl.gate_phase)")
                out.append(f"  phase {phase}: start {', '.join(mine)}; then the gate: {gate}")
        if not h["units"]:
            out.append("  no unit runs on this host")
        out.append("")
    out += ["== WHAT THE KIT WILL NOT DO ==",
            "- make, read or copy the ROOT key, or run a command that uses it: in a production run you run the two ceremony "
            "sheets yourself on the ceremony host and you type the fingerprint",
            "- copy the corpus: it stays on the corpus-origin host (the ceremony reads the corpus manifest and the validation "
            "sets: they must be on the ceremony host before `genesis`)",
            "- copy a validator, coordinator or owner host key off its host, the run CA's private key off the ceremony host, "
            f"or one relay's key to another host; these names never leave the ceremony host: {', '.join(FC.NEVER_NAMES)}",
            "- format or mount a disk, change the cloud's own rules, or stop a unit that is on a host and no longer in the plan",
            "- open a port to learners except on relays, the gateway and distribution; open anything on a learner",
            "",
            f"EXPLAIN_DONE hosts={len(plan['hosts'])} units={total_units} "
            f"firewall_rules={sum(len(h['firewall']) for h in plan['hosts'].values())} refusals={len(refusals or [])}"]
    return out


def cmd_explain(a) -> int:
    try:
        inv = PL.load_inventory(a.inventory)
    except (PL.InventoryError, ValueError, OSError) as exc:
        print(f"REFUSED_INVENTORY: {exc}", flush=True)
        return 1
    plan = PL.build_plan(inv)
    bad = PL.check_plan(plan, repo=_REPO)
    lines = explain(plan, bad)
    for ln in lines:
        print(ln, flush=True)
    if getattr(a, "plan_dir", None):
        d = Path(a.plan_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "EXPLAIN.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"EXPLAIN_WRITTEN {d / 'EXPLAIN.txt'} (the plan itself is written by `fleetctl plan` without --explain)", flush=True)
    return 1 if bad else 0


def register(plan_parser, cmd_plan) -> None:
    """``--explain`` on fleetctl's ``plan`` subcommand; with it ``--plan-dir`` is optional."""
    plan_parser.add_argument("--explain", action="store_true",
                             help="print what bootstrap, genesis, distribute and up will do on each host; touch and write nothing")
    for act in plan_parser._actions:  # noqa: SLF001 - argparse has no public way to relax one option afterwards
        if act.dest == "plan_dir":
            act.required = False

    def run(a) -> int:
        if a.explain:
            return cmd_explain(a)
        if not a.plan_dir:
            plan_parser.error("--plan-dir is required (only `plan --explain` works without it)")
        return cmd_plan(a)

    plan_parser.set_defaults(run=run)
