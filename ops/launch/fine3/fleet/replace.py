"""`fleetctl replace-host` of a plan with mobility: the lost host's roles come back on a new machine, each by the
tree's own path, each step on the machine that holds the needed key.

    voter      the lost member of the control store is replaced at its own address under the SAME voter identity
               (`fleet_ops.py voter replace`: the operator's signed address record, the lost member removed, a learner
               member added, the unit started with JOIN_EXISTING, promoted). Needs the sealed
               relay_tier_policy.voter_url_records and follow_store_members (the mobility sheets seal them)
    relay      a NEW relay key made on the new machine (`fleet_ops.py relay init`), certified where the operator seed
               and the run's CA key live (`mobility.py relay-certify`), the lost relay's record retired by the
               operator (`relay retire --operator-seed-file`), the relay unit started on the new machine with the
               runtime relay record in its volume (the launcher's ordinary relay command: a volume that holds
               `runtime-relay.cbor` and a key outside the ceremony's set starts as a relay admitted at run time),
               admitted by the validators (`relay admit`).  The relay takes the lost relay's ADDRESS and with it its
               trunk seat: this tree's launcher cannot seal seats by key (`legacy_trunk_home.relay_ids`).
               A relay of the ceremony that HELD THE CONTROL SERVICE KEY (relays 0 to 2: their node keys are the voter
               identities) comes back the same way, as an ORDINARY relay: the new key gets no control service key and
               is no voter identity. The lost identity stays what it is in every head (a certificate; its store
               member is the one replaced above); heads are signed by the control relays that remain. A new voter
               identity is a membership change this tree has no operator path for (CONTROL_RELAY in unpublished engineering notes).
    home       the same key (the ceremony holds it), `--resume auto`, after its relay is back
    owner      a new key, added to the validators' allowed lists (as before)
    validator  a new key made on the new machine and rotated in, ordered with the run's operator key
               (`launch_common.py validator-rotate`); the plan is written again and applied to every host; the
               admission coordinator is restarted with the new list of signers

Steps that need the operator's seeds are RUN by the kit only with `--execute` on a proof run; otherwise the line
is printed for the operator and the command ends with exit 5: run the line where the key lives, then run the same
`replace-host` command again (finished steps are remembered in `<plan-dir>/replace_<host>.json`).
"""
from __future__ import annotations

import base64
import json
import re
import shlex
import time
from pathlib import Path

from ops.launch.fine3.fleet import plan as PL
from ops.launch.fine3.fleet.mobility import ROLE_CERT_DAYS

WAIT_EXIT = 5
# what a validator that was rotated in does not run: relay membership votes are counted from the SEALED validator set
# (its ownership validator and its owner map assigner follow the signed chain since 31a9f1d76 and are started)
SEALED_SET_ONLY = ("relay-validator",)
# A relay admitted at run time opens its port only after it has waited for a head that cannot name it yet: three
# query deadlines (360 s at the launch shape's 120 s) unless the run seals relay_tier_policy.runtime_relay_no_head_wait
# (the mobility sheets do). Its peer record lives 600 s from `relay record`: the wait below leaves time to admit.
LISTEN_WAIT_S = 500
# A new relay key in a lost relay's place keeps the relay's address and its relay port (the trunk seat is that
# address) and moves its SIDECAR to another port. The run's root-signed bootstrap list names the lost key at the old
# sidecar port for the rest of the run, and a sidecar that dials a listed key and finds another one there ends
# itself ("impostor peer id": rehearsal r2 of an internal lane, where the lost relay was first in the list: the new relay's
# own sidecar found itself there and never started; r1, where it was second, passed). With nothing answering at
# the old port the entry is an unreachable source, which every sidecar passes over.
SIDECAR_PORT_STEP = 100

OPS_ENV = r'''
import json, os, shlex
from pathlib import Path
work = Path(os.environ["WORK"])
pki = json.loads((work / "prep_info.json").read_text())["pki"]; cc = pki["control_client"]
ei = json.loads((work / "etcd_info.json").read_text())
for k, v in (("MESH_ETCD_TLS_CA", pki["ca_cert_path"]), ("MESH_ETCD_TLS_CERT", cc["cert_path"]), ("MESH_ETCD_TLS_KEY", cc["key_path"]),
             ("MESH_GRPC_TLS", "1"), ("MESH_GRPC_TLS_CA", pki["ca_cert_path"]),
             ("MESH_GRPC_TLS_CERT", cc["cert_path"]), ("MESH_GRPC_TLS_KEY", cc["key_path"]),
             ("CID", ei["cluster_id_hex"]), ("CA", pki["ca_cert_path"])):
    print(f"export {k}={shlex.quote(str(v))}")
'''


class Waits(Exception):
    """An operator step was printed and not run by the kit."""


class State:
    def __init__(self, path: Path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.is_file() else {"steps": {}}

    def get(self, name: str):
        return self.d["steps"].get(name)

    def put(self, name: str, value) -> None:
        self.d["steps"][name] = value
        self.path.write_text(json.dumps(self.d, indent=1, sort_keys=True) + "\n")


def _doc(out: str, token: str = "") -> dict:
    """The JSON document a command printed (after ``token`` when given)."""
    s = out[out.index(token) + len(token):] if token else out
    return json.JSONDecoder().raw_decode(s[s.index("{"):])[0]


def ops_preamble(plan: dict) -> str:
    """Shell lines for an operator command on the ceremony host: the store's client certificate (host-local
    paths), the store's cluster id, the common arguments."""
    eps = ",".join(plan["sealed"]["etcd_endpoints"])
    return ("export WORK\neval \"$(\"$PY\" - <<'__PY__'\n" + OPS_ENV + "\n__PY__\n)\"\n"
            f"S=\"--run-dir $WORK/run --etcd-endpoints {eps} --etcd-cluster-id $CID\"\n"
            "F=\"$PY ops/launch/fine3/fleet_ops.py\"\n")


def quorum_args(plan: dict, lost: str) -> str:
    """--relay-validators / --relays of an operator command: every active relay-validator and every
    control/head-signer relay that is not on the lost host, at private addresses."""
    vals = [
        v["relay_validator"]
        for v in plan["validators"]
        if v["host"] != lost and (not v.get("rotated_in") or plan.get("head_signer_replacement"))
    ]
    relays = [
        f"{r['trusted_ip']}:{r['backbone_port']}"
        for r in plan["relays"]
        if r["host"] != lost and (not r.get("runtime") or r.get("head_signer_ordered"))
    ]
    return (f"--relay-validators {','.join(vals)} --relays {','.join(relays)} --threshold {int(plan['validator_quorum'])} "
            "--tls-ca-cert \"$CA\"")


def refusals(plan: dict, host: str, *, new_addresses: bool, sealed: dict) -> list[str]:
    """Why this host cannot be replaced as asked (empty: go on)."""
    bad = []
    roles = plan["hosts"][host]["roles"]
    if new_addresses and "relay" in roles:
        bad.append("REFUSED_NEW_ADDRESS_RELAY: a relay of this fleet holds a trunk seat, and in this run a seat is the relay's "
                   "sealed ADDRESS: this tree's launcher cannot seal seats by key (legacy_trunk_home.relay_ids needs "
                   "dynamic_homes and finalize has no way to seal it), so the replacement must have the lost relay's "
                   "addresses. Re-attach the addresses to the new machine and run again without --new-*-addr.")
    elif new_addresses:
        bad.append("REFUSED_NEW_ADDRESS: change the host's addresses in the inventory, `fleetctl plan`, `fleetctl bootstrap` "
                   "(every host's firewall and translation table follow), then replace at the planned addresses")
    return bad


def store_lost(plan: dict, host: str) -> bool:
    here = sum(1 for v in plan["voters"] if v["host"] == host)
    return here > 0 and len(plan["voters"]) - here < len(plan["voters"]) // 2 + 1


def not_restorable(plan: dict, host: str, *, sealed: dict, a, voter_relays: set[int], control_left: int | None = None) -> dict[str, str]:
    """unit kind -> why it is not brought back. ``control_left``: how many relays that hold the control service key
    remain when this host's are gone (None: not known)."""
    out: dict[str, str] = {}
    roles = plan["hosts"][host]["roles"]
    mine = [r for r in plan["relays"] if r["host"] == host]
    why = ""
    if mine and not sealed.get("genesis_relays_ordinary"):
        why = ("RELAY_RECORD_CANNOT_BE_RETIRED: the run does not seal relay_tier_policy.genesis_relays_ordinary, so the lost "
               "relay's record stays and no new key can be admitted at its address")
    elif any(r["index"] in voter_relays for r in mine) and control_left is not None and control_left < 1:
        why = ("NO_HEAD_SIGNER_LEFT: this relay held the control service key and no other relay that holds it is left in "
               "the plan (each loss of a control relay leaves one holder fewer; a new key gets none). Nothing signs a "
               "head any more: THE RUN CANNOT CONTINUE, stop the fleet and make a new ceremony")
    if why:
        out["relay"] = why
        for k in ("home", "reference-worker", "public-params"):
            if any(u["kind"] == k for u in plan["hosts"][host]["units"]):
                out[k] = f"its relay is not restored ({why.split(':')[0]})"
    if "validator" in roles and not a.restored_keys:
        if sealed.get("validator_rotation") and not getattr(a, "rotate_validator", False):
            v = ("VALIDATOR_NOT_ROTATED: its key was lost with the machine. The run seals validator rotation, and the kit "
                 "rotates a new key in only when asked (--rotate-validator, ordered with the run's operator key). Without "
                 "it the fleet goes on with the validators that remain (what stopped every relay after a rotation in "
                 "rehearsal r5, the first head after an admission the new validator signed, is fixed since 40a613f56: the "
                 "validator set links travel in the certified cut)")
            for k in ("admission-signer", "term-signer", "ownership-validator", "owner-assigner", "relay-validator"):
                out[k] = v
        elif not sealed.get("validator_rotation"):
            v = "VALIDATOR_KEY_LOST: its key lived only on the lost host and the run does not seal validator_quorum.rotation"
            for k in ("admission-signer", "term-signer", "ownership-validator", "owner-assigner", "relay-validator"):
                out[k] = v
        elif not sealed.get("head_signer_replacement"):
            out["relay-validator"] = ("NOT_IN_THE_SEALED_SET: relay membership votes are counted from the sealed validator set; "
                                      "the validator that is rotated in runs its admission signer, its ownership validator and "
                                      "its owner map assigner (they follow the signed validator chain)")
    if "gateway" in roles and not a.restored_keys:
        out["admission-coordinator"] = ("COORDINATOR_KEY_LOST: the admission coordinator's key lived only on the lost host and "
                                        "its public half is sealed; restore it from the operator's backup (--restored-keys)")
    if "voter" in roles and store_lost(plan, host):
        out["voter"] = "CONTROL_STORE_LOST: the lost host held a majority of the control store's members"
    elif "voter" in roles and not (sealed.get("voter_url_records") and sealed.get("follow_store_members")):
        out["voter"] = ("VOTER_REPLACE_NOT_SEALED: the lost member's data is gone and replacing a control store member needs a "
                        "run that seals relay_tier_policy.voter_url_records and follow_store_members (the mobility sheets "
                        "seal both since an internal lane; this run was sealed before): the store stays one member short")
    if "store-standby" in roles:
        out["store-standby"] = ("STANDBY_REJOIN: remove the dead standby member from the control store member list and "
                                "re-register the new host with `store_replica.py add` before starting store-standby:0")
    return out


class Replacement:
    def __init__(self, F, ctx, a, sealed: dict):
        self.F, self.ctx, self.a, self.sealed = F, ctx, a, sealed
        self.host = a.host
        self.st = State(ctx.plan_dir / f"replace_{a.host}.json")
        self.execute = bool(getattr(a, "execute", False)) and not ctx.plan["production"]

    @property
    def plan(self) -> dict:
        return self.ctx.plan

    # ------------------------------------------------------------------ helpers
    def operator_step(self, name: str, body: str, *, done: str = "", timeout: float = 180.0) -> str:
        """Run a step that needs an operator seed on the ceremony host (proof run with --execute), or print it and
        wait for the operator. ``done``: a shell test on the ceremony host that passes once the operator ran it."""
        F, cer = self.F, self.plan["ceremony"]
        if self.execute:
            _, out = F.rsh(self.ctx, cer, ops_preamble(self.plan) + body, timeout=timeout)
            return out
        if done and F.rsh(self.ctx, cer, done, check=False)[0] == 0:
            return ""
        p = self.plan["paths"]
        F.say(f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}) step={name}:")
        for ln in (f"cd {p['release']} && export PYTHONPATH={p['release']} WORK={p['work']} PY={p['python']} PIN={p['root_pin']}",
                   *[x for x in (ops_preamble(self.plan) + body).splitlines() if x.strip()]):
            F.say("    " + ln)
        raise Waits(name)

    def copy(self, src_host: str, src: str, dst_host: str, dst: str, *, mode: str = "644", user: str = "") -> None:
        F = self.F
        _, out = F.rsh(self.ctx, src_host, f"echo B64 $(base64 -w0 {shlex.quote(src)})", pre=False)
        b64 = re.search(r"B64 (\S+)", out).group(1)
        F.rsh(self.ctx, dst_host, f"mkdir -p {shlex.quote(str(Path(dst).parent))}; echo {b64} | base64 -d > {shlex.quote(dst)}; "
                                  f"chmod {mode} {shlex.quote(dst)}", pre=False, user=user)

    def rewrite_plan(self, change) -> None:
        """Change the inventory, plan again, write every file of the plan and apply it on every host that answers
        (the same idempotent bootstrap: plan.json, unit files, firewall)."""
        F, ctx = self.F, self.ctx
        if not (ctx.inventory and ctx.inventory.is_file()):
            raise SystemExit("replace-host of a mobility plan rewrites the plan: give --inventory")
        inv = json.loads(ctx.inventory.read_text())
        change(inv)
        plan = PL.build_plan(PL.normalize_inventory(inv))
        bad = PL.check_plan(plan, repo=ctx.repo)
        if bad:
            for b in bad:
                F.say(b)
            raise F.Gate("the plan after the replacement is refused; nothing was written")
        ctx.inventory.write_text(json.dumps(inv, indent=1) + "\n")
        PL.write_plan(plan, ctx.plan_dir)
        (ctx.plan_dir / "PLAN_SUMMARY.md").write_text(F.plan_summary(plan))
        ctx._plan = plan

    def apply_plan(self, hosts: list[str]) -> None:
        from ops.launch.fine3.fleet.bootstrap import bootstrap_host

        F, ctx = self.F, self.ctx
        rel, rd = F._release(ctx, self.a)
        for h in hosts:
            rep = bootstrap_host(ctx.plan, h, rel, rd, ctx.T(h))
            if rep.get("refusals"):
                raise F.Gate(f"applying the new plan on {h} was refused: {rep['refusals']}")
            F.say(f"PLAN_APPLIED {h} changed={len(rep.get('changed') or [])}")

    # ------------------------------------------------------------------ relay
    def relay_new_key(self, r: dict) -> dict:
        """Steps on the new machine and where the operator seed lives, before the plan is rewritten."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        i = r["index"]
        got = self.st.get(f"relay{i}_key")
        if not got:
            _, out = F.rsh(ctx, host, f"""
VOL="$WORK/volumes/relay-{i}"
if [ -e "$VOL" ] && [ -n "$(ls -A "$VOL" 2>/dev/null)" ] && [ ! -f "$VOL/.made-by-replace-host" ]; then
  echo "the volume $VOL is not empty and was not made by this command (a copy of the lost relay's volume?)"; exit 1
fi
mkdir -p "$VOL"; touch "$VOL/.made-by-replace-host"
"$PY" ops/launch/fine3/fleet_ops.py relay init --volume "$VOL"
""", timeout=120, user="mesh-relay")
            got = _doc(out)
            self.st.put(f"relay{i}_key", got)
        F.say(f"RELAY_KEY relay={i} host={host} NEW key made on its host relay_id={got['relay_id'][:16]}")
        cer = plan["ceremony"]
        cd = f"{plan['paths']['var']}/mobility/relay-{i}-{got['relay_id'][:16]}"
        if not self.st.get(f"relay{i}_certified"):
            addrs = " ".join(f"--address {x}" for x in dict.fromkeys([r["public_ip"], r["private_ip"], r["trusted_ip"]]))
            seed = self.a.operator_seed_file or "$WORK/keys/operator.seed"
            body = (f"\"$PY\" -m ops.launch.fine3.fleet.mobility relay-certify --work \"$WORK\" --node-pubkey-hex {got['node_pubkey_hex']} "
                    f"--operator-seed-file {seed} --serial {int(time.time())} --valid-days {ROLE_CERT_DAYS} {addrs} --out-dir {shlex.quote(cd)} "
                    f"--install-relay-index {i}\n")
            self.operator_step(f"relay{i}_certify", body, done=f"test -f {shlex.quote(cd)}/relay-role-cert.cbor")
            self.st.put(f"relay{i}_certified", {"dir": cd})
            F.say(f"RELAY_CERTIFIED relay={i} role certificate and a TLS certificate for {r['public_ip']} and {r['trusted_ip']} "
                  f"made on {cer}; they take the lost relay's place in the ceremony tree")
        return {**got, "cert_dir": cd}

    def relay_bring(self, r: dict, key: dict) -> None:
        """Record, retirement of the lost record, start, admission."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        i, cer, cd = r["index"], plan["ceremony"], key["cert_dir"]
        vol = f"{plan['paths']['work']}/volumes/relay-{i}"
        unit = PL.unit_name(plan, f"relay:{i}")
        if self.st.get(f"relay{i}_admitted"):
            F.start_phase(ctx, "relays", only_host=host)
            return
        # the lost relay's record: retired by the operator (the host is gone and cannot sign its own leave)
        if not self.st.get(f"relay{i}_retired"):
            lost_dir = f"{plan['paths']['var']}/mobility/lost-relay-{i}"
            _, out = F.rsh(ctx, cer, f"\"$PY\" -m ops.launch.fine3.fleet.mobility lost-relay --work \"$WORK\" "
                                     f"--endpoint {r['public_ip']}:{r['backbone_port']} --out-dir {shlex.quote(lost_dir)}", timeout=120)
            lost = _doc(out, "LOST_RELAY ")
            _, out = F.rsh(ctx, cer, ops_preamble(plan) + "$F status $S\n", timeout=120)
            now = next((x["status"] for x in (_doc(out).get("relays") or []) if x.get("relay_id") == lost["relay_id"]), "absent")
            if now != "active":
                # "gone": retired by an earlier run of this command or by the operator. "draining": a retirement that
                # stopped between its two commits; the record is out of the signed relay set and no validator signs
                # for a record that is not active, so nothing finishes it: the replacement goes on either way.
                self.st.put(f"relay{i}_retired", {"relay_id": lost["relay_id"], "found": now})
                F.say(f"RELAY_RETIRED relay={i} the lost relay's record {lost['relay_id'][:16]} is already '{now}' (not in the signed relay set)"
                      + ("; it stays 'draining': the tree has no step that finishes a retirement that stopped half way" if now == "draining" else ""))
        if not self.st.get(f"relay{i}_retired"):
            body = (f"$F relay retire $S {quorum_args(plan, host)} --relay-id {lost['relay_id']} --operator-seed-file "
                    f"{self.a.operator_seed_file or '$WORK/keys/operator.seed'} --certificate {lost['role_cert']} "
                    f"--certificate {lost['operator_cert']}\n")
            out = self.operator_step(f"relay{i}_retire", body, done=(
                ops_preamble(plan) + f"$F status $S | \"$PY\" -c 'import json,sys; d=json.load(sys.stdin); "
                f"sys.exit(0 if any(r[\"relay_id\"]==\"{lost['relay_id']}\" and r[\"status\"]==\"gone\" for r in d[\"relays\"]) else 1)'"))
            if out.strip():       # run by the kit: the retirement must have committed (run by the operator: `done` saw it)
                ret = (_doc(out).get("retirement") or {}) if "{" in out else {}
                if not ret.get("ok"):
                    raise F.Gate(f"relay retire: the retirement of the lost relay's record did not commit: {out.strip()[-600:]}")
            self.st.put(f"relay{i}_retired", {"relay_id": lost["relay_id"], "out": out[-600:]})
            F.say(f"RELAY_RETIRED relay={i} the lost relay's record {lost['relay_id'][:16]} is retired by the operator's revocation")
        # on the new machine: the two certificates, then the peer record signed by the relay's own key (valid ten
        # minutes: the relay is started and admitted at once)
        for name in ("relay-role-cert.cbor", "operator-cert.cbor"):
            self.copy(cer, f"{cd}/{name}", host, f"{vol}/{name}", user="mesh-relay")
        _, out = F.rsh(ctx, host, f"""
"$PY" ops/launch/fine3/fleet_ops.py relay record --run-dir "$WORK/run" --volume {shlex.quote(vol)} \\
  --role-cert {shlex.quote(vol)}/relay-role-cert.cbor --operator-cert {shlex.quote(vol)}/operator-cert.cbor \\
  --address {r['public_ip']} --bulk-port {r['backbone_port']} --discovery-port {r['discovery_port']} --region {r['region']} \\
  --peer-seq {int(self.st.get(f'relay{i}_peer_seq') or 1)}
""", timeout=120, user="mesh-relay")
        rec = _doc(out)
        F.say(f"RELAY_RECORD relay={i} runtime relay record written on {host} endpoint={rec['endpoint']} peer_seq={rec['peer_seq']}")
        # the root-signed list of bootstrap relays lives ten minutes; a relay's sidecar starts with copies a quorum of
        # the sealed validators signed within the last hour: signed again now and placed on every relay host, the new
        # machine included
        if getattr(F, "source_reissues", None) is not None:
            n = F.source_reissues(ctx)
            if n < int(plan["validator_quorum"] or 1):
                F.say(f"SOURCE_REISSUES_TOO_FEW relay={i}: {n} sealed validators signed, the relay's sidecar needs "
                      f"{plan['validator_quorum']}: it will wait")
        F.ctl(ctx, host, "restart" if F.ctl(ctx, host, "is-active", unit, check=False)[0] == 0 else "start", unit)
        F.say(f"STARTED {host} {unit} (a relay key made during the run: the launcher's relay command with the runtime relay record in its volume)")
        bind = r["private_ip"]
        try:
            self._relay_listens(r, unit, bind)
        except SystemExit:
            # a relay that does not come up is certified again at the next run of this command (a certificate the
            # relay refuses is the one thing here that a second try with the same files cannot mend)
            self.st.put(f"relay{i}_certified", None)
            raise
        cand = f"{plan['paths']['var']}/mobility/relay-{i}-candidate.cbor"
        self.copy(host, f"{vol}/candidate.cbor", cer, cand)
        self._relay_admit(r, key, unit, cand)

    def _relay_listens(self, r: dict, unit: str, bind: str) -> None:
        F, ctx, host, plan, i = self.F, self.ctx, self.host, self.plan, r["index"]
        F.wait_gate(ctx, host, f"relay {i} (new key) listens", f"""
{F._unit_active(plan, unit)}
"$PY" -c 'import socket
socket.create_connection(("{bind}", {r['backbone_port']}), 3).close()
print("relay port {r['backbone_port']} open on {bind}")'""", timeout_s=LISTEN_WAIT_S)
        # (only the relay's own port: its sidecar's port opens after a head names the relay, that is after the admission)

    def _relay_admit(self, r: dict, key: dict, unit: str, cand: str) -> None:
        F, ctx, host, plan, i, cer = self.F, self.ctx, self.host, self.plan, r["index"], self.plan["ceremony"]
        body = f"$F relay admit $S {quorum_args(plan, host)} --candidate {shlex.quote(cand)}"
        dl = time.monotonic() + 240
        while True:
            rc, out = F.rsh(ctx, cer, ops_preamble(plan) + body + " --dry-run\n", check=False, timeout=120)
            d = _doc(out) if "{" in out else {"refusals": [out.strip()[-300:]]}
            if rc == 0 and not d.get("refusals"):
                break
            if time.monotonic() > dl:
                raise F.Gate(f"relay admit --dry-run still refuses after 240 s: {d.get('refusals')}")
            time.sleep(5)
        _, out = F.rsh(ctx, cer, ops_preamble(plan) + body + "\n", timeout=180)
        adm = _doc(out).get("admission") or {}
        if not adm.get("ok"):
            raise F.Gate(f"relay admit: the admission did not commit: {json.dumps(adm, default=str)[:600]}")
        self.st.put(f"relay{i}_admitted", {"relay_id": key["relay_id"], "admission": json.loads(json.dumps(adm, default=str))})
        F.say(f"RELAY_ADMITTED relay={i} relay_id={key['relay_id'][:16]} by the validators' votes (the validators probed it)")
        F._log_gate(ctx, host, unit, "RELAY_READY index=", f"relay {i} (new key)", 300)
        F.say(f"RELAY_SEAT relay={i} serves the trunk seat {r['public_ip']}:{r['backbone_port']} by its address "
              "(this run seals no seats by key: no seat step)")

    # ------------------------------------------------------------------ the lost machine's certificates
    def revoke_old_certs(self) -> None:
        """A tree with a certificate per host and a revocation list (fleet/hostcerts.py): every certificate of the run
        CA whose key the LOST machine held is named in the list BEFORE any new certificate takes its path (the relay's
        new TLS files replace the lost relay's in the ceremony tree), and the list is carried to the hosts that
        answer: the lost machine's client, relay, home, validator and replica certificates stop opening the control
        store. Not listed: its control store member's own certificate (the member that returns under its name uses
        the same pair). The step needs the run CA's key: an operator step. A tree without the list: nothing to do."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        if self.st.get("old_certs_revoked") or not hasattr(F, "_work_map"):
            return
        from ops.launch.fine3.fleet import hostcerts as HC  # noqa: PLC0415
        from ops.launch.fine3.fleet import keyaudit as KA  # noqa: PLC0415

        m = F._work_map(ctx)
        if not m.get("per_host") or HC.CRL not in (m.get("files") or []):
            self.st.put("old_certs_revoked", {"list": False})
            return
        w = plan["paths"]["work"]
        certs = [c for c in KA.certs_of_host(m, host) if not c.startswith((HC.CC_DIR + "/", "pki/etcd_voters/"))]
        mark = f"{plan['paths']['var']}/mobility/old-certs-revoked-{host}"
        body = ("\"$PY\" -m ops.launch.fine3.fleet.hostcerts revoke --work-dir \"$WORK\" --host " + shlex.quote(host)
                + "".join(f" --cert {shlex.quote(w + '/' + c)}" for c in certs)
                + f"\nmkdir -p {shlex.quote(str(Path(mark).parent))}; touch {shlex.quote(mark)}\n")
        self.operator_step("revoke_old_certs", body, done=f"test -f {shlex.quote(mark)}")
        living = [h for h in plan["hosts"] if h != host and F.rsh(ctx, h, "true", check=False, pre=False, timeout=20)[0] == 0]
        F.distribute(ctx, living, no_bulk=True)
        self.st.put("old_certs_revoked", {"list": True, "certs": certs, "carried_to": living})
        F.say(f"OLD_CERTS_REVOKED {host}: its control store client certificate and {len(certs)} other certificate(s) of the run CA "
              f"whose keys the lost machine held are in the run's revocation list, carried to {living}; NOT listed: its control "
              "store member's own certificate (the member that returns uses the same pair)")

    # ------------------------------------------------------------------ the host's own certificates
    def host_certs(self) -> None:
        """A ceremony tree with a certificate per host (fleet/hostcerts.py): the new machine gets a NEW control store
        client pair, and a new corpus replica pair when it serves the corpus, issued on the ceremony host (the run's
        CA key is there) before `distribute` reaches it. The lost machine's pairs are not handed out again. A tree
        made without per-host certificates: nothing to do (its hosts share one client key)."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        if self.st.get("host_certs"):
            return
        h = plan["hosts"][host]
        addrs = ",".join(dict.fromkeys(x for x in (h.get("public_addr"), h.get("private_addr")) if x))
        replica = any(d["host"] == host and d["kind"] == "replica" for d in plan["dist"])
        rc, out = F.rsh(ctx, plan["ceremony"], f"""
if [ -d "$WORK/pki/control_client/hosts" ] || [ -d "$WORK/tls/hosts" ]; then
  "$PY" -m ops.launch.fine3.fleet.hostcerts issue --work-dir "$WORK" --host {shlex.quote(host)} --addresses {shlex.quote(addrs)}{' --corpus replica' if replica else ''} --replace
else
  echo HOST_CERTS_SHARED
fi
""", timeout=120)
        if "HOST_CERTS_ISSUED" in out:
            got = _doc(out, "HOST_CERTS_ISSUED ")
            self.st.put("host_certs", {k: v.get("cert_sha256_hex", "")[:16] for k, v in got.items()})
            F.say(f"HOST_CERTS {host} NEW pairs issued on {plan['ceremony']} for the new machine: {sorted(got)} (the lost machine's "
                  "are not handed out again; a tree with the run's revocation list has named them there)")
        else:
            self.st.put("host_certs", {"shared": True})

    def home_certs(self) -> None:
        """A trunk home returns with its sealed signing key (the ceremony holds it) and a NEW TLS pair: the lost
        machine held the old one, it is what the home shows the control store, and once it is in the run's
        revocation list the store refuses it (rehearsal r4: the returning home was locked out by the list)."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        homes = [h for h in plan["homes"] if h["host"] == host]
        if not homes or self.st.get("home_certs"):
            return
        hh = plan["hosts"][host]
        addrs = ",".join(dict.fromkeys(x for x in (hh.get("public_addr"), hh.get("private_addr")) if x))
        args = " ".join(f"--home {int(h['home_index'])}={addrs}" for h in homes)
        _, out = F.rsh(ctx, plan["ceremony"], f"\"$PY\" -m ops.launch.fine3.fleet.mobility home-certs --work \"$WORK\" {args}", timeout=120)
        self.st.put("home_certs", {"homes": [int(h["home_index"]) for h in homes]})
        F.say(f"HOME_CERTS {host} homes={[int(h['home_index']) for h in homes]} NEW TLS pairs issued on {plan['ceremony']} "
              "(the homes' sealed signing keys stay; the lost machine's TLS pairs are kept there as *.lost and never copied)")

    # ------------------------------------------------------------------ control store member
    def voter_bring(self, v: dict) -> None:
        """The lost member of the control store, replaced at its own address under the same voter identity: the
        operator's prepare step, the unit on the new machine joining the existing store, the operator's promote step."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        unit = PL.unit_name(plan, f"voter:{v['index']}")
        name = f"voter{v['index']}"
        if self.st.get(f"{name}_promoted"):
            if F.ctl(ctx, host, "is-active", unit, check=False)[0] != 0:
                F.ctl(ctx, host, "start", unit)
            F.gate_store(ctx, hosts=[host], need_all=False)
            return
        seed = self.a.operator_seed_file or "$WORK/keys/operator.seed"
        common = (f"--operator-seed-file {seed} --voter-peer-hex \"$VOTER\" --old-peer-url {v['peer_url']} --new-peer-url {v['peer_url']} "
                  f"--new-client-url {v['client_url']} --new-name {v['name']}")
        # the voter identity this member stands for (by its peer URL, from the ceremony's voters file); the store is
        # asked on the members that are left
        eps = ",".join(x["client_url"] for x in plan["voters"] if x["host"] != host)
        pre = (f"S=\"--run-dir $WORK/run --etcd-endpoints {eps} --etcd-cluster-id $CID\"\n"
               + "VOTER=$(\"$PY\" -m ops.launch.fine3.fleet.mobility control-relays --work \"$WORK\" | \"$PY\" -c 'import json,sys\n"
                 "d=json.loads(sys.stdin.read().split(\"CONTROL_RELAYS \",1)[1])\n"
                 f"print(next(c[\"relay_id\"] for c in d if \"{v['peer_url']}\" in c[\"store_member_peer_urls\"]))')\n")
        show = (f"\"$PY\" -m mesh.control.voter_urls show --run-dir \"$WORK/run\" --etcd-endpoints {eps} --etcd-cluster-id \"$CID\" | "
                "\"$PY\" -c 'import json,sys\nd=json.loads(sys.stdin.read())\n"
                f"m=[x for x in d[\"members\"] if \"{v['peer_url']}\" in x[\"peer_urls\"]]\n"
                "print(\"MEMBER \" + json.dumps({\"n\": len(d[\"members\"]), \"at\": m}))\n")
        if not self.st.get(f"{name}_prepared"):
            done = ops_preamble(plan) + show + "sys.exit(0 if len(m) == 1 and m[0][\"learner\"] else 1)'"
            out = self.operator_step(f"{name}_prepare", pre + f"$F voter replace $S --phase prepare {common}\n",
                                     done=done, timeout=240)
            self.st.put(f"{name}_prepared", {"out": out[-600:]})
            F.say(f"VOTER_PREPARED {host} member={v['name']} the lost member is out of the store's member list and a learner member "
                  f"is added at {v['peer_url']} (the operator's signed address record names it)")
        if not self.st.get(f"{name}_started"):
            vdir = f"{plan['paths']['state']}/voter"
            F.rsh(ctx, host, f"""
D={shlex.quote(vdir)}
if [ -d "$D/etcd/{v['name']}" ] && [ -n "$(ls -A "$D/etcd/{v['name']}" 2>/dev/null)" ] && [ ! -f "$D/JOIN_EXISTING" ]; then
  echo "the data directory $D/etcd/{v['name']} is not empty and this command did not make it (a copy of the lost member's data?)"; exit 1
fi
mkdir -p "$D"; touch "$D/JOIN_EXISTING"
""", pre=False, user="mesh-voter")
            F.ctl(ctx, host, "restart" if F.ctl(ctx, host, "is-active", unit, check=False)[0] == 0 else "start", unit)
            self.st.put(f"{name}_started", True)
            F.say(f"STARTED {host} {unit} (an empty data directory, joining the existing store)")
        done = ops_preamble(plan) + show + "sys.exit(0 if len(m) == 1 and not m[0][\"learner\"] and m[0][\"name\"] else 1)'"
        dl = time.monotonic() + 300
        while True:
            try:
                out = self.operator_step(f"{name}_promote", pre + f"$F voter replace $S --phase promote {common}\n",
                                         done=done, timeout=240)
                break
            except SystemExit:
                # run by the kit: the new member has not caught up yet, or its unit is still starting
                if time.monotonic() > dl:
                    raise
                time.sleep(5)
        _, got = F.rsh(ctx, plan["ceremony"], ops_preamble(plan) + show + "'", timeout=120)
        self.st.put(f"{name}_promoted", {"out": out[-600:], "members": _doc(got, "MEMBER ")})
        F.gate_store(ctx, hosts=[host], need_all=False)
        F.say(f"VOTER_REPLACED {host} member={v['name']} is a full member of the control store again under the same voter "
              f"identity: {json.dumps(_doc(got, 'MEMBER '), sort_keys=True)}")

    # ------------------------------------------------------------------ validator
    def rotate_validator(self, v: dict) -> str:
        """A new validator key on the new machine, rotated in by the operator's step. Returns the new id."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        done = self.st.get("validator_rotated")
        if done:
            return done["new_id"]
        used = [int(x["id"][-2:]) for x in plan["validators"]]
        new_id = (self.st.get("validator_new") or {}).get("id") or f"val-{max(used) + 1:02d}"
        vd = f"$KEYS/validator/{new_id}"
        _, out = F.rsh(ctx, host, f"""
if [ ! -f "{vd}/{new_id}.pub.json" ]; then
  mkdir -p "{vd}"; chmod 700 "{vd}"
  "$PY" -u ops/launch/fine3/launch_common.py init-validator --validator-id {new_id} --validator-dir "{vd}" > /dev/null
fi
echo PUBJSON $(base64 -w0 "{vd}/{new_id}.pub.json")
""", timeout=120, user="mesh-validator")
        raw = base64.b64decode(re.search(r"PUBJSON (\S+)", out).group(1))
        (ctx.plan_dir / "pubkeys").mkdir(exist_ok=True)
        (ctx.plan_dir / "pubkeys" / f"{new_id}.pub.json").write_bytes(raw)
        self.st.put("validator_new", {"id": new_id})
        F.say(f"KEY validator {new_id} host={host} NEW key made on its host (it replaces {v['id']}, whose key was lost with the machine)")
        cer = plan["ceremony"]
        pj = f"{plan['paths']['etc']}/ceremony/pubkeys/{new_id}.pub.json"
        F.rsh(ctx, cer, f"mkdir -p {shlex.quote(str(Path(pj).parent))}; echo {base64.b64encode(raw).decode()} | base64 -d > {shlex.quote(pj)}",
              root=True, pre=False)
        urls = " ".join(f"--validator-url {x['signer_url']}" for x in plan["validators"] if x["host"] != host)
        seed = self.a.rotation_seed_file
        if not seed:
            raise SystemExit("--rotation-seed-file: where the run's operator key (operator_keys.halt_resume_operator_pub) is, on "
                             "the machine that runs the rotation step")
        step = (f"\"$PY\" -u ops/launch/fine3/launch_common.py validator-rotate --work-dir \"$WORK\" --root-pub \"$PIN\" "
                f"--remove {v['id']} --add-pubkey-json {shlex.quote(pj)} {urls}")
        check = (f"\"$PY\" -u ops/launch/fine3/launch_common.py validator-set --work-dir \"$WORK\" --root-pub \"$PIN\" "
                 f"--json-out \"$VAR/mobility/validator_set.json\" > /dev/null && grep -q '\"{new_id}\"' \"$VAR/mobility/validator_set.json\"")
        out = self.operator_step("validator_rotate", f"mkdir -p \"$VAR/mobility\"\n{step} --operator-seed-file {seed}\n", done=check, timeout=240)
        if self.sealed.get("head_signer_replacement"):
            priv = plan["hosts"][host]["private_addr"] or plan["hosts"][host]["public_addr"]
            vc_step = f"\"$PY\" -m ops.launch.fine3.fleet.mobility validator-certs --work \"$WORK\" --validator {shlex.quote(new_id)}={shlex.quote(priv)}\n"
            self.operator_step(f"validator_cert_{new_id}", vc_step, done=f"test -f \"$WORK/pki/validators/{new_id}.crt\"", timeout=120)
        _, got = F.rsh(ctx, cer, f"mkdir -p \"$VAR/mobility\"\n{check} && cat \"$VAR/mobility/validator_set.json\"", timeout=120)
        vs = _doc(got)
        self.st.put("validator_rotated", {"old_id": v["id"], "new_id": new_id, "set": vs, "out": out[-500:]})
        F.say(f"VALIDATOR_ROTATED out={v['id']} in={new_id} ordered_by=operator_key set_sequence={vs.get('seq')} "
              f"validators={sorted(vs.get('validators') or [])}")
        return new_id

    # ------------------------------------------------------------------ new head signer order (Item 3)
    def head_signer_bring(self, r: dict, key_info: dict, replace_peer_hex: str) -> None:
        """Order the newly admitted replacement relay as a NEW head signer (dedicated operator key
        TOGETHER WITH validators' quorum, never root), verify its committed order in etcd, then
        deliver ``control.key`` and restart the relay so head-signer count is restored."""
        F, ctx, host, plan = self.F, self.ctx, self.host, self.plan
        i = r["index"]
        if self.st.get(f"head_signer_{i}_done"):
            return
        cer = plan["ceremony"]
        role_seed = self.a.operator_seed_file or "$WORK/keys/operator.seed"
        op_seed = getattr(self.a, "halt_resume_seed_file", "") or getattr(self.a, "rotation_seed_file", "") or ""
        if not op_seed:
            raise F.Gate("head_signer_bring requires dedicated operator seed (--rotation-seed-file / halt-resume-operator.seed)")
        eps = ",".join(plan["sealed"]["etcd_endpoints"])
        urls = " ".join(f"--validator-url {x['signer_url']}" for x in plan["validators"] if x["host"] != host)
        step = (
            f"\"$PY\" -m ops.launch.fine3.fleet.head_signer order --work \"$WORK\" --root-pub \"$PIN\" "
            f"--etcd-endpoints {shlex.quote(eps)} --add-pubkey-hex {shlex.quote(key_info['node_pubkey_hex'])} "
            f"--replace-peer-hex {shlex.quote(replace_peer_hex)} "
            f"--role-issuer-seed-file {shlex.quote(role_seed)} --operator-seed-file {shlex.quote(op_seed)} {urls}\n"
        )
        out = self.operator_step(f"head_signer_{i}_order", step, timeout=240)
        doc = _doc(out, "HEAD_SIGNER_ORDERED ")
        F.say(f"HEAD_SIGNER_ORDERED {host} relay={i} seq={doc.get('seq')} signed_by={doc.get('signed_validators')}")
        # ONLY AFTER verified committed operator+validator-quorum order: install control.key on replacement host
        _, b64_out = F.rsh(ctx, cer, "echo B64 $(base64 -w0 \"$WORK/keys/control-service.seed\")", timeout=60)
        b64 = re.search(r"B64 (\S+)", b64_out).group(1)
        dst = f"{plan['paths']['work']}/volumes/relay-{i}/control.key"
        F.rsh(ctx, host, f"echo {b64} | base64 -d > {shlex.quote(dst)}.tmp && chmod 600 {shlex.quote(dst)}.tmp && mv {shlex.quote(dst)}.tmp {shlex.quote(dst)}",
              pre=False, user="mesh-relay")
        self.rewrite_plan(lambda inv: inv.setdefault("relays_replaced", {}).setdefault(str(i), {}).update({"head_signer_ordered": True}))
        unit = PL.unit_name(plan, f"relay:{i}")
        F.ctl(ctx, host, "restart", unit)
        F.gate_phase(ctx, "relays", only_host=host, timeout_scale=0.6)
        self.st.put(f"head_signer_{i}_done", doc)
        F.say(f"HEAD_SIGNER_ACTIVE {host} relay={i} control.key provisioned and relay restarted as active head signer")

    # ------------------------------------------------------------------ the whole replacement
    def run(self) -> int:
        from ops.launch.fine3.fleet.bootstrap import bootstrap_host

        F, ctx, a, host = self.F, self.ctx, self.a, self.host
        plan = ctx.plan
        bad = refusals(plan, host, new_addresses=bool(a.new_private_addr or a.new_public_addr), sealed=self.sealed)
        for b in bad:
            F.say(b)
        if bad:
            F.say(f"REPLACE_REFUSED host={host} refusals={len(bad)}")
            return 1
        mine = [r for r in plan["relays"] if r["host"] == host]
        voter_relays: set[int] = set()
        if mine:
            cer = plan["ceremony"]
            for r in mine:
                if r.get("runtime"):
                    continue
                _, out = F.rsh(ctx, cer, f"\"$PY\" -m ops.launch.fine3.fleet.mobility lost-relay --work \"$WORK\" --endpoint "
                                         f"{r['public_ip']}:{r['backbone_port']} --out-dir \"$VAR/mobility/lost-relay-{r['index']}\"", timeout=120)
                if _doc(out, "LOST_RELAY ").get("is_voter"):
                    voter_relays.add(r["index"])
        control_left = None
        if voter_relays:
            _, out = F.rsh(ctx, plan["ceremony"], "\"$PY\" -m ops.launch.fine3.fleet.mobility control-relays --work \"$WORK\"", timeout=120)
            crs = json.loads(out[out.index("CONTROL_RELAYS ") + 15:].splitlines()[0])
            by_ep = {f"{r['public_ip']}:{r['backbone_port']}": r for r in plan["relays"]}
            # a control relay counts while the plan still runs the ceremony's key OR a verified head-signer-ordered replacement
            hs_sealed = bool(self.sealed.get("head_signer_replacement"))
            left = []
            for c in crs:
                r = next((by_ep[e] for e in c.get("endpoints") or [] if e in by_ep), None)
                if r is not None and r["host"] != host and (not r.get("runtime") or (hs_sealed and r.get("head_signer_ordered"))):
                    left.append(c)
            control_left = len(left)
            self.control = {"all": crs, "left": left}
        self._voter_relays = set(voter_relays)
        skip = not_restorable(plan, host, sealed=self.sealed, a=a, voter_relays=voter_relays, control_left=control_left)
        for k, why in sorted(skip.items()):
            F.say(f"NOT_RESTORED {host} {k}: {why}")
        if voter_relays and "relay" not in skip:
            F.say(f"CONTROL_RELAY_REPLACED_AS_ORDINARY {host} relays={sorted(voter_relays)}: the lost relay held the control "
                  "service key and its node key is a voter identity. The new key gets NO control service key and is no voter "
                  f"identity; heads are signed by the {control_left} control relay(s) that remain"
                  + ("" if control_left != 1 else " (ONE: the loss of that host ends head publication for the run)")
                  + "; the voter identity stays in every head and stands for the replaced store member")
        val = next((v for v in plan["validators"] if v["host"] == host), None)
        rotate = bool(val and self.sealed.get("validator_rotation") and not a.restored_keys and getattr(a, "rotate_validator", False))
        new_keys = [r for r in mine if "relay" not in skip]
        if a.dry_run:
            F.say(f"REPLACE_DRY_RUN host={host} roles={plan['hosts'][host]['roles']} path=same-addresses new_ssh={a.new_ssh} "
                  f"relays_by_new_key={[r['index'] for r in new_keys]} control_relays_as_ordinary={sorted(voter_relays & {r['index'] for r in new_keys})} "
                  f"store_members_replaced={[v['name'] for v in plan['voters'] if v['host'] == host and 'voter' not in skip]} "
                  f"validator_rotation={rotate} not_restored={sorted(skip)}")
            return 0
        if not a.new_ssh:
            raise SystemExit("--new-ssh: how the new machine is reached")
        try:
            return self._run(plan, mine, new_keys, val, rotate, skip, bootstrap_host)
        except Waits as w:
            F.say(f"REPLACE_WAITS host={host} step={w}: run the printed line where the key lives, then run this command again")
            return WAIT_EXIT

    def _run(self, plan, mine, new_keys, val, rotate, skip, bootstrap_host) -> int:
        F, ctx, a, host = self.F, self.ctx, self.a, self.host
        old_units = {u["unit"] for u in F.units_of(plan, host)}       # of the plan as it was when the command began

        def new_ssh(inv):
            for h in inv["hosts"]:
                if h["name"] == host:
                    h["ssh"] = a.new_ssh
        self.rewrite_plan(new_ssh)
        plan = ctx.plan
        F.say(f"REPLACE {host}: path=same-addresses (the addresses were attached to a new machine); new ssh {a.new_ssh}")
        rel, rd = F._release(ctx, a)
        rep = bootstrap_host(plan, host, rel, rd, ctx.T(host))
        if rep.get("refusals"):
            raise F.Gate(f"bootstrap of the new machine refused: {rep['refusals']}")
        env = (plan.get("python") or {}).get("host_env") or {}
        if env:
            ctx.T(host).put_bytes("".join(f"{k}={v}\n" for k, v in sorted(env.items())).encode(), plan["paths"]["host_env"])
        F.ensure_supervisor(ctx, host)
        F.say(f"REPLACE {host}: bootstrapped changed={len(rep.get('changed') or [])}")
        if getattr(a, "rebuild_release", False):
            # a release built again for this replacement: the operator's steps run from it on the ceremony host
            self.apply_plan([plan["ceremony"]])
        _, out = F.rsh(ctx, plan["ceremony"], "sha256sum \"$PIN\" | cut -d' ' -f1")
        F.pin(ctx, out.strip().splitlines()[-1], [host])
        self.revoke_old_certs()
        keys = {r["index"]: self.relay_new_key(r) for r in new_keys}
        new_id = self.rotate_validator(val) if rotate else ""

        def change(inv):
            if keys:
                # the new key's sidecar takes another port than the relay it replaces (SIDECAR_PORT_STEP above)
                ports = {r["index"]: int(r["discovery_port"]) + SIDECAR_PORT_STEP for r in mine}
                inv.setdefault("relays_replaced", {}).update(
                    {str(i): {"relay_id": k["relay_id"], "discovery_port": ports[i]} for i, k in keys.items()})
            if new_id:
                for h in inv["hosts"]:
                    if h["name"] == host:
                        h["validator_id"], h["validator_rotated_in"] = new_id, True
        if keys or new_id:
            self.rewrite_plan(change)
            plan = ctx.plan
            # what the machine holds and the plan does not: units of the plan as it was when the command began, and
            # unit files an earlier run of this command left (a unit of the plan before it was rewritten)
            _, ls = F.rsh(ctx, host, f"ls {shlex.quote(plan['paths']['units'])} 2>/dev/null || true", pre=False, check=False)
            on_disk = {x.strip() for x in ls.split() if x.strip().startswith(f"mesh-{plan['run_name']}-") and x.strip().endswith(".service")}
            keep = {u["unit"] for u in F.units_of(plan, host)} | {f"mesh-{plan['run_name']}-firewall.service"}
            gone = sorted((old_units | on_disk) - keep)
            if gone:    # units of the lost validator id (written by the bootstrap of the new machine from the old plan), or of
                        # an earlier run of this command: ended, then their files removed
                for u in gone:
                    F.ctl(ctx, host, "stop", u, check=False)
                F.rsh(ctx, host, "rm -f " + " ".join(shlex.quote(f"{plan['paths']['units']}/{u}") for u in gone), root=True, pre=False)
            living = [h for h in plan["hosts"] if h == host or F.rsh(ctx, h, "true", check=False, pre=False, timeout=20)[0] == 0]
            self.apply_plan(living)
            F.say(f"PLAN_REWRITTEN hosts_applied={living} relays_replaced={[r['index'] for r in plan['relays'] if r.get('runtime')]} "
                  f"validators={[v['id'] for v in plan['validators']]}")
        if any(o["host"] == host for o in plan["owners"]):
            F.say("REPLACE: the owner host of this machine gets a NEW key; the validators' allowed lists are rewritten and the "
                  "assigners restarted")
            F._owner_rekey(ctx, host)
        self.host_certs()
        self.home_certs()
        F.distribute(ctx, [host])
        skip_kinds = tuple(k for k in skip if k not in SEALED_SET_ONLY or not new_id)
        failed: dict[str, str] = {}
        for phase in F.UP_PHASES:
            units = [u for u in F.units_of(plan, host, phase) if u["kind"] not in skip_kinds]
            if not units:
                continue
            if phase == "homes" and "relay" in failed:
                # a home leases its fragments from the relay of its own host: without it the home would wait for ever
                for u in units:
                    failed[u["kind"]] = "its relay is not back"
                F.say(f"FAILED_TO_RESTORE {host} phase={phase} units={[u['instance'] for u in units]}: not started, the relay of this host is not back")
                continue
            try:
                if phase == "store" and any(u["kind"] == "voter" for u in units):
                    for v in [x for x in plan["voters"] if x["host"] == host]:
                        self.voter_bring(v)
                    continue
                if phase == "relays" and keys:
                    for r in [x for x in plan["relays"] if x["host"] == host]:
                        self.relay_bring(r, keys[r["index"]])
                        if self.sealed.get("head_signer_replacement") and r["index"] in getattr(self, "_voter_relays", set()):
                            lost_doc = next(
                                (c for c in (getattr(self, "control", {}) or {}).get("all", ())
                                 if f"{r['public_ip']}:{r['backbone_port']}" in (c.get("endpoints") or ())),
                                None,
                            )
                            rep_peer = str((lost_doc or {}).get("relay_id") or "")
                            if rep_peer:
                                self.head_signer_bring(r, keys[r["index"]], rep_peer)
                    continue
                F.start_phase(ctx, phase, only_host=host, skip_kinds=skip_kinds)
                F.gate_phase(ctx, phase, only_host=host, skip_kinds=skip_kinds, timeout_scale=0.6)
                if phase == "validators" and new_id:
                    for g in plan["gateways"]:
                        F.ctl(ctx, g["host"], "restart", PL.unit_name(plan, "admission-coordinator"))
                        F.say(f"RESTARTED {g['host']} admission-coordinator (it is given the new list of signers: "
                              f"{[v['id'] for v in plan['validators']]})")
                        F.gate_phase(ctx, "gateway", only_host=g["host"])
            except Waits:
                raise
            except SystemExit:
                tail = F.unit_log(ctx, host, units[0]["unit"], 3).strip().splitlines()
                for u in units:
                    failed[u["kind"]] = (tail[-1][:300] if tail else "its gate did not pass")
                F.say(f"FAILED_TO_RESTORE {host} phase={phase} units={[u['instance'] for u in units]}: {failed[units[0]['kind']]}")
        restored = sorted({u["kind"] for u in F.units_of(plan, host)} - set(skip_kinds) - set(failed))
        left = sorted(k for k in skip if k in skip_kinds or not any(u["kind"] == k for u in F.units_of(plan, host)))
        F.say(f"REPLACE_DONE host={host} restored={restored} relays_by_new_key={sorted(keys)} "
              f"validator_rotated_in={new_id or None} not_restored={left} failed_to_restore={sorted(failed)}")
        F.status(ctx)
        hard = [k for k in left if k not in SEALED_SET_ONLY]
        return 4 if failed else (3 if hard else 0)
