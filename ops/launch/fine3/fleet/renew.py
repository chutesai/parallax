#!/usr/bin/env python3
"""`fleetctl renew`: what expires in a running fleet, where, when, who can renew it, and the renewal itself where
this tree offers one.

    fleetctl renew --list            every credential with an expiry, on every host (the operations lane's inventory
                                     command run there), one line a credential: what, where, expires in, who renews
    fleetctl renew bootstrap-source  the validators sign the list of bootstrap relays again (their own keys)
    fleetctl renew relay-record      a relay that is not running gets a live peer record of its own key
    fleetctl renew role-cert | operator-cert | control-service-cert | admission-asn | tls-cert | tls-ca | admission-record
                                     what the tree offers for it; where it offers nothing, exactly that, with the
                                     missing piece named, and exit 1
    fleetctl renew role-cert --stage the run OPERATOR key signs the next role certificate of every relay that is NOT a
                                     control member and the kit carries it to that relay's host; the host's own unit
                                     (`relay-renew:<index>`, inventory `relay_cert_renewal`) installs it when the one
                                     in use is due: the relay leaves and is admitted again, learners and homes are
                                     not touched (fleet/relay_renew.py). Control members: refused, by name
    fleetctl renew --timer           a timer for the OPERATOR's machine that runs `renew bootstrap-source`

Who can renew: the role itself; the validators; the run OPERATOR key (keys/operator.seed, on the ceremony host);
the ROOT key; the run CA key (ceremony host). In a production run whatever needs the operator key or the root key
is PRINTED for the operator to run where that key lives; the kit never runs it.
"""
from __future__ import annotations

import json
import shlex
import time
from concurrent.futures import ThreadPoolExecutor

ROLE, VALIDATORS, OPERATOR, ROOT, CA, LEARNER, NOBODY = (
    "the role itself", "the validators (own keys, own hosts)", "the run OPERATOR key (ceremony host)", "the ROOT key",
    "the run CA key (ceremony host)", "the learner itself", "nobody (a new run)")

# kind of the operations lane's inventory -> (the name `fleetctl renew <what>` takes, who can renew, lifetime, what the tree offers)
KINDS = {
    "peer-record": ("relay-record", ROLE, "600 s",
                    "the relay's sidecar renews it while the relay runs; before a start the relay's unit issues one with the "
                    "relay's own key (fleet/relay_record.py)"),
    "bootstrap-source": ("bootstrap-source", VALIDATORS, "the root's original: ten minutes after finalize; a validator's copy: one hour",
                         "`launch_common.py source-reissue --once` on each validator host; a relay accepts a quorum of copies"),
    "role-cert": ("role-cert", OPERATOR, "30 days at most (the protocol's cap; a replaced relay gets 7; 1 day in a proof run)",
                  "ONLY for a relay admitted during the run: `fleet_ops.py relay certify`, then `relay record` on its host. "
                  "NOTHING for a relay of the ceremony, nor for the roles control-member and head-signer"),
    "operator-cert": ("operator-cert", ROOT, "180 days at most (1 day in a proof run)", "NOTHING in this tree for a running fleet"),
    "control-service-cert": ("control-service-cert", ROOT, "180 days at most (1 day in a proof run)", "NOTHING in this tree for a running fleet"),
    "admission-asn": ("admission-asn", OPERATOR, "as the role certificates", "NOTHING in this tree"),
    "tls-leaf": ("tls-cert", CA, "365 days from prepare",
                 "no command line: `mesh.runtime.backbone.tls.issue_run_cert` is a function; the kit calls it for a replaced relay "
                 "and for a validator's relay membership service (fleet/mobility.py)"),
    "tls-ca": ("tls-ca", NOBODY, "365 days from prepare", "NOTHING: a new CA is new trust pins for every learner"),
    "admission-record": ("admission-record", LEARNER, "7 days by default, 30 at most",
                         "the learner runs its join line again with the same work directory; nothing renews it in the background"),
    "join-token": ("join-token", VALIDATORS, "30 days at most", "admitted again by the validators"),
    "join-cert": ("join-cert", ROLE, "per join", "a new join gets a new one"),
    "owner-qualification": ("owner-qualification", OPERATOR, "30 days at most", "qualify again"),
}
WHATS = sorted({v[0] for v in KINDS.values()})

NO_RENEWAL = {
    "role-cert": ("a relay of the ceremony has three role certificates (relay, control-member, head-signer) sealed in the ceremony's "
                  "relays.cbor. `fleet_ops.py relay certify` signs a NEW certificate of the role relay only, and the tree installs "
                  "one only through `relay record` of a relay admitted during the run. MISSING: a command that re-issues the three "
                  "role certificates of a ceremony relay with the operator key, and a relay that loads them without a new ceremony. "
                  "Until then a fleet ends when its relays' role certificates lapse (30 days after finalize in a production run)"),
    "operator-cert": ("MISSING: a command that re-signs the operator certificate with the root key for a running fleet. "
                      "`launch_common.py refresh-peers` re-signs the WHOLE ceremony: it needs every seed on one host and replaces the "
                      "run directory, which is a new ceremony, not a renewal"),
    "control-service-cert": ("MISSING: a command that re-signs the control service certificate with the root key for a running fleet "
                             "and relays and learners that take the new one (learners hold a copy in their trust directory). "
                             "`launch_common.py refresh-peers` re-signs the whole ceremony and is not a renewal"),
    "admission-asn": "MISSING: any command that issues run/admission-asn.cbor again; it lapses with the role certificates",
    "tls-cert": ("MISSING: a command line that re-issues a role's TLS certificate with the run CA key (the function "
                 "`mesh.runtime.backbone.tls.issue_run_cert` exists; the ceremony is its only caller for voters, homes, the control "
                 "client and the corpus servers). 365 days from prepare"),
    "tls-ca": "nothing renews the run CA: every learner pins it; a new CA is a new run. 365 days from prepare",
}

INVENTORY_PY = r'''
import json, os, subprocess, sys
argv = [sys.executable, "-m", "ops.launch.fine3.opswatch.inventory", "--work-dir", os.environ["WORK"], "--pin-dir", os.environ["PIN_DIR"],
        "--warn-days", os.environ["WARN_DAYS"], "--json"]
if os.path.isdir(os.environ["KEYS_DIR"]): argv += ["--also", os.environ["KEYS_DIR"]]
cp = subprocess.run(argv, capture_output=True, text=True, timeout=240)
at = cp.stdout.find("{")
doc = json.loads(cp.stdout[at:]) if at >= 0 else {"error": (cp.stderr or cp.stdout)[-300:]}
rows = [{k: r.get(k) for k in ("kind", "name", "path", "expires", "left_s", "state")} for r in doc.get("rows", []) if r.get("left_s") is not None]
print("INVENTORY " + json.dumps({"rows": rows, "no_expiry": sum(1 for r in doc.get("rows", []) if r.get("left_s") is None),
                                 "unreadable": doc.get("unreadable", [])[:5], "error": doc.get("error"), "exit": cp.returncode}))
'''


def _age(s: float) -> str:
    a = abs(s)
    t = f"{a / 86400:.1f} d" if a >= 2 * 86400 else (f"{a / 3600:.1f} h" if a >= 7200 else (f"{a / 60:.0f} min" if a >= 120 else f"{a:.0f} s"))
    return ("EXPIRED " + t + " ago") if s < 0 else t


def collect(F, ctx, *, warn_days: float = 7.0) -> dict:
    plan = ctx.plan
    p = plan["paths"]
    env = {"PIN_DIR": p["pin_dir"], "KEYS_DIR": p["keys"], "WARN_DAYS": f"{warn_days:g}"}

    def one(h: str) -> dict:
        try:
            rc, out = F.rsh(ctx, h, F._env_py(env, INVENTORY_PY), timeout=300, check=False, root=True)
        except Exception as exc:  # noqa: BLE001
            rc, out = 255, f"{type(exc).__name__}: {exc}"
        if "INVENTORY " not in out:
            return {"host": h, "error": out.strip()[-200:], "rows": []}
        return dict(json.loads(out[out.index("INVENTORY ") + 10:].splitlines()[0]), host=h)

    with ThreadPoolExecutor(max_workers=6) as ex:
        return {r["host"]: r for r in ex.map(one, list(plan["hosts"]))}


def table(per_host: dict, *, warn_days: float = 7.0) -> tuple[list[dict], int]:
    """One row a credential (the same document on several hosts is one row), soonest first; exit 0, 1 (one lapses
    within ``warn_days``), 2 (one has lapsed), 3 (a host could not be read)."""
    groups: dict = {}
    for h, r in sorted(per_host.items()):
        for row in r.get("rows") or []:
            if row.get("state") == "older-copy":        # the ceremony's own copy of a document a role holds a newer one of
                continue
            key = (row["kind"], row["name"], int(float(row["left_s"]) // 120))
            g = groups.setdefault(key, {"kind": row["kind"], "name": row["name"], "left_s": float(row["left_s"]), "hosts": [], "paths": []})
            g["left_s"] = min(g["left_s"], float(row["left_s"]))
            if h not in g["hosts"]:
                g["hosts"].append(h)
            g["paths"].append(f"{h}:{row['path']}")
    rows = sorted(groups.values(), key=lambda g: g["left_s"])
    code = 0
    for g in rows:
        what, who, _life, offers = KINDS.get(g["kind"], (g["kind"], "see the issuer", "", ""))
        auto = g["kind"] == "peer-record"
        g.update(what=what, who=who, offers=offers, auto=auto)
        if g["left_s"] < 0 and not auto:
            code = max(code, 2)
        elif g["left_s"] < warn_days * 86400 and not auto:
            code = max(code, 1)
    if any(r.get("error") for r in per_host.values()):
        code = max(code, 3) if code < 2 else code
    return rows, code


def render(per_host: dict, rows: list[dict], code: int) -> list[str]:
    out = [f"{'expires in':<22} {'what (fleetctl renew ...)':<26} {'who can renew it':<38} where; name"]
    for g in rows:
        out.append(f"{_age(g['left_s']):<22} {g['what']:<26} {g['who']:<38} {','.join(g['hosts'])}; {g['name'][:60]}"
                   + ("  (renewed by the running relay)" if g["auto"] else ""))
    for h, r in sorted(per_host.items()):
        if r.get("error"):
            out.append(f"NOT READ {h}: {r['error']}")
    out.append("who renews what, and what this tree offers for it:")
    for what in WHATS:
        kind = next(k for k, v in KINDS.items() if v[0] == what)
        out.append(f"  {what:<22} {KINDS[kind][1]}; lives {KINDS[kind][2]}; {KINDS[kind][3]}")
    n = sum(int(r.get("no_expiry") or 0) for r in per_host.values())
    out.append(f"RENEW_LIST credentials_with_expiry={len(rows)} keys_without_expiry={n} hosts={len(per_host)} exit={code} "
               "(1: one lapses within the warning window; 2: one has lapsed; 3: a host was not read)")
    return out


TIMER = """# For the OPERATOR's machine (the one `fleetctl` runs from), not for a fleet host. A validator's signed copy of the
# list of bootstrap relays lives one hour; the tree's `source-reissue` writes only its own host's copy, and a relay
# needs a quorum of copies from validators on OTHER hosts: nothing in the tree carries them, so the kit does, from here.
# ~/.config/systemd/user/mesh-{run}-renew.service
[Unit]
Description=mesh {run}: validators sign the list of bootstrap relays again
[Service]
Type=oneshot
WorkingDirectory={repo}
ExecStart={python} -m ops.launch.fine3.fleet.fleetctl renew bootstrap-source --plan-dir {plan_dir}
# ~/.config/systemd/user/mesh-{run}-renew.timer
[Unit]
Description=mesh {run}: every 20 minutes
[Timer]
OnBootSec=2min
OnUnitActiveSec=20min
[Install]
WantedBy=timers.target
# then: systemctl --user daemon-reload && systemctl --user enable --now mesh-{run}-renew.timer
# (cron instead: */20 * * * * cd {repo} && {python} -m ops.launch.fine3.fleet.fleetctl renew bootstrap-source --plan-dir {plan_dir})
#
# Role certificates of the relays that are NOT control members (inventory relay_cert_renewal): the fleet's hosts
# install a staged certificate by themselves (unit relay-renew:<index>), but only the run OPERATOR's key can sign one,
# and that key is on no fleet host's timer. Once in every certificate lifetime, after `renew --list` warns (7 days
# before the end) and before the end:
#     {python} -m ops.launch.fine3.fleet.fleetctl renew role-cert --stage --plan-dir {plan_dir}
# prints the signing line for the machine that holds the operator seed; run it there, then the same command again
# carries the certificates to the relay hosts. A proof run may add `--execute --operator-seed-file <path on the
# ceremony host>`; a production plan never runs the signing step, whatever is asked.
"""


def _runtime_relay_lines(F, plan: dict, r: dict) -> list[str]:
    """The operator's two steps for a relay that was admitted during the run (never exercised by a rehearsal)."""
    cer, p = plan["ceremony"], plan["paths"]
    addrs = " ".join(f"--address {x}" for x in dict.fromkeys([r["public_ip"], r["private_ip"], r["trusted_ip"]]))
    cd = f"{p['var']}/mobility/relay-{r['index']}-renewed"
    certify = (f"\"$PY\" -m ops.launch.fine3.fleet.mobility relay-certify --work \"$WORK\" --node-pubkey-hex <the relay's node public key: "
               f"`cat $WORK/volumes/relay-{r['index']}/node.pub | xxd -p -c 64` on {r['host']}> --operator-seed-file <keys/operator.seed> "
               f"--serial {int(time.time())} --valid-days 7 {addrs} --out-dir {shlex.quote(cd)} --install-relay-index {r['index']}")
    return [F._real_line(plan, f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}): cd \"$REL\" && PYTHONPATH=\"$REL\" {certify}"),
            f"then: fleetctl distribute --host {r['host']}; on {r['host']} `fleet_ops.py relay record --role-cert {cd}/relay-role-cert.cbor "
            f"--operator-cert {cd}/operator-cert.cbor ...` with the relay's address and ports (the lines `fleetctl replace-host` ran for "
            f"it), then fleetctl restart-role relay:{r['index']} --host {r['host']}",
            "NOT SHOWN: no rehearsal renewed the certificate of a relay admitted during the run; whether the validators must vote "
            "again is not known"]


WAIT_EXIT = 5
CONTROL_MEMBER = ("its relay, control-member and head-signer certificates are named by the voter list, by the control "
                  "store's membership rows and by every relay's own copy of the ceremony's voters; this tree has no "
                  "transition that replaces them (a leave is refused for a control member, and a new admission carries "
                  "the relay role only). The fleet ends when they lapse")


KNOWN_DEFECT = (
    "REFUSED_KNOWN_DEFECT role-cert --stage: this run does NOT seal relay_tier_policy.relay_cert_renewal. "
    "Without that sealed key the registry leader does not issue a new relay-eligibility source and dependency vector at "
    "same-key re-admission, so renewing a genesis relay's role certificate stops head publication "
    "(`head omits imported source proof dependencies`). Nothing was signed or carried. Seal "
    "relay_tier_policy.relay_cert_renewal=true (or pass --accept-known-defect for diagnostics only)")


def _copy(F, ctx, src_host: str, src: str, dst_host: str, dst: str, *, user: str = "") -> None:
    import re
    from pathlib import Path

    _, out = F.rsh(ctx, src_host, f"echo B64 $(base64 -w0 {shlex.quote(src)})", pre=False)
    b64 = re.search(r"B64 (\S+)", out).group(1)
    F.rsh(ctx, dst_host, f"mkdir -p {shlex.quote(str(Path(dst).parent))}; echo {b64} | base64 -d > {shlex.quote(dst)}.tmp; "
                         f"chmod 644 {shlex.quote(dst)}.tmp; mv {shlex.quote(dst)}.tmp {shlex.quote(dst)}", pre=False, user=user)


def stage_role_certs(F, ctx, a) -> int:
    """Sign (where the operator key lives) and carry the next role certificate of every ordinary relay. Exit 0: all
    staged; 1: a relay of the fleet cannot be renewed (control members); 5: the operator's step was printed, not run."""
    plan = ctx.plan
    p, cer = plan["paths"], plan["ceremony"]
    execute = bool(getattr(a, "execute", False)) and not plan["production"]
    if getattr(a, "execute", False) and plan["production"]:
        F.say("NOT_EXECUTED: a production run's operator key is never used by the kit; the step is printed for the operator")
    if execute and not a.operator_seed_file:
        F.say("REFUSED_NO_OPERATOR_SEED: --execute needs --operator-seed-file (the path, ON the ceremony host, of the run operator's seed)")
        return 2
    sealed = F.sealed_keys(ctx)
    if not sealed.get("relay_cert_renewal") and not sealed.get("control_member_cert_renewal") and not getattr(a, "accept_known_defect", False):
        F.say(KNOWN_DEFECT)
        return 4
    ordinary = bool(sealed.get("genesis_relays_ordinary"))
    cm_sealed = bool(sealed.get("control_member_cert_renewal"))
    refused = waits = staged = 0
    for r in plan["relays"]:
        i, h = r["index"], r["host"]
        if getattr(a, "relay", None) not in (None, i):
            continue
        is_voter = False
        if not r.get("runtime"):
            _, out = F.rsh(ctx, cer, f"\"$PY\" -m ops.launch.fine3.fleet.mobility lost-relay --work \"$WORK\" --endpoint "
                                     f"{r['public_ip']}:{r['backbone_port']} --out-dir \"$VAR/mobility/lost-relay-{i}\"", timeout=120)
            is_voter = bool(json.loads(out[out.index("LOST_RELAY ") + 11:].splitlines()[0]).get("is_voter"))
            if is_voter and not cm_sealed:
                F.say(f"REFUSED_CONTROL_MEMBER relay {i} on {h}: {CONTROL_MEMBER}")
                refused += 1
                continue
            if not is_voter and not ordinary:
                F.say(f"REFUSED_NOT_SEALED relay {i} on {h}: a relay of the ceremony is renewed by its leave and a new admission, "
                      "and this run does not seal relay_tier_policy.genesis_relays_ordinary (its record cannot be retired)")
                refused += 1
                continue
        _, out = F.rsh(ctx, h, f"\"$PY\" -m ops.launch.fine3.fleet.relay_renew show --plan {shlex.quote(p['plan'])} --host {h} "
                               f"--relay-index {i}", timeout=120, user="mesh-relay")
        show = json.loads(out[out.index("RENEW_SHOW ") + 11:].splitlines()[0])
        od = f"{p['var']}/renewal/relay-{i}"
        seed = a.operator_seed_file or "<the run operator's seed>"
        if is_voter and cm_sealed:
            seq = int(time.time())
            body = (f"\"$PY\" -m ops.launch.fine3.fleet.relay_renew sign-control --work \"$WORK\" --node-pubkey-hex {show['node_pubkey_hex']} "
                    f"--operator-seed-file {seed} --seq {seq} --serial {seq * 10} "
                    + (f"--valid-s {a.valid_s:g} " if a.valid_s else "") + f"--out-dir {shlex.quote(od)}")
            ready_file = f"{od}/control-member-bundle.cbor"
            copy_files = ("control-member-bundle.cbor",)
        else:
            body = (f"\"$PY\" -m ops.launch.fine3.fleet.relay_renew sign --work \"$WORK\" --node-pubkey-hex {show['node_pubkey_hex']} "
                    f"--operator-seed-file {seed} --serial {int(time.time())} "
                    + (f"--valid-s {a.valid_s:g} " if a.valid_s else "") + f"--out-dir {shlex.quote(od)}")
            ready_file = f"{od}/relay-role-cert.cbor"
            copy_files = ("operator-cert.cbor", "relay-role-cert.cbor")
        ready = (f"if [ -f {shlex.quote(ready_file)} ] && {{ [ ! -e {shlex.quote(od)}/sent ] || "
                 f"[ {shlex.quote(ready_file)} -nt {shlex.quote(od)}/sent ]; }}; then echo RENEWAL_READY; fi")
        if execute:
            _, out = F.rsh(ctx, cer, body, timeout=180)
            doc = json.loads(out[out.index("RENEWAL_SIGNED ") + 15:].splitlines()[0])
        elif "RENEWAL_READY" in F.rsh(ctx, cer, ready, check=False)[1]:
            doc = {"serial": "signed by the operator", "lives_s": "?"}
        else:
            F.say(f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}) relay {i} on {h} (in use: serial {show['serial']}, expires in "
                  f"{_age(float(show['expires_in_s']))}):")
            F.say(F._real_line(plan, f"    cd \"$REL\" && PYTHONPATH=\"$REL\" {body}"))
            waits += 1
            continue
        if not is_voter and float(show["expires_in_s"]) <= 0 and show.get("certs_b64"):
            # The certificate in use has LAPSED: the validators no longer take a leave signed by the relay's key under
            # it (fourth rehearsal run). The operator revokes the relay's record; the host's unit then goes on with
            # the admission under the new certificate.
            from ops.launch.fine3.fleet.replace import ops_preamble  # noqa: PLC0415

            vals = ",".join(v["relay_validator"] for v in plan["validators"] if not v.get("rotated_in"))
            rel = ",".join(f"{x['trusted_ip']}:{x['backbone_port']}" for x in plan["relays"])
            put = "".join(f"echo {b} | base64 -d > {shlex.quote(od)}/lapsed-{n}.cbor\n" for n, b in zip(("role", "operator"), show["certs_b64"]))
            revoke = (ops_preamble(plan) + put + f"$F relay retire $S --relay-validators {vals} --relays {rel} --threshold {int(plan['validator_quorum'])} "
                      f"--tls-ca-cert \"$CA\" --relay-id {show['relay_id']} --alive --keeps-seat --min-active {len(plan['relays']) - 1} "
                      f"--operator-seed-file {seed} --certificate {shlex.quote(od)}/lapsed-role.cbor --certificate {shlex.quote(od)}/lapsed-operator.cbor\n")
            if execute:
                rc, out = F.rsh(ctx, cer, revoke, timeout=240, check=False)
                F.say(f"RENEWAL_REVOKE relay={i} the certificate in use lapsed {_age(-float(show['expires_in_s']))} ago: the operator's revocation of its "
                      f"record: exit {rc}: {' '.join(out.strip().split())[-500:]}")
            else:
                F.say(f"RUN_WHERE_THE_OPERATOR_KEY_LIVES ({cer}) relay {i}: its certificate has LAPSED; the operator revokes its record first:")
                for ln in revoke.splitlines():
                    F.say("    " + ln[:400])
        vol = f"{p['work']}/volumes/relay-{i}/renewal"
        for name in copy_files:
            _copy(F, ctx, cer, f"{od}/{name}", h, f"{vol}/{name}", user="mesh-relay")
        if getattr(a, "now", False):
            F.rsh(ctx, h, f"touch {shlex.quote(vol)}/install-now", pre=False, user="mesh-relay")
        F.rsh(ctx, cer, f"touch {shlex.quote(od)}/sent", pre=False, check=False)
        staged += 1
        F.say(f"RENEWAL_STAGED relay={i} host={h} serial={doc['serial']} lives_s={doc['lives_s']} in {vol}; in use: serial {show['serial']}, "
              f"expires in {_age(float(show['expires_in_s']))}. The host's unit relay-renew:{i} installs it "
              + ("at its next look (--now)" if getattr(a, "now", False) else "when a third of the life of the one in use is left"))
    if waits:
        F.say(f"RENEW_WAITS_FOR_THE_OPERATOR {waits} relay(s): run the line(s) above where the operator key lives, then this command again")
        return WAIT_EXIT
    F.say(f"RENEW_STAGE staged={staged} refused={refused}" + (" (exit 1: the fleet still holds relays whose certificates cannot be renewed)" if refused else ""))
    return 1 if refused else 0


def stage_voter_tls(F, ctx, a) -> int:
    """Issue fresh TLS server/peer certificates for control-store voters on the ceremony host and install
    them atomically on each voter host (etcd v3.5 reloads certificates on disk with zero voter restart)."""
    plan = ctx.plan
    p, cer = plan["paths"], plan["ceremony"]
    valid_s = int(float(a.valid_s)) if getattr(a, "valid_s", 0) else 365 * 86400
    done = 0
    for v in plan["voters"]:
        idx, h = int(v["index"]), v["host"]
        if getattr(a, "relay", None) not in (None, idx):
            continue
        addrs = list(dict.fromkeys([v["address"], "127.0.0.1"]))
        py = (f"import json, os; from ops.launch.fine3.fleet import hostcerts as HC; "
              f"crt, key = HC.issue_voter_tls(os.environ['WORK'], {idx}, addresses={addrs!r}, valid_s={valid_s}); "
              f"print('VOTER_TLS_ISSUED ' + json.dumps({{'index': {idx}, 'cert': crt, 'key': key}}))")
        _, out = F.rsh(ctx, cer, F._env_py({}, py), timeout=120)
        info = json.loads(out[out.index("VOTER_TLS_ISSUED ") + 17:].splitlines()[0])
        if h != cer:
            _copy(F, ctx, cer, info["key"], h, info["key"], user="mesh-voter")
            F.rsh(ctx, h, f"chmod 600 {shlex.quote(info['key'])}", pre=False, user="mesh-voter")
            _copy(F, ctx, cer, info["cert"], h, info["cert"], user="mesh-voter")
        F.say(f"VOTER_TLS_RENEWED voter={idx} host={h} valid_s={valid_s} cert={info['cert']}")
        done += 1
    return 0 if done else 1


def renewal_alarms(F, ctx) -> int:
    """Inspect ``<volume>/renewal/status.json`` on every relay host and print operator alarms."""
    from ops.launch.fine3.fleet import relay_renew as RR  # noqa: PLC0415

    plan = ctx.plan
    p = plan["paths"]
    rows = []
    for r in plan["relays"]:
        st_path = f"{p['work']}/volumes/relay-{r['index']}/renewal/{RR.STATUS_FILE}"
        rc, out = F.rsh(ctx, r["host"], f"cat {shlex.quote(st_path)} 2>/dev/null || true", pre=False, check=False)
        text = out.strip()
        if rc == 0 and text.startswith("{"):
            try:
                rows.append(json.loads(text))
                continue
            except ValueError:
                pass
        rows.append({
            "host": r["host"], "relay": r["index"],
            "is_control_member": (not r.get("runtime")) and r["index"] < len(plan.get("voters") or ()),
            "state": "unknown", "last_step": "status", "last_error": "no status.json yet",
            "consecutive_failures": 0, "expires_in_s": None,
        })
    res = RR.format_status_alarms(rows)
    for ln in res["lines"]:
        F.say(ln)
    return int(res["exit_code"])


def cmd_renew(a) -> int:
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    if a.timer:
        import sys
        from pathlib import Path

        ctx = F.Ctx(a)
        F.say(TIMER.format(run=ctx.plan["run_name"], repo=str(F._REPO), python=sys.executable, plan_dir=str(Path(a.plan_dir).resolve())))
        return 0
    ctx = F.Ctx(a)
    plan = ctx.plan
    if getattr(a, "alarms", False):
        return renewal_alarms(F, ctx)
    if a.list or not a.what:
        per_host = collect(F, ctx, warn_days=float(a.warn_days))
        rows, code = table(per_host, warn_days=float(a.warn_days))
        if a.json:
            F.say(json.dumps({"rows": rows, "hosts": {h: {k: r.get(k) for k in ("error", "no_expiry", "unreadable", "exit")} for h, r in per_host.items()},
                              "exit_code": code}, indent=1, sort_keys=True))
        else:
            for ln in render(per_host, rows, code):
                F.say(ln)
        return code
    what = a.what
    if what == "bootstrap-source":
        n = F.source_reissues(ctx)
        need = int(plan["validator_quorum"] or 1)
        F.say(f"RENEW bootstrap-source: signed by {n} validators with their own keys (a relay needs {need}); no operator key, no root key. "
              "A copy lives one hour: `fleetctl renew --timer` prints a timer for this machine")
        return 0 if n >= need else 2
    if what == "relay-record":
        F.relay_records(ctx)
        F.say("RENEW relay-record: every relay that is NOT running has a live peer record of its own key (issued on its host); a relay "
              "that runs renews its own every few minutes and was left alone")
        return 0
    if what == "role-cert" and getattr(a, "stage", False):
        return stage_role_certs(F, ctx, a)
    if what == "tls-cert" and getattr(a, "stage", False):
        return stage_voter_tls(F, ctx, a)
    if what == "role-cert":
        runtime = [r for r in plan["relays"] if r.get("runtime")]
        F.say(f"REFUSED_NO_RENEWAL_IN_TREE role-cert of the {len(plan['relays']) - len(runtime)} relays of the ceremony: {NO_RENEWAL['role-cert']}")
        for r in runtime:
            F.say(f"RENEW role-cert relay {r['index']} on {r['host']} (admitted during the run): the tree's steps, yours to run:")
            for ln in _runtime_relay_lines(F, plan, r):
                F.say("  " + ln)
        F.say("RENEWAL_IN_TREE for a relay that is NOT a control member (admitted during the run, or a ceremony relay of a run that "
              "seals relay_tier_policy.genesis_relays_ordinary): `fleetctl renew role-cert --stage` signs its next certificate "
              "where the operator key lives and its host's unit relay-renew:<index> installs it (inventory relay_cert_renewal)")
        return 1
    if what == "admission-record":
        F.say("NOT_THE_KITS admission-record: a learner's admission record is renewed by the learner, on its machine: its join line again "
              "with the same work directory (`fleetctl join-command --os linux|mac` prints the line; 7 days by default). The kit reaches "
              "no learner, and nothing on a learner renews it in the background")
        return 1
    if what in NO_RENEWAL:
        kind = next(k for k, v in KINDS.items() if v[0] == what)
        F.say(f"REFUSED_NO_RENEWAL_IN_TREE {what} (who could: {KINDS[kind][1]}; lives {KINDS[kind][2]}): {NO_RENEWAL[what]}")
        return 1
    kind = next(k for k, v in KINDS.items() if v[0] == what)
    F.say(f"NOT_THE_KITS {what}: {KINDS[kind][1]}; {KINDS[kind][3]}")
    return 1


def register(sub) -> None:
    p = sub.add_parser("renew", help="what expires, where, when, who can renew it; and the renewal where the tree offers one")
    p.add_argument("--plan-dir", required=True)
    p.add_argument("--inventory", default=None)
    p.add_argument("what", nargs="?", default="", choices=["", *WHATS])
    p.add_argument("--list", action="store_true")
    p.add_argument("--alarms", action="store_true", help="check per-host relay renewal status.json and raise alarms on failure/expiry")
    p.add_argument("--warn-days", type=float, default=7.0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--timer", action="store_true", help="print a timer for the operator's machine that runs `renew bootstrap-source`")
    p.add_argument("--stage", action="store_true", help="role-cert: sign and carry the next certificate of every relay that is not a control member")
    p.add_argument("--execute", action="store_true", help="--stage in a proof run: run the operator's signing step on the ceremony host")
    p.add_argument("--operator-seed-file", default="", help="--stage --execute: the run operator's seed ON the ceremony host")
    p.add_argument("--valid-s", type=float, default=0.0, help="--stage: a lifetime SHORTER than the run's sealed role_ttl_ms (never longer)")
    p.add_argument("--now", action="store_true", help="--stage: the host installs it at its next look, not when the one in use is due")
    p.add_argument("--relay", type=int, default=None, help="--stage: this relay index only")
    p.add_argument("--accept-known-defect", action="store_true",
                   help="--stage: go on although an installed renewal stops head publication in this tree (rehearsals only)")
    p.set_defaults(run=cmd_renew)
