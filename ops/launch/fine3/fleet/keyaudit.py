#!/usr/bin/env python3
"""Which private file of a run belongs on which host, and the check of that ON every host.

A role's host holds only the keys its own roles read (the launch checklist's internal item 14). The kit places
keys by a map (`fleetctl.PRIVATE_MAP`, made on the ceremony host from the files the ceremony wrote) and a
selection (`fleetctl.select_files`). This file holds

- what counts as a private-looking file (`looks_private`): by name, wherever it is. A file that looks private and
  that the map gives to nobody is copied to nobody;
- the corrections of the map (`refine_map`): the corpus replicas' own key goes to replica hosts only;
- the table of every private file of a finished ceremony tree (`KEY_TABLE`): who reads it, which hosts hold it
  under the kit, why;
- `fleetctl audit-keys`: on each host, through the transport, every private-looking file under the run's
  directories with its owner and mode, judged against the plan. Exit 2 when a host holds a private file the plan
  does not give it, or (on real hosts, where each role has its own user) when a role's user can read a key that is
  not its role's;
- the ownership lines of the CEREMONY host (`ceremony_lines`): the ceremony tree holds every host's material (it
  is where a replacement host is supplied from); on a host that also runs roles, what is not that host's own is
  kept from the role users.

The audit reads names, owners, modes and the first bytes of small files (to see a PEM private key under another
name). It never prints file contents.
"""
from __future__ import annotations

import json
import re
import shlex
from concurrent.futures import ThreadPoolExecutor

_PRIVATE_SUFFIX = re.compile(r"\.(key|seed|pem|p12|pfx)(\.[^/]+)?$")
_PUBLIC_PEM = re.compile(r"(^|[-_.])(cert|chain|fullchain|ca)\.pem$")
_PRIVATE_NAMES = ("id_ed25519", "id_rsa", "id_ecdsa")

# never leave the ceremony host (the same names as fleetctl.NEVER_NAMES, kept here so that this file reads alone)
CEREMONY_ONLY = ("tls_ca.key", "root.seed", "control-service.seed", "operator.seed", "qualifier.seed",
                 "revocation_operator.seed", "revocation-operator.seed", "halt-resume-operator.seed",
                 "store-admin.key")

# Every private file of a finished ceremony tree and of the hosts' own key directories.
# (path, what it is, the role that reads it, the hosts that hold it under the kit, why)
KEY_TABLE = (
    ("keys/root.seed", "ROOT key", "nobody after the ceremony (once more for `fleetctl reenter`)", "the ceremony host, until the operator moves it to the vault", "made by `prepare`, which the operator runs; the kit never reads or copies it"),
    ("pki/tls_ca.key", "the run CA's private key", "the operator's re-issue of a TLS certificate", "the ceremony host only", "issues every TLS certificate of the run"),
    ("keys/operator.seed", "the run OPERATOR key", "the operator's commands (relay certify, relay retire)", "the ceremony host only", "the kit runs a command with it only in a proof run with --execute"),
    ("keys/control-service.seed", "control service key (the ceremony's copy)", "nobody", "the ceremony host only", "the relays hold their own copies (next row)"),
    ("keys/qualifier.seed", "qualifier key", "the ceremony (`finalize`)", "the ceremony host only", ""),
    ("keys/node-<i>.seed", "a relay's node key (the ceremony's copy)", "nobody", "the ceremony host only", "the relay reads volumes/relay-<i>/node.key"),
    ("volumes/relay-<i>/node.key, control-state/pxp2p/node.key", "relay <i>'s node key", "relay <i>", "the host of relay <i>", ""),
    ("volumes/relay-<i>/control.key", "the control service key", "relays 0 to 2 (head publication, relay registry)", "the hosts of relays 0, 1 and 2", "STILL SHARED between three hosts (THE TREE'S DESIGN: one key, three holders); a host with one of those relays can sign as the control service"),
    ("pki/relays/relay-<i>.key", "relay <i>'s TLS key", "relay <i>; the public parameters server on the gateway host (its first relay's)", "the host of relay <i>", ""),
    ("pki/etcd_voters/v<i>.key", "control store voter <i>'s TLS key", "voter <i>", "the host of voter <i>", ""),
    ("pki/etcd_voters/standby-0.key", "standby store member's TLS key", "store-standby", "the standby store host", ""),
    ("pki/admission/admission-signer-<id>.key", "TLS server key of validator <id>'s admission signer", "admission-signer <id>", "the host of validator <id>", ""),
    ("pki/admission/admission-coordinator.key, admission-coordinator-client.key", "TLS server and mTLS client keys of the admission coordinator", "admission-coordinator", "the gateway host", ""),
    ("attestation_releases/<name>/GUARD_SECRET", "signed protection-library release secret (when placed)", "relays and admission signers", "relay and validator hosts only", ""),
    ("pki/trunk_homes/home-<i>.key", "trunk home <i>'s TLS key", "home <i>", "the host of home <i>", ""),
    ("trunk_home_keys/home-<i>.key", "trunk home <i>'s signing key (fragment records)", "home <i>", "the host of home <i>", ""),
    ("pki/validators/<id>.key", "TLS key of validator <id>'s relay membership service (mobility)", "relay-validator <id>", "the host of validator <id>", "issued on the ceremony host after finalize"),
    ("pki/admission/admission-signer-<id>.key", "TLS server key of validator <id>'s admission signer", "admission-signer <id>", "the host of validator <id>", "issued by `prepare` under the run CA"),
    ("pki/admission/admission-coordinator.key", "TLS server key of the admission coordinator", "admission-coordinator", "the gateway host", "issued by `prepare` under the run CA"),
    ("pki/admission/admission-coordinator-client.key", "mTLS client key the admission coordinator shows to signers", "admission-coordinator", "the gateway host", "issued by `prepare` under the run CA"),
    ("pki/control_client/control-client.key", "a host's control store CLIENT TLS key (the path every launcher reads)", "every trusted client of the control store ON THAT HOST: relay launcher, validators, coordinator, owner host, corpus servers, homes (fallback), the kit's store gate", "each host ITS OWN (a tree made by `prepare --per-host-certs-json`: the ceremony host's is issued here, every other host's is installed here from the next row)", "the control store accepts any certificate of the run CA: a key per host changes nobody's reach. A TREE MADE BEFORE per-host certificates has ONE key here for every host: the audit says SHARED_BETWEEN_HOSTS"),
    ("pki/control_client/hosts/<host>/control-client.key", "the control store client key of <host>", "nobody at this path (installed at the path above on <host>)", "<host>, and the ceremony tree", "issued by `prepare`, or by `fleet/hostcerts.py issue` for a host that joins later"),
    ("pki/control_client/store-admin.key", "ceremony-only control store RBAC admin key (CN mesh-store-root)", "genesis RBAC setup and operator revocation", "the ceremony host only", "never leaves the ceremony host; only used when store_role_auth is sealed"),
    ("pki/control_client/roles/<host>/role-owner.key, pki/control_client/role-owner.key", "owner-host role-scoped control store client key of <host>", "owner-host on <host>", "<host>, and the ceremony tree", "authorized in etcd only for owner-hosts/live/ and replica writes when store_role_auth is sealed"),
    ("pki/control_client/roles/<host>/role-home.key, pki/control_client/role-home.key", "trunk-home role-scoped control store client key of <host>", "trunk-home on <host>", "<host>, and the ceremony tree", "authorized in etcd only for trunk/term_grant* and term_split writes when store_role_auth is sealed"),
    ("tls/canon-origin.key", "the corpus ORIGIN's TLS key", "the corpus origin", "the origin host only (a tree made before per-host certificates: the origin and every replica host, SHARED_BETWEEN_HOSTS)", "its certificate names the origin's addresses only"),
    ("tls/hosts/<host>/canon-replica.key, tls/canon-replica.key", "the corpus replica's TLS key of <host>", "the corpus replica on <host> (at tls/canon-replica.key)", "<host>, and the ceremony tree", "its certificate names that host's addresses only; verifiers pin the run CA and check the name they dialled"),
    ("keys/canon-replica.seed", "the replicas' key (a replica proves itself to the origin)", "corpus replicas; `verify-canon-servers`", "replica hosts only (NOT the origin: it reads canon-replica.pub)", "STILL SHARED by all replica hosts: the origin holds one public half for all replicas"),
    ("keys/reference-corpus.seed", "the reference worker's corpus reader key (small-cohort reference screen)", "reference-worker (native_cpu)", "home hosts only (corpus servers hold only its public half canon-allow-reference.pub)", "allows the trusted reference worker on home hosts to fetch verified granted blocks without learner identity"),
    ("<keys>/validator/<id>/<id>.seed", "validator <id>'s key", "admission signer, ownership validator, owner map assigner, relay membership validator of <id>", "the host of validator <id>", "made ON that host by `fleetctl bootstrap`; never copied"),
    ("<keys>/admission_coordinator/admission_coordinator.seed", "admission coordinator key", "the admission coordinator", "the gateway host", "made ON that host; never copied"),
    ("<keys>/owner_host/key/host.seed", "expert owner host key", "the owner host", "each owner host its own", "made ON that host; never copied"),
    ("(vault) revocation operator, halt-resume operator", "the operator's two vault keys", "the operator", "no host", "only the public halves are in the inventory"),
    ("trunk_auth.json", "NOT private", "relays, homes", "every host", "holds public keys only (home public keys, the control service public key)"),
)


def looks_private(rel: str) -> bool:
    """Is this the name of a private key file? ``*.key``, ``*.seed``, ``*.pem`` (but not a certificate's), a kept
    older copy of one (``relay-0.key.lost-before-1a2b3c4d``), an ssh identity. Public halves and certificates are not."""
    name = rel.rsplit("/", 1)[-1]
    if name.endswith((".pub", ".pub.json", ".crt")) or _PUBLIC_PEM.search(name):
        return False
    return bool(_PRIVATE_SUFFIX.search(name)) or name in _PRIVATE_NAMES


# The tree's own copy to a second trusted host (`prodshape_ctl.py sync`, the two-host layout of the run document):
# host B runs the corpus replica, the trunk homes and the reference worker. No role there reads a control store
# voter's TLS key, a relay's, or a validator's.
_NOT_FOR_SECOND_HOST = ("pki/etcd_voters/", "pki/relays/", "pki/validators/")


def second_host_reads(rel: str) -> bool:
    """Does a role of the document's second host read this file of the work tree? Everything but another role's
    private key: certificates and public files always."""
    return not (looks_private(rel) and rel.startswith(_NOT_FOR_SECOND_HOST))


def replica_hosts(plan: dict) -> list[str]:
    return sorted({d["host"] for d in plan["dist"] if d["kind"] == "replica"})


def home_hosts(plan: dict) -> list[str]:
    return sorted({h["host"] for h in plan.get("homes") or []})


def refine_map(plan: dict, m: dict) -> dict:
    """The map of the ceremony host, corrected: the replicas' own key is the replicas' (the corpus origin reads
    only its public half), owned by the distribution user; the reference worker's corpus reader key belongs to
    home hosts only (owned by mesh-home); attestation_releases (when placed) goes to relay and validator hosts only."""
    m = dict(m, private=dict(m.get("private") or {}), users=dict(m.get("users") or {}))
    if "keys/canon-replica.seed" in (m.get("files") or []) or "keys/canon-replica.seed" in m["private"]:
        m["private"]["keys/canon-replica.seed"] = replica_hosts(plan)
        m["users"]["keys/canon-replica.seed"] = "mesh-dist"
    if "keys/reference-corpus.seed" in (m.get("files") or []) or "keys/reference-corpus.seed" in m["private"]:
        m["private"]["keys/reference-corpus.seed"] = home_hosts(plan)
        m["users"]["keys/reference-corpus.seed"] = "mesh-home"
    if any(f.startswith("attestation_releases/") for f in (m.get("files") or [])):
        rel_val_hosts = sorted({r["host"] for r in plan.get("relays") or []} | {v["host"] for v in plan.get("validators") or []})
        m["private"]["attestation_releases"] = rel_val_hosts
        m["users"]["attestation_releases"] = ""
    return m


def owner_of(private: dict, rel: str):
    """The entry of the map that covers ``rel`` (the file itself or a directory above it), or None."""
    for p in sorted(private, key=len, reverse=True):
        if rel == p or rel.startswith(p.rstrip("/") + "/"):
            return p
    return None


def ceremony_lines(plan: dict, m: dict) -> list[str]:
    """Shell lines for the CEREMONY host of a real fleet, run after the work tree was made group-readable: what the
    host's own roles read goes to their users; every other private file of the ceremony tree (other hosts' keys,
    the root seed, the CA key, the operator seed) is the service user's alone."""
    cer, g, svc, w = plan["ceremony"], plan["service_group"], plan["service_user"], plan["paths"]["work"]
    lines = []
    for rel, owners in sorted(m["private"].items()):
        q = shlex.quote(f"{w}/{rel}")
        if cer in owners:
            u = (m.get("users") or {}).get(rel) or "root"
            lines.append(f"[ -e {q} ] && chown -R {u}:{g} {q} && chmod -R {'g+rX,o-rwx' if u == 'root' else 'go-rwx'} {q} || true")
        else:
            lines.append(f"[ -e {q} ] && chown -R {svc}:{g} {q} && chmod -R go-rwx {q} || true")
    for f in sorted(m.get("files") or []):
        if looks_private(f) and owner_of(m["private"], f) is None:
            q = shlex.quote(f"{w}/{f}")
            lines.append(f"[ -e {q} ] && chown {svc}:{g} {q} && chmod go-rwx {q} || true")
    return lines


# ------------------------------------------------------------------------------------------- the audit, on a host
AUDIT_PY = r'''
import json, os, pwd, grp, re, stat, sys
roots = json.loads(os.environ["AUDIT_ROOTS"]); users = json.loads(os.environ.get("AUDIT_USERS", "[]"))
SKIP = {"etcd", "canon_cache", "trunk_genesis", "canon_stage", "owner_genesis_bank", "export", "blobs", "release", "releases", "venv",
        "__pycache__", "trunk_home_state", "canon_server_state", "canon_replica_state", "reference_spool", "reference_pub_cache", "logs"}
suffix = re.compile(r"\.(key|seed|pem|p12|pfx)(\.[^/]+)?$"); pubpem = re.compile(r"(^|[-_.])(cert|chain|fullchain|ca)\.pem$")
def by_name(n):
    if n.endswith((".pub", ".pub.json", ".crt")) or pubpem.search(n): return False
    return bool(suffix.search(n)) or n in ("id_ed25519", "id_rsa", "id_ecdsa")
def name_of(fn, table, i):
    try: return table(i)[0]
    except KeyError: return str(i)
FAMILIES = ("pki/control_client/", "tls/")
def pub_of(p):
    # sha256 of the PUBLIC half of a PEM private key ("" when the file is not one): two hosts that hold one key show one value
    try:
        import hashlib
        from cryptography.hazmat.primitives import serialization as ser
        raw = open(p, "rb").read()
        if b"PRIVATE KEY-----" not in raw: return ""
        pub = ser.load_pem_private_key(raw, password=None).public_key()
        return hashlib.sha256(pub.public_bytes(ser.Encoding.DER, ser.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    except Exception:
        return ""
rows = []
for label, root in roots.items():
    if not os.path.isdir(root): continue
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP and not os.path.islink(os.path.join(d, x))]
        for n in files:
            p = os.path.join(d, n)
            try: st = os.lstat(p)
            except OSError: continue
            if not stat.S_ISREG(st.st_mode): continue
            how = "name" if by_name(n) else ""
            if not how and st.st_size <= 16384 and not n.endswith((".cbor", ".json", ".log", ".bin", ".pub")):
                try:
                    with open(p, "rb") as fh: head = fh.read(4096)
                    if b"PRIVATE KEY-----" in head: how = "content"
                except OSError: pass
            if how:
                rel = os.path.relpath(p, root)
                rows.append({"root": label, "rel": rel, "path": p, "owner": name_of(0, pwd.getpwuid, st.st_uid),
                             "group": name_of(0, grp.getgrgid, st.st_gid), "mode": format(stat.S_IMODE(st.st_mode), "04o"), "by": how,
                             "pub": pub_of(p) if label == "work" and rel.startswith(FAMILIES) and st.st_size <= 16384 else ""})
readable = None
if os.geteuid() == 0 and users and rows:
    readable = {}
    for u in users:
        try: pw = pwd.getpwnam(u)
        except KeyError: continue
        r, w = os.pipe(); pid = os.fork()
        if pid == 0:
            try:
                os.close(r); os.setgroups(os.getgrouplist(u, pw.pw_gid)); os.setgid(pw.pw_gid); os.setuid(pw.pw_uid)
                got = [i for i, x in enumerate(rows) if os.access(x["path"], os.R_OK)]
                os.write(w, json.dumps(got).encode())
            finally:
                os._exit(0)
        os.close(w); buf = b""
        while True:
            b = os.read(r, 65536)
            if not b: break
            buf += b
        os.close(r); os.waitpid(pid, 0)
        try: readable[u] = json.loads(buf or b"[]")
        except ValueError: readable[u] = []
print("AUDIT " + json.dumps({"rows": rows, "readable": readable, "euid": os.geteuid()}))
'''


def _host_local(plan: dict, host: str) -> list[tuple[str, str, str, str]]:
    """(root label, directory prefix, user, why) of the key directories made ON this host."""
    out = []
    for v in plan["validators"]:
        if v["host"] == host:
            out.append(("keys", f"validator/{v['id']}", "mesh-validator", f"validator {v['id']}'s own key"))
            out.append(("state", "source_reissue", "mesh-validator", "the validator's re-issue of the bootstrap list"))
    if any(g["host"] == host for g in plan["gateways"]):
        out.append(("keys", "admission_coordinator", "mesh-gateway", "the admission coordinator's own key"))
        out.append(("state", "admission_coordinator", "mesh-gateway", "the admission coordinator's state"))
    if any(o["host"] == host for o in plan["owners"]):
        out.append(("keys", "owner_host", "mesh-owner", "the owner host's own key"))
        out.append(("state", "owner_host", "mesh-owner", "the owner host's work directory"))
        out.append(("state", "owner_state", "mesh-owner", "the owner host's state"))
        out.append(("owner_state", "", "mesh-owner", "the owner host's state"))
    return out


def judge(plan: dict, host: str, m: dict, doc: dict, *, real: bool) -> list[dict]:
    """Every private-looking file found on ``host`` with a verdict: ``ok`` (the plan gives it to a role of this
    host), ``escrow`` (the ceremony tree on the ceremony host), or a flag."""
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415 - the names that never leave the ceremony host

    cer = plan["ceremony"]
    rows = [dict(r) for r in doc.get("rows") or []]
    local = _host_local(plan, host)
    readable = doc.get("readable")
    role_users = sorted({u.get("user") or "" for u in plan["hosts"][host]["units"]} - {""})
    for i, r in enumerate(rows):
        rel, name = r["rel"], r["rel"].rsplit("/", 1)[-1]
        user, verdict, why = None, "", ""
        if r["root"] == "work":
            entry = owner_of(m["private"], rel)
            src = _own_source(host, rel) if m.get("per_host") and host != cer else None
            if src is not None:
                # the standard path on a host of a tree with per-host certificates: this host's own pair, installed
                # from hosts/<host>/; it must BE that pair (the same public key), whatever its name says
                mine = next((x for x in rows if x["root"] == "work" and x["rel"] == src), None)
                if mine is not None and r.get("pub") and r["pub"] == mine.get("pub"):
                    user, verdict, why = (m.get("users") or {}).get(owner_of(m["private"], src) or "") or "", "ok", f"this host's own pair (installed from {src})"
                elif mine is None and src.startswith("tls/"):
                    verdict, why = "NOT_THIS_HOSTS_KEY", "the plan gives this host no corpus replica certificate"
                else:
                    verdict, why = "NOT_THIS_HOSTS_OWN_PAIR", f"stands at the path this host's launchers read but is not the key of {src}"
            elif entry is not None and host in m["private"][entry]:
                user, verdict, why = (m.get("users") or {}).get(entry) or "", "ok", f"the plan gives {entry} to this host"
            elif host == cer:
                user, verdict = plan["service_user"], "escrow"
                why = ("must never leave the ceremony host" if name in CEREMONY_ONLY else "the ceremony tree's copy (another host's key)")
            elif name in CEREMONY_ONLY or name in F.NEVER_NAMES:
                verdict, why = "MUST_NEVER_LEAVE_THE_CEREMONY_HOST", "this file belongs on the ceremony host only"
            else:
                verdict, why = "NOT_THIS_HOSTS_KEY", ("the plan gives it to " + ", ".join(m["private"][entry]) if entry is not None
                                                      else "the plan gives it to no host")
        else:
            hit = next((x for x in local if x[0] == r["root"] and (not x[1] or rel == x[1] or rel.startswith(x[1] + "/"))), None)
            if hit:
                user, verdict, why = hit[2], "ok", hit[3]
            elif host == cer and r["root"] == "etc":
                user, verdict, why = plan["service_user"], "escrow", "the ceremony's inputs"
            else:
                verdict, why = "NOT_THIS_HOSTS_KEY", f"no role of this host has a key under {r['root']}/{rel.split('/', 1)[0]}"
        if verdict in ("ok", "escrow") and real and readable is not None:
            others = [u for u in role_users if i in (readable.get(u) or []) and u != user]
            if others and not (verdict == "ok" and user == ""):      # "" = a key every role of the host reads
                verdict, why = "READABLE_BY_ANOTHER_ROLE", f"{why}; readable by {', '.join(others)}"
        if verdict in ("ok", "escrow") and int(r["mode"], 8) & 0o007 and real:
            verdict, why = "READABLE_BY_EVERY_USER", f"{why}; mode {r['mode']}"
        r.update(host=host, verdict=verdict, why=why, role_user=user)
    return rows


def _own_source(host: str, rel: str):
    """The file under ``hosts/<host>/`` that stands at the standard path ``rel`` on ``host`` (None: no such path)."""
    from ops.launch.fine3.fleet import hostcerts as HC  # noqa: PLC0415

    return next((s for s, d in HC.install_pairs(host) if d == rel and d.endswith(".key")), None)


SHARED_LEGACY = ("pki/control_client/control-client.key", "tls/canon-origin.key")


def cross_host(res: list[dict], m: dict) -> list[str]:
    """After every host was asked: the same client or corpus key on two hosts. In a tree with per-host certificates
    that is a flag on every holder (compared by PUBLIC key; the ceremony tree's kept copies of other hosts' pairs are
    not holders). A tree made before them shares both keys by its design: named, not flagged. Returns the notes."""
    notes: list[str] = []
    if not m.get("per_host"):
        for rel in SHARED_LEGACY:
            holders = sorted(r["host"] for r in res for x in r.get("rows", ()) if x["root"] == "work" and x["rel"] == rel)
            if len(holders) > 1:
                notes.append(f"  NOTE SHARED_BETWEEN_HOSTS {rel} hosts={','.join(holders)} (this ceremony tree was made without "
                             "per-host certificates: `prepare --per-host-certs-json`)")
        return notes
    holders: dict[str, set] = {}
    family = [(r["host"], x) for r in res for x in r.get("rows", ()) if x["root"] == "work" and x["rel"].startswith(("pki/control_client/", "tls/"))
              and x["verdict"] != "escrow"]
    for host, x in family:
        if x.get("pub"):
            holders.setdefault(x["pub"], set()).add(host)
    for host, x in family:
        if not x.get("pub"):
            if x["verdict"] == "ok":
                x.update(verdict="KEY_NOT_READ_AS_A_KEY", why=x["why"] + "; its public half could not be computed on the host, so "
                                                                     "it cannot be compared with the other hosts' keys")
        elif len(holders[x["pub"]]) > 1 and x["verdict"] in ("ok", "NOT_THIS_HOSTS_OWN_PAIR"):
            x.update(verdict="SAME_KEY_ON_ANOTHER_HOST", why=f"the same key is on {', '.join(sorted(holders[x['pub']] - {host}))}")
    return notes


def audit_host(F, ctx, host: str, m: dict) -> dict:
    plan = ctx.plan
    p = plan["paths"]
    roots = {"work": p["work"], "keys": p["keys"], "state": p["state"], "etc": p["etc"]}
    if p.get("owner_state"):
        roots["owner_state"] = p["owner_state"]
    users = sorted({u.get("user") or "" for u in plan["hosts"][host]["units"]} - {""}) if ctx.real() else []
    env = {"AUDIT_ROOTS": json.dumps(roots), "AUDIT_USERS": json.dumps(users)}
    try:
        rc, out = F.rsh(ctx, host, F._env_py(env, AUDIT_PY), timeout=240, check=False, root=True)
    except Exception as exc:  # noqa: BLE001 - a host that cannot be asked is not a clean host
        rc, out = 255, f"{type(exc).__name__}: {exc}"
    if rc != 0 or "AUDIT " not in out:
        return {"host": host, "error": out.strip()[-300:], "rows": []}
    doc = json.loads(out[out.index("AUDIT ") + 6:].splitlines()[0])
    return {"host": host, "rows": judge(plan, host, m, doc, real=ctx.real()),
            "role_users_checked": doc.get("readable") is not None}


def audit(F, ctx, hosts=None, *, verbose: bool = False, as_json: bool = False) -> int:
    """Prints the audit; returns the number of flagged files plus hosts that could not be asked."""
    plan = ctx.plan
    m = refine_map(plan, F._work_map(ctx))
    names = hosts or list(plan["hosts"])
    with ThreadPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(lambda h: audit_host(F, ctx, h, m), names))
    bad = 0
    lines = []
    notes = cross_host(res, m)
    for r in res:
        if "error" in r:
            bad += 1
            lines.append(f"AUDIT_KEYS {r['host']} COULD_NOT_BE_ASKED: {r['error']}")
            continue
        flagged = [x for x in r["rows"] if x["verdict"] not in ("ok", "escrow")]
        bad += len(flagged)
        n_ok = sum(1 for x in r["rows"] if x["verdict"] == "ok")
        n_es = sum(1 for x in r["rows"] if x["verdict"] == "escrow")
        lines.append(f"AUDIT_KEYS {r['host']} private_files={len(r['rows'])} its_own={n_ok} ceremony_tree={n_es} flagged={len(flagged)} "
                     f"role_users_checked={'yes' if r['role_users_checked'] else 'no (one user on this host)'}")
        for x in r["rows"]:
            if verbose or x["verdict"] not in ("ok", "escrow"):
                lines.append(f"  {x['verdict']:<34} {x['owner']}:{x['group']} {x['mode']} {x['root']}/{x['rel']}  ({x['why']})")
        if any(x["rel"].endswith("keys/root.seed") or x["rel"] == "keys/root.seed" for x in r["rows"] if x["root"] == "work"):
            lines.append(f"  NOTE {r['host']}: the ROOT seed is still on this host: move it to the vault when `fleetctl up` has passed")
    per = "yes" if m.get("per_host") else "NO (one control store client key and one corpus server key for the whole fleet)"
    if as_json:
        F.say(json.dumps({"hosts": res, "flagged": bad, "per_host_certificates": bool(m.get("per_host")), "notes": notes}, indent=1, sort_keys=True))
    else:
        for ln in lines + notes:
            F.say(ln)
        F.say(f"AUDIT_KEYS per_host_certificates={per}")
        F.say(f"AUDIT_KEYS_{'OK' if bad == 0 else 'FAILED'} hosts={len(res)} flagged={bad}"
              + ("" if bad == 0 else " (a host holds a private file that no role of it reads, or a role's user can read "
                                     "another role's key: remove the file on that host or correct its owner, then run again)"))
    return bad


def certs_of_host(m: dict, host: str) -> list[str]:
    """Every certificate of the ceremony tree whose private key the map gives to ``host`` (relative paths): beside a
    key file its ``.crt``, inside a host's directory every ``.crt``. For the run's revocation list when a host is lost."""
    files = set(m.get("files") or [])
    out: list[str] = []
    for entry, owners in sorted((m.get("private") or {}).items()):
        if host not in owners:
            continue
        if entry.endswith(".key") and entry[:-4] + ".crt" in files:
            out.append(entry[:-4] + ".crt")
        out += sorted(f for f in files if f.startswith(entry.rstrip("/") + "/") and f.endswith(".crt"))
    return sorted(set(out))


def cmd_revoke_host_certs(a) -> int:
    """The command that names every certificate of a lost host in the run's revocation list. It needs the run CA's
    key: printed for the operator to run on the ceremony host; run by the kit only in a proof run with --execute."""
    import shlex as _sh

    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    ctx = F.Ctx(a)
    plan = ctx.plan
    if a.host not in plan["hosts"]:
        raise SystemExit(f"REFUSED: {a.host!r} is not a host of the plan")
    m = F._work_map(ctx)
    if not m.get("per_host"):
        raise SystemExit("REFUSED: this run's ceremony tree was made without per-host certificates: it has no revocation list "
                         "and one client key for every host")
    w = plan["paths"]["work"]
    certs = [c for c in certs_of_host(m, a.host) if not c.startswith("pki/control_client/")]     # the client pair is found by its host name
    # A control store voter's own certificate is NOT listed: a voter that returns under its name is started from the
    # ceremony tree's copy of the SAME pair (it is also what the voter presents to its own gateway), so listing it
    # would be listing a certificate in use. A lost voter host's certificate therefore still opens the store as a
    # client until it ends: named below, every time.
    voters = [c for c in certs if c.startswith("pki/etcd_voters/")]
    certs = [c for c in certs if c not in voters]
    line = ("\"$PY\" -m ops.launch.fine3.fleet.hostcerts revoke --work-dir \"$WORK\" --host " + _sh.quote(a.host)
            + "".join(f" --cert {_sh.quote(w + '/' + c)}" for c in certs))
    F.say(f"REVOKE_HOST_CERTS {a.host}: its control store client certificate and {len(certs)} other certificate(s) of the run CA "
          f"whose keys it held: {', '.join(certs) or 'none'}")
    if voters:
        F.say(f"  NOT LISTED: {', '.join(voters)} (this host's control store voter certificate: the voter that returns under its "
              "name uses the same pair; it still opens the store as a client until its certificate ends or is issued again)")
    if not a.execute:
        F.say(f"  run on the ceremony host ({plan['ceremony']}), where the run CA's key is, in {plan['paths']['release']}:\n  {line}\n"
              "  then: fleetctl distribute   (carries the list to every voter's host; no voter is restarted)")
        return 0
    if plan["production"]:
        raise SystemExit("REFUSED: --execute on a production run: the command uses the run CA's key; the operator runs it "
                         "on the ceremony host (printed without --execute)")
    _, out = F.rsh(ctx, plan["ceremony"], line, timeout=120)
    for ln in out.splitlines():
        if ln.startswith("HOST_CERT"):
            F.say("  " + ln)
    if plan.get("store_role_auth"):
        from pathlib import Path as _P
        etcdctl = str(_P(plan["paths"]["etcd"]).with_name("etcdctl"))
        _, out_rb = F.rsh(
            ctx, plan["ceremony"],
            f"\"$PY\" -m mesh.control.store_role_auth revoke --plan {_sh.quote(plan['paths']['plan'])} "
            f"--work \"$WORK\" --etcdctl {_sh.quote(etcdctl)} --host {_sh.quote(a.host)}",
            timeout=120,
        )
        for ln in out_rb.splitlines():
            if "STORE_ROLE_AUTH_" in ln:
                F.say("  " + ln)
    F.distribute(ctx)
    F.say("REVOKE_HOST_CERTS_DONE (the list is on every host)")
    return 0


def table_text() -> str:
    out = ["| private file | what | read by | hosts that hold it under the kit | note |", "|---|---|---|---|---|"]
    out += [f"| `{a}` | {b} | {c} | {d} | {e} |" for a, b, c, d, e in KEY_TABLE]
    return "\n".join(out)


def cmd_audit_keys(a) -> int:
    from ops.launch.fine3.fleet import fleetctl as F  # noqa: PLC0415

    if a.table:
        F.say(table_text())
        return 0
    bad = audit(F, F.Ctx(a), [a.host] if a.host else None, verbose=bool(a.verbose), as_json=bool(a.json))
    return 0 if bad == 0 else 2


def register(sub) -> None:
    p = sub.add_parser("audit-keys", help="on every host: each private-looking file, its owner and mode, judged against the plan")
    p.add_argument("--plan-dir", required=True)
    p.add_argument("--inventory", default=None)
    p.add_argument("--host", default="")
    p.add_argument("--verbose", action="store_true", help="list every private file, not only the flagged ones")
    p.add_argument("--json", action="store_true")
    p.add_argument("--table", action="store_true", help="print the table of every private file of a run and stop")
    p.set_defaults(run=cmd_audit_keys)
    p = sub.add_parser("revoke-host-certs", help="a host is lost: name every certificate whose key it held in the run's revocation list "
                                                 "(the control store then refuses them)")
    p.add_argument("--plan-dir", required=True)
    p.add_argument("--inventory", default=None)
    p.add_argument("--host", required=True)
    p.add_argument("--execute", action="store_true", help="a proof run only: run it on the ceremony host and distribute the list")
    p.set_defaults(run=cmd_revoke_host_certs)
