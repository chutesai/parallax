#!/usr/bin/env python3
"""What the CEREMONY HOST does for host mobility (run there, where the run's CA key and the operator seed live;
in a production run the operator types these lines himself, the kit only prints them).

    validator-certs   a server certificate of the run's CA for each validator's relay membership validator
                      (the ceremony issues none for validators; issued here with the tree's own issuer)
    lost-relay        the id and the two certificates of the relay the ceremony sealed at an address (what the
                      operator's retirement of a lost relay's record names)
    control-relays    the relays of the ceremony that hold the control service key (the voter identities), with the
                      peer URL of the control store member each identity stands for
    home-certs        a NEW TLS pair for a trunk home that returns on a new machine (its signing key stays)
    relay-certify     the operator's step for a NEW relay key: the role certificate (``fleet_ops.py relay certify``,
                      the operator seed signs) and a TLS certificate of the run's CA valid for EVERY address the
                      relay is reached at (the sealed public one and the private one it listens on)
    operator-pub      the run operator's public key (32 raw bytes) as the home map validators need it

Nothing here signs with a validator key. The CA key and the operator seed are read where they are and never
copied; what leaves the host is certificates and, for one relay or validator, its own new TLS key.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


# ------------------------------------------------------------------------------------------- the ceremony sheets
# What `fleetctl plan` adds to the two sheets when the inventory says mobility=true. Each line seals one key of
# plan.MOBILITY_KEYS or makes what a replacement needs; a production plan with mobility is refused by the check
# while the tree holds one of the keys PROOF-ONLY, so these lines are only ever written into a sheet the tree's
# own finalize accepts.
TEMPLATE_SETS = (
    # a relay sealed at the ceremony is an ordinary member: its record can be retired and a new key admitted
    "relay_tier_policy.genesis_relays_ordinary=true",
    # a relay admitted at run time opens its port at once instead of waiting three query deadlines (six minutes
    # at the launch shape) for a head that cannot name it before the validators have probed that port: without
    # this its ten-minute peer record is more than half spent before the admission can start (rehearsal r5)
    "relay_tier_policy.runtime_relay_no_head_wait=true",
    # a lost control store member is replaced under the same voter identity (operator-signed address record; the
    # head publisher binds the identity to the new member), and every trusted client follows the store's member list
    "relay_tier_policy.voter_url_records=true",
    "relay_tier_policy.follow_store_members=true",
)
FINALIZE_FLAGS = (
    # validator_quorum.rotation: one validator out, one in, ordered with the run's operator key
    "--validator-rotation",
)


PROOF_ONLY_ON_PURPOSE = ("validator_quorum.rotation", "relay_tier_policy.genesis_relays_ordinary")


def sheet_lines(plan: dict) -> dict:
    """{"template": [...], "finalize": [...], "after_finalize": [...]} for the plan."""
    any_ext = any(
        plan.get(k)
        for k in ("mobility", "store_role_auth", "relay_cert_renewal", "control_member_cert_renewal", "head_signer_replacement")
    )
    if not any_ext:
        return {"template": [], "finalize": [], "after_finalize": [], "readback": ""}
    vals = " ".join(f"--validator {v['id']}={v['address']}" for v in plan["validators"])
    tsets = list(TEMPLATE_SETS) if plan.get("mobility") else []
    proof_keys = list(PROOF_ONLY_ON_PURPOSE) if plan.get("mobility") else []
    if plan.get("relay_cert_renewal"):
        tsets.append("relay_tier_policy.relay_cert_renewal=true")
    if plan.get("control_member_cert_renewal"):
        tsets.append("relay_tier_policy.control_member_cert_renewal=true")
    if plan.get("head_signer_replacement"):
        tsets.append("relay_tier_policy.head_signer_replacement=true")
    if plan.get("store_role_auth"):
        tsets.append("relay_tier_policy.store_role_auth=true")
    need_val_certs = any(
        plan.get(k)
        for k in ("mobility", "relay_cert_renewal", "control_member_cert_renewal", "head_signer_replacement")
    )
    return {
        "template": [f"  --set {x} \\" for x in tsets],
        "finalize": [f"  {x} \\" for x in FINALIZE_FLAGS] if plan.get("mobility") else [],
        "after_finalize": ([f'"$PY" -m ops.launch.fine3.fleet.mobility validator-certs --work "$WORK" {vals}']
                           if need_val_certs else []),
        # the read-back of a proof run expects the proof marker and then, by name, a key sealed on purpose
        "readback": "".join(f" --proof-only-key {k}" for k in proof_keys),
    }


def _pki(work: Path) -> dict:
    ci = work / "cluster_info.json"
    if ci.is_file():
        d = json.loads(ci.read_text()).get("tls_pki")
        if isinstance(d, dict) and d.get("run_genesis_id_hex"):
            return d
    raise SystemExit(f"REFUSED: {ci} holds no tls_pki with run_genesis_id_hex: run this after finalize, on the ceremony host")


def validator_cert_paths(work: Path | str, vid: str) -> dict[str, str]:
    d = Path(work) / "pki" / "validators"
    return {"cert_path": str(d / f"{vid}.crt"), "key_path": str(d / f"{vid}.key")}


def cmd_validator_certs(a) -> int:
    from mesh.runtime.backbone import tls as btls

    work = Path(a.work).resolve()
    pki = _pki(work)
    if not Path(pki["ca_key_path"]).is_file():
        raise SystemExit("REFUSED: the run's CA key is not on this host (it never leaves the ceremony host)")
    out = {}
    for item in a.validator:
        vid, _, addrs = item.partition("=")
        want = validator_cert_paths(work, vid)
        if Path(want["cert_path"]).is_file() and Path(want["key_path"]).is_file() and not a.again:
            out[vid] = {**want, "issued": False}
            continue
        got = btls.issue_run_cert(work / "pki" / "validators", name=vid, role="validator",
                                  run_genesis_id=bytes.fromhex(pki["run_genesis_id_hex"]),
                                  ca_cert_path=pki["ca_cert_path"], ca_key_path=pki["ca_key_path"],
                                  san_ips=[x for x in addrs.split(",") if x], san_dns=[], is_server=True, is_client=True)
        for k in ("cert_path", "key_path"):          # the names the plan expects, whatever the issuer chose
            if str(got[k]) != want[k]:
                Path(got[k]).replace(want[k])
        out[vid] = {**want, "issued": True}
    print("VALIDATOR_CERTS " + json.dumps(out, sort_keys=True), flush=True)
    return 0


def home_cert_paths(work: Path | str, index: int) -> dict[str, str]:
    d = Path(work) / "pki" / "trunk_homes"
    return {"cert_path": str(d / f"home-{int(index)}.crt"), "key_path": str(d / f"home-{int(index)}.key")}


def cmd_home_certs(a) -> int:
    """A NEW TLS pair for a trunk home that comes back on a new machine. The home's signing key is sealed and stays
    (the ceremony holds it); its TLS pair is what it shows the relays and the control store, the lost machine held
    that key, and on a tree with a revocation list the old certificate is refused by the store from the moment it
    is listed: without a new pair the returning home is locked out (rehearsal r4 of an internal lane). Issued as
    `prepare` issues it (role trunk_home, a client certificate)."""
    from mesh.runtime.backbone import tls as btls

    work = Path(a.work).resolve()
    pki = _pki(work)
    if not Path(pki["ca_key_path"]).is_file():
        raise SystemExit("REFUSED: the run's CA key is not on this host (it never leaves the ceremony host)")
    out = {}
    for item in a.home:
        idx, _, addrs = item.partition("=")
        want = home_cert_paths(work, int(idx))
        for k in ("cert_path", "key_path"):          # the lost machine's pair is kept beside the new one, under another name
            src = Path(want[k])
            kept = src.with_name(src.name + ".lost")
            if src.is_file() and not kept.exists():
                src.replace(kept)
        got = btls.issue_run_cert(work / "pki" / "trunk_homes", name=f"home-{int(idx)}", role="trunk_home",
                                  run_genesis_id=bytes.fromhex(pki["run_genesis_id_hex"]),
                                  ca_cert_path=pki["ca_cert_path"], ca_key_path=pki["ca_key_path"],
                                  san_ips=[x for x in addrs.split(",") if x], san_dns=[], is_server=False, is_client=True)
        for k in ("cert_path", "key_path"):
            if str(got[k]) != want[k]:
                Path(got[k]).replace(want[k])
        out[str(int(idx))] = {**want, "issued": True}
    print("HOME_CERTS " + json.dumps(out, sort_keys=True), flush=True)
    return 0


# A relay's role certificate: the ceremony gives its relays seven days (ops/fleet/artifacts/ceremony.py) and the tree
# refuses one that lives longer than thirty (mesh/identity/certificates.py, "certificate lifetime"): a relay started
# with a longer one ends at once (rehearsal r5: the first replacement relay was certified for 365 days).
ROLE_CERT_DAYS = 7
ROLE_CERT_MAX_DAYS = 30


def cmd_relay_certify(a) -> int:
    from mesh.runtime.backbone import tls as btls
    from mesh.wire import ids

    if not 0 < int(a.valid_days) <= ROLE_CERT_MAX_DAYS:
        raise SystemExit(f"REFUSED: --valid-days {a.valid_days}: a role certificate lives at most {ROLE_CERT_MAX_DAYS} days in this tree")

    work = Path(a.work).resolve()
    pki = _pki(work)
    out = Path(a.out_dir).resolve()
    argv = [sys.executable, str(_REPO / "ops/launch/fine3/fleet_ops.py"), "relay", "certify", "--run-dir", str(work / "run"),
            "--node-pubkey-hex", a.node_pubkey_hex, "--operator-seed-file", a.operator_seed_file, "--serial", str(a.serial),
            "--valid-days", str(a.valid_days), "--out-dir", str(out)]
    cp = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    if cp.returncode != 0:
        print(cp.stdout[-800:] + cp.stderr[-800:], flush=True)
        return cp.returncode
    done = json.loads(cp.stdout)
    pid = ids.peer_id(bytes.fromhex(a.node_pubkey_hex))
    cert = btls.issue_run_cert(out / "tls", name=f"relay-{pid.hex()[:16]}", role="relay",
                               run_genesis_id=bytes.fromhex(pki["run_genesis_id_hex"]),
                               ca_cert_path=pki["ca_cert_path"], ca_key_path=pki["ca_key_path"],
                               san_ips=list(dict.fromkeys(a.address)), san_dns=[], node_peer_id=pid,
                               is_server=True, is_client=True)
    done.update({"tls_cert": str(cert["cert_path"]), "tls_key": str(cert["key_path"]), "tls_for_addresses": list(dict.fromkeys(a.address))})
    if a.install_relay_index is not None:
        # the relay takes the PLACE of a relay of the ceremony (same index, same addresses): its TLS files replace that
        # relay's in the ceremony tree, which is what `fleetctl distribute` gives the new machine. The lost relay's
        # files are kept beside them under another name.
        old = (pki.get("relays") or {}).get(str(a.install_relay_index))
        if not isinstance(old, dict):
            raise SystemExit(f"REFUSED: the ceremony issued no certificate for relay index {a.install_relay_index}")
        import shutil

        for src, dst in ((cert["cert_path"], old["cert_path"]), (cert["key_path"], old["key_path"])):
            dst = Path(dst)
            kept = dst.with_name(dst.name + f".lost-before-{pid.hex()[:8]}")
            if dst.is_file() and not kept.exists():
                dst.replace(kept)
            shutil.copyfile(src, dst)
            dst.chmod(0o600 if dst.suffix == ".key" else 0o644)
        done["installed_as_relay_index"] = int(a.install_relay_index)
    print("RELAY_CERTIFIED " + json.dumps(done, sort_keys=True), flush=True)
    return 0


def genesis_relay_at(work: Path, endpoint: str) -> dict:
    """The relay of the ceremony whose sealed address is ``endpoint`` (ip:port): its id and its two certificates."""
    from mesh.wire import cbor, envelope

    from mesh.participant.rpc import multiaddr_hostport

    ip, _, port = endpoint.rpartition(":")
    want = f"{ip}:{int(port)}"
    for row in cbor.decode((work / "run" / "relays.cbor").read_bytes()):
        body = envelope.open_envelope(bytes(row["peer_record"]))["_body"]
        for m in body.get("multiaddrs") or []:
            try:        # the bulk address is a plain TCP multiaddr; the sidecar's carries its peer id and is not one
                got = multiaddr_hostport(bytes(m))
            except Exception:  # noqa: BLE001
                continue
            if got == want:
                return {"relay_id": bytes(row["peer_id"]).hex(), "relay_cert": bytes(row["relay_cert"]),
                        "operator_cert": bytes(row["operator_cert"]), "is_voter": "control_member_cert" in row}
    raise SystemExit(f"no relay of the ceremony has the address {endpoint}")


def cmd_lost_relay(a) -> int:
    work = Path(a.work).resolve()
    got = genesis_relay_at(work, a.endpoint)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "relay-role-cert.cbor").write_bytes(got["relay_cert"])
    (out / "operator-cert.cbor").write_bytes(got["operator_cert"])
    print("LOST_RELAY " + json.dumps({"relay_id": got["relay_id"], "is_voter": got["is_voter"],
                                      "role_cert": str(out / "relay-role-cert.cbor"),
                                      "operator_cert": str(out / "operator-cert.cbor")}, sort_keys=True), flush=True)
    return 0


def control_relays(work: Path) -> list[dict]:
    """The relays of the ceremony that hold the control service key: their node keys are the three voter identities
    of the cluster genesis (a control-member certificate each), and each identity stands for one member of the
    control store, named by that member's peer URL (``voters.cbor``)."""
    from mesh.wire import cbor, envelope

    from mesh.participant.rpc import multiaddr_hostport

    urls = {}
    vf = work / "run" / "voters.cbor"
    if vf.is_file():
        urls = {bytes(v["peer_id"]): [str(u) for u in v.get("peer_urls") or []] for v in cbor.decode(vf.read_bytes())}
    out = []
    for row in cbor.decode((work / "run" / "relays.cbor").read_bytes()):
        if "control_member_cert" not in row:
            continue
        eps = []
        for m in envelope.open_envelope(bytes(row["peer_record"]))["_body"].get("multiaddrs") or []:
            try:
                eps.append(multiaddr_hostport(bytes(m)))
            except Exception:  # noqa: BLE001 - the sidecar's address carries a peer id and is not a plain one
                continue
        out.append({"relay_id": bytes(row["peer_id"]).hex(), "endpoints": eps, "store_member_peer_urls": urls.get(bytes(row["peer_id"]), [])})
    return out


def cmd_control_relays(a) -> int:
    print("CONTROL_RELAYS " + json.dumps(control_relays(Path(a.work).resolve()), sort_keys=True), flush=True)
    return 0


def operator_pub(work: Path) -> bytes:
    from mesh.wire import cbor, envelope

    gen = cbor.decode((work / "run" / "relays.cbor").read_bytes())
    body = envelope.open_envelope(bytes(gen[0]["operator_cert"]))["_body"]
    for k in ("operator_pubkey", "subject_pubkey", "pubkey"):
        if k in body and len(bytes(body[k])) == 32:
            return bytes(body[k])
    raise SystemExit(f"the operator certificate names no public key (fields: {sorted(body)})")


def cmd_operator_pub(a) -> int:
    pub = operator_pub(Path(a.work).resolve())
    Path(a.out).write_bytes(pub)
    print(f"OPERATOR_PUB {a.out} bytes={len(pub)}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("validator-certs")
    p.add_argument("--work", required=True)
    p.add_argument("--validator", action="append", default=[], metavar="ID=ADDR[,ADDR]", required=True)
    p.add_argument("--again", action="store_true", help="issue again even when the files exist")
    p.set_defaults(fn=cmd_validator_certs)
    p = sub.add_parser("relay-certify")
    p.add_argument("--work", required=True)
    p.add_argument("--node-pubkey-hex", required=True)
    p.add_argument("--operator-seed-file", required=True)
    p.add_argument("--serial", type=int, required=True)
    p.add_argument("--valid-days", type=int, default=ROLE_CERT_DAYS, help=f"at most {ROLE_CERT_MAX_DAYS} (the tree refuses a longer role certificate)")
    p.add_argument("--address", action="append", default=[], required=True, help="every address the relay is reached at (repeat)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--install-relay-index", type=int, default=None,
                   help="the new key takes the place of this relay of the ceremony: its TLS files replace that relay's in the work tree")
    p.set_defaults(fn=cmd_relay_certify)
    p = sub.add_parser("lost-relay")
    p.add_argument("--work", required=True)
    p.add_argument("--endpoint", required=True, help="the sealed ip:port of the lost relay")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(fn=cmd_lost_relay)
    p = sub.add_parser("home-certs")
    p.add_argument("--work", required=True)
    p.add_argument("--home", action="append", default=[], metavar="INDEX=ADDR[,ADDR]", required=True)
    p.set_defaults(fn=cmd_home_certs)
    p = sub.add_parser("control-relays")
    p.add_argument("--work", required=True)
    p.set_defaults(fn=cmd_control_relays)
    p = sub.add_parser("operator-pub")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_operator_pub)
    a = ap.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
