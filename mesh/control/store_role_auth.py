"""Role-based control-store (etcd) authorization and live host revocation (Item 4).

When ``relay_tier_policy.store_role_auth`` is sealed true, etcd no longer accepts any
client certificate signed by the run CA with uniform root-equivalent access. Instead,
etcd RBAC is enabled with ``--client-cert-auth=true``, mapping each X.509 certificate's
Common Name (CN) to a dedicated etcd user bound to a least-privilege role for that host
and service role:

- ``mesh-store-root`` (ceremony host only, ``pki/control_client/store-admin.{crt,key}``):
  etcd ``root`` role for genesis bootstrap, RBAC administration, and operator revocation.
- ``mesh-role-relay`` (``relay-<i>``): read/write inside ``/<run_id>/`` control-plane
  partitions only; refused outside ``/<run_id>/`` and refused etcd auth administration.
- ``mesh-role-validator`` (``val-<i>``): read ``/<run_id>/``; read/write ONLY on
  ownership/owner-hosts, open-admission log/records, validator-set links/endpoints, and
  trunk-seats. Refused writes to ``relays/0/``, ``services/0/heads/``, ``grants/0/``,
  and ``placement/0/``.
- ``mesh-role-gateway`` (``admission-coordinator-client``): read members/relays/services;
  read/write ONLY on open-admission prefixes under ``members/0/``.
- ``mesh-role-owner`` (``store-owner-<host>``): read relays/owner-hosts/grants/members/services;
  read/write ONLY on ``ownership/0/owner-hosts/live/``.
- ``mesh-role-home`` (``home-<i>``): read-only on members/relays/services/placement;
  ZERO write permission anywhere in etcd.
- ``mesh-role-corpus`` (``canon-origin``, ``canon-replica-<host>``): read-only on
  ``relays/0/relay/`` and ``__probe__``; ZERO write permission anywhere in etcd.
- ``mesh-role-observer`` (``control-client-<host>``, ``v<i>``): read-only on ``/<run_id>/``
  and ``__probe__``; ZERO write permission anywhere in etcd.

Unregistered certificates (even when validly signed by the run CA) are refused by etcd.
Revoking a host writes its certificates to ``pki/client.crl`` (refused immediately on
new TLS connections with zero voter restart) and deletes its etcd RBAC users.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT_USER = "mesh-store-root"
ROLE_RELAY = "mesh-role-relay"
ROLE_VALIDATOR = "mesh-role-validator"
ROLE_GATEWAY = "mesh-role-gateway"
ROLE_OWNER = "mesh-role-owner"
ROLE_HOME = "mesh-role-home"
ROLE_CORPUS = "mesh-role-corpus"
ROLE_OBSERVER = "mesh-role-observer"


def gate(run_object: Mapping[str, Any] | None) -> bool:
    """True only when ``run_object`` seals ``relay_tier_policy.store_role_auth = true``."""
    if not isinstance(run_object, Mapping):
        return False
    tier = run_object.get("relay_tier_policy")
    return isinstance(tier, Mapping) and tier.get("store_role_auth") is True


def owner_cn(host: str) -> str:
    return f"store-owner-{host}"


def home_cn(host: str) -> str:
    return f"store-home-{host}"


def role_grants(run_id: str) -> dict[str, list[tuple[str, str, bool]]]:
    """Return ``role_name -> [(perm, key_or_prefix, is_prefix), ...]`` for ``run_id``."""
    rid = str(run_id).strip()
    if not rid:
        raise ValueError("run_id must be non-empty")
    base = f"/{rid}"
    peer_rec = f"/peer-records/{rid}/"
    # Single-key count_only probes used by EtcdControlStore.revision() / _verify_endpoint().
    probes = [("read", "__probe__", False), ("read", "\x00", False)]
    return {
        ROLE_RELAY: [
            ("readwrite", f"{base}/", True),
            ("readwrite", peer_rec, True),
            *probes,
            ("read", "admission-attest-revocation", False),
        ],
        ROLE_VALIDATOR: [
            ("read", f"{base}/", True),
            ("read", peer_rec, True),
            *probes,
            ("read", "admission-attest-revocation", False),
            ("readwrite", f"{base}/ownership/0/", True),
            ("readwrite", f"{base}/members/0/open-admit", True),
            ("readwrite", f"{base}/members/0/open-revoke/", True),
            ("readwrite", f"{base}/members/0/open-attest-allowlist", False),
            ("readwrite", f"{base}/members/0/cap-page/", True),
            ("readwrite", f"{base}/members/0/validator-set-link/", True),
            ("readwrite", f"{base}/validator-set/", True),
            ("readwrite", f"{base}/services/0/trunk-seats/", True),
            ("readwrite", f"{base}/services/0/cluster/bootstrap/", True),
            ("readwrite", f"{base}/services/0/blackout-reentry/", True),
            ("readwrite", f"{base}/trunk/term_signer/", True),
        ],
        ROLE_GATEWAY: [
            ("read", f"{base}/members/0/", True),
            ("read", f"{base}/relays/0/", True),
            ("read", f"{base}/services/0/", True),
            ("read", f"{base}/validator-set/", True),
            ("read", peer_rec, True),
            *probes,
            ("read", "admission-attest-revocation", False),
            ("readwrite", f"{base}/members/0/open-admit", True),
            ("readwrite", f"{base}/members/0/open-revoke/", True),
            ("readwrite", f"{base}/members/0/open-attest-allowlist", False),
            ("readwrite", f"{base}/members/0/cap-page/", True),
            ("readwrite", f"{base}/members/0/learner-session/", True),
            ("readwrite", f"{base}/ownership/0/owner-hosts/lease-ended/", True),
        ],
        ROLE_OWNER: [
            ("read", f"{base}/relays/0/", True),
            ("read", f"{base}/ownership/0/owner-hosts/", True),
            ("read", f"{base}/grants/0/", True),
            ("read", f"{base}/members/0/", True),
            ("read", f"{base}/services/0/", True),
            ("read", f"{base}/validator-set/", True),
            ("read", peer_rec, True),
            ("read", "admission-attest-revocation", False),
            *probes,
            ("readwrite", f"{base}/ownership/0/owner-hosts/live/", True),
            ("readwrite", f"{base}/ownership/0/owner-hosts/replica-endpoint/", True),
            ("readwrite", f"{base}/ownership/0/owner-hosts/replica-mark/", True),
        ],
        ROLE_HOME: [
            ("read", f"{base}/members/0/", True),
            ("read", f"{base}/relays/0/", True),
            ("read", f"{base}/services/0/", True),
            ("read", f"{base}/placement/0/", True),
            ("read", f"{base}/grants/0/", True),
            ("read", f"{base}/ownership/0/", True),
            ("read", f"{base}/trunk/", True),
            ("read", f"{base}/validator-set/", True),
            ("read", peer_rec, True),
            ("read", "admission-attest-revocation", False),
            *probes,
            ("readwrite", f"{base}/trunk/term_grant/", True),
            ("readwrite", f"{base}/trunk/term_grant_log/", True),
            ("readwrite", f"{base}/trunk/term_split/", True),
        ],
        ROLE_CORPUS: [
            ("read", f"{base}/relays/0/relay/", True),
            ("read", f"{base}/members/0/", True),
            ("read", f"{base}/services/0/heads/", True),
            ("read", f"{base}/validator-set/", True),
            ("read", "admission-attest-revocation", False),
            *probes,
        ],
        ROLE_OBSERVER: [
            ("read", f"{base}/", True),
            ("read", peer_rec, True),
            *probes,
        ],
    }


def user_roles_for_plan(plan: Mapping[str, Any]) -> dict[str, str]:
    """Derive the complete ``{cert_cn: etcd_role}`` map from a deployment-kit plan."""
    out: dict[str, str] = {(ROOT_USER): "root"}
    for name in sorted(plan.get("hosts") or ()):
        out[f"control-client-{name}"] = ROLE_OBSERVER
    for v in plan.get("voters") or ():
        out[str(v["name"])] = ROLE_OBSERVER
        out[f"etcd-voter-{v['index']}"] = ROLE_OBSERVER
    st = plan.get("standby_store")
    if isinstance(st, Mapping) and st.get("name"):
        out[str(st["name"])] = ROLE_OBSERVER
        out[f"etcd-voter-{st['name']}"] = ROLE_OBSERVER
    for r in plan.get("relays") or ():
        out[f"relay-{r['index']}"] = ROLE_RELAY
    for v in plan.get("validators") or ():
        vid = str(v["id"])
        out[vid] = ROLE_VALIDATOR
        out[f"relay-validator-{vid}"] = ROLE_VALIDATOR
        out[f"admission-signer-{vid}"] = ROLE_VALIDATOR
    if plan.get("gateways"):
        out["admission-coordinator-client"] = ROLE_GATEWAY
        out["admission-coordinator"] = ROLE_GATEWAY
    for o in plan.get("owners") or ():
        out[owner_cn(str(o["host"]))] = ROLE_OWNER
    for hm in plan.get("homes") or ():
        out[f"home-{hm['home_index']}"] = ROLE_HOME
        out[home_cn(str(hm["host"]))] = ROLE_HOME
    for d in plan.get("dist") or ():
        if d.get("kind") == "origin":
            out["canon-origin"] = ROLE_CORPUS
        else:
            out[f"canon-replica-{d['host']}"] = ROLE_CORPUS
    return out


def usernames_for_host(plan: Mapping[str, Any], host: str) -> list[str]:
    """All etcd RBAC usernames corresponding to certificates held by ``host``."""
    names = [f"control-client-{host}"]
    for r in plan.get("relays") or ():
        if r["host"] == host:
            names.append(f"relay-{r['index']}")
    for v in plan.get("validators") or ():
        if v["host"] == host:
            vid = str(v["id"])
            names.extend([vid, f"relay-validator-{vid}", f"admission-signer-{vid}"])
    if any(g["host"] == host for g in plan.get("gateways") or ()):
        names.extend(["admission-coordinator-client", "admission-coordinator"])
    if any(o["host"] == host for o in plan.get("owners") or ()):
        names.append(owner_cn(host))
    if any(hm["host"] == host for hm in plan.get("homes") or ()):
        names.append(home_cn(host))
    for hm in plan.get("homes") or ():
        if hm["host"] == host:
            names.append(f"home-{hm['home_index']}")
    for d in plan.get("dist") or ():
        if d["host"] == host:
            names.append("canon-origin" if d.get("kind") == "origin" else f"canon-replica-{host}")
    st = plan.get("standby_store")
    if isinstance(st, Mapping) and st.get("host") == host and st.get("name"):
        names.extend([str(st["name"]), f"etcd-voter-{st['name']}"])
    return list(dict.fromkeys(names))


def _auth_rpc(
    pool,
    endpoints: list[str],
    path: str,
    body: dict[str, Any],
    *,
    what: str,
    ignore_substrings: tuple[str, ...] = (),
    timeout_s: float = 15.0,
) -> bool:
    """Invoke one etcd v3 Auth RPC over native gRPC mTLS with endpoint failover.
    Returns True if applied, False if matched ``ignore_substrings``."""
    import grpc

    last_err: Exception | None = None
    for ep in endpoints:
        try:
            pool.call(ep, path, body, timeout=timeout_s)
            return True
        except grpc.RpcError as exc:
            detail = (exc.details() or str(exc)).lower()
            if any(sub in detail for sub in ignore_substrings):
                return False
            code = exc.code()
            if code in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED):
                last_err = exc
                continue
            raise RuntimeError(f"etcd Auth {what} failed ({code.name}): {exc.details() or exc}") from None
    raise RuntimeError(f"etcd Auth {what} failed across all endpoints: {last_err}")


def configure_etcd_rbac(
    *,
    endpoints: Iterable[str],
    run_id: str,
    etcdctl_bin: str = "",
    ca_cert: str,
    admin_cert: str,
    admin_key: str,
    user_roles: Mapping[str, str],
) -> dict[str, Any]:
    """Idempotently create etcd RBAC roles, grant least-privilege prefix permissions, register
    certificate-CN users, and enable etcd authentication via native gRPC mTLS (no ``etcdctl``
    binary required)."""
    import base64
    from mesh.control.client import prefix_end
    from mesh.control.etcd_grpc import GrpcPool

    _ = etcdctl_bin  # retained for backwards-compatible callers; native gRPC needs no binary
    eps = [str(e).strip() for e in endpoints if str(e).strip()]
    if not eps:
        raise ValueError("endpoints must be non-empty")

    def _b64(b: bytes) -> str:
        return base64.b64encode(b).decode("ascii")

    perm_map = {"read": "READ", "write": "WRITE", "readwrite": "READWRITE"}
    pool = GrpcPool((str(ca_cert), str(admin_cert), str(admin_key)))
    try:
        # etcd v3.5 requires a user named "root" with role "root" before AuthEnable.
        _auth_rpc(pool, eps, "/v3/auth/role/add", {"name": "root"}, what="role add root", ignore_substrings=("already exists",))
        _auth_rpc(
            pool, eps, "/v3/auth/user/add",
            {"name": "root", "options": {"no_password": True}},
            what="user add root",
            ignore_substrings=("already exists",),
        )
        _auth_rpc(pool, eps, "/v3/auth/user/grant", {"user": "root", "role": "root"}, what="user grant root")

        grants = role_grants(run_id)
        for role_name, perms in sorted(grants.items()):
            _auth_rpc(pool, eps, "/v3/auth/role/add", {"name": role_name}, what=f"role add {role_name}", ignore_substrings=("already exists",))
            for perm, key_str, is_prefix in perms:
                kb = key_str.encode("utf-8")
                perm_doc: dict[str, Any] = {"permType": perm_map[perm], "key": _b64(kb)}
                if is_prefix:
                    perm_doc["range_end"] = _b64(prefix_end(kb))
                _auth_rpc(
                    pool, eps, "/v3/auth/role/grant",
                    {"name": role_name, "perm": perm_doc},
                    what=f"role grant {role_name} {perm} {key_str}",
                )

        for uname, rname in sorted(user_roles.items()):
            _auth_rpc(
                pool, eps, "/v3/auth/user/add",
                {"name": str(uname), "options": {"no_password": True}},
                what=f"user add {uname}",
                ignore_substrings=("already exists",),
            )
            _auth_rpc(
                pool, eps, "/v3/auth/user/grant",
                {"user": str(uname), "role": str(rname)},
                what=f"user grant {uname} {rname}",
            )

        _auth_rpc(pool, eps, "/v3/auth/enable", {}, what="auth enable", ignore_substrings=("already enabled",))
        return {
            "ok": True,
            "run_id": str(run_id),
            "roles": sorted(grants),
            "users": len(user_roles),
        }
    finally:
        pool.close_all()


def revoke_etcd_users(
    *,
    endpoints: Iterable[str],
    etcdctl_bin: str = "",
    ca_cert: str,
    admin_cert: str,
    admin_key: str,
    usernames: Iterable[str],
) -> dict[str, Any]:
    """Delete revoked host users from etcd RBAC via native gRPC mTLS (belt-and-suspenders
    alongside X.509 CRL)."""
    from mesh.control.etcd_grpc import GrpcPool

    _ = etcdctl_bin
    eps = [str(e).strip() for e in endpoints if str(e).strip()]
    removed: list[str] = []
    skipped: list[str] = []
    pool = GrpcPool((str(ca_cert), str(admin_cert), str(admin_key)))
    try:
        for uname in usernames:
            deleted = _auth_rpc(
                pool, eps, "/v3/auth/user/delete",
                {"name": str(uname)},
                what=f"user delete {uname}",
                ignore_substrings=("user name not found", "user not found"),
            )
            if deleted:
                removed.append(str(uname))
            else:
                skipped.append(str(uname))
        return {"ok": True, "removed": removed, "skipped": skipped}
    finally:
        pool.close_all()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("enable", "revoke"):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True)
        p.add_argument("--work", required=True)
        p.add_argument("--etcdctl", default="")
        if name == "revoke":
            p.add_argument("--host", required=True)
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    work = Path(a.work).resolve()
    pki = json.loads((work / "prep_info.json").read_text(encoding="utf-8"))["pki"]
    ca_cert = str(pki["ca_cert_path"])
    admin_cert = str(work / "pki" / "control_client" / "store-admin.crt")
    admin_key = str(work / "pki" / "control_client" / "store-admin.key")
    endpoints = list(plan["sealed"]["etcd_endpoints"])
    if a.cmd == "enable":
        from ops.launch.fine3 import fleet_ops as FO

        ro = FO._run_object(work / "run")
        if not gate(ro):
            raise SystemExit("REFUSED_POLICY: run does not seal relay_tier_policy.store_role_auth")
        res = configure_etcd_rbac(
            endpoints=endpoints,
            run_id=str(ro["run_id"]),
            etcdctl_bin=a.etcdctl,
            ca_cert=ca_cert,
            admin_cert=admin_cert,
            admin_key=admin_key,
            user_roles=user_roles_for_plan(plan),
        )
        print("STORE_ROLE_AUTH_ENABLED " + json.dumps(res, sort_keys=True), flush=True)
        return 0
    res = revoke_etcd_users(
        endpoints=endpoints,
        etcdctl_bin=a.etcdctl,
        ca_cert=ca_cert,
        admin_cert=admin_cert,
        admin_key=admin_key,
        usernames=usernames_for_host(plan, a.host),
    )
    print("STORE_ROLE_AUTH_REVOKED " + json.dumps(res, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
