#!/usr/bin/env python3
"""One control store client certificate and one corpus server certificate PER HOST (launch checklist, internal item 14).

Before this file a ceremony tree held ONE control store client key (``pki/control_client/control-client.key``), read by
every trusted client on every host, and ONE corpus server key (``tls/canon-origin.key``), read by the origin and every
replica. A host that is taken holds what every other host presents.

What is checked by whom (read from the code, not changed here):

- the control store (etcd, ``--client-cert-auth``, ``--trusted-ca-file`` the run CA) accepts ANY client certificate the
  run CA signed. It keys on the CA alone: there are no users, roles or names in the store. A certificate per host is
  therefore accepted exactly as the shared one was, and no role's reach in the store is wider or narrower than before;
- a corpus server's certificate is verified, in a run with a run CA, against the CA (the sealed pin
  ``canon_corpus.server_tls_sha256`` is the CA's digest) AND the name dialled (``check_hostname``). A certificate per
  corpus host, each naming its own addresses only, satisfies the same pin; it is narrower than the shared certificate,
  which named every address of the fleet: a replica's key can no longer answer at the origin's address.
  (A run without a run CA pins the one self-signed certificate itself: that is not a production run and is not changed.)

Layout in the ceremony tree, made by ``prepare --per-host-certs-json FILE`` (and by ``issue`` below for a host that
joins later, on the ceremony host, with the CA key):

    pki/control_client/control-client.{crt,key}                  the ceremony host's own (as before: prep_info points here)
    pki/control_client/hosts/<host>/control-client.{crt,key}     every other host's
    tls/canon-origin.{crt,key}                                   the corpus origin's (names the origin's addresses only)
    tls/hosts/<host>/canon-replica.{crt,key}                     each replica host's (names that host's addresses only)

On each host its own pair stands at the STANDARD path (``install_pairs``: ``pki/control_client/control-client.*``,
``tls/canon-replica.*``), so every launcher reads the same path as before and finds its own host's file there. The
kit's ``distribute`` copies ``hosts/<host>/`` to that host only and installs it; ``audit-keys`` then compares the
PUBLIC key of every such file between hosts (``fleet/keyaudit.py``).

A tree made before this file has no ``hosts`` directory: nothing here acts on it, it starts as before, and the audit
and the checklist say that its client key and corpus key are shared.

The file handed to ``prepare``:

    {"v": 1, "self": "<the ceremony host>", "hosts": [{"name": "<host>", "addresses": ["10.0.0.1", ...],
                                                     "corpus": "" | "origin" | "replica" | "origin+replica"}, ...]}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

SCHEMA_V = 1
HOSTS = "hosts"
CC_DIR = "pki/control_client"
CC_NAME = "control-client"
ADMIN_NAME = "store-admin"
ROLE_DIR = "roles"
TLS_DIR = "tls"
ORIGIN_NAME = "canon-origin"
REPLICA_NAME = "canon-replica"
_HOST = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_CORPUS = ("", "origin", "replica", "origin+replica")


class HostCertError(SystemExit):
    pass


def _refuse(msg: str) -> "HostCertError":
    return HostCertError(f"REFUSED_HOST_CERTS: {msg}")


def validate_spec(doc: Any) -> dict:
    """The file handed to ``prepare``. Every refusal names what is wrong; nothing is guessed."""
    if type(doc) is not dict or set(doc) != {"v", "self", "hosts"} or doc.get("v") != SCHEMA_V:
        raise _refuse("the file must be {v: 1, self, hosts}")
    hosts = doc["hosts"]
    if type(hosts) is not list or not 1 <= len(hosts) <= 256:
        raise _refuse("hosts: 1 to 256 entries")
    seen: set[str] = set()
    out = []
    for h in hosts:
        if type(h) is not dict or set(h) != {"name", "addresses", "corpus"}:
            raise _refuse("a host entry must be {name, addresses, corpus}")
        name, addrs, corpus = h["name"], h["addresses"], h["corpus"]
        if type(name) is not str or not _HOST.match(name) or name == HOSTS:
            raise _refuse(f"host name {name!r}")
        if name in seen:
            raise _refuse(f"host {name!r} is named twice")
        seen.add(name)
        if type(addrs) is not list or not all(type(a) is str and a.strip() for a in addrs) or len(addrs) > 16:
            raise _refuse(f"addresses of {name!r}")
        if corpus not in _CORPUS:
            raise _refuse(f"corpus of {name!r} must be one of {_CORPUS}")
        if corpus and not addrs:
            raise _refuse(f"corpus host {name!r} needs at least one address (its certificate names them)")
        out.append({"name": name, "addresses": list(dict.fromkeys(a.strip() for a in addrs)), "corpus": corpus})
    if type(doc["self"]) is not str or doc["self"] not in seen:
        raise _refuse("self must be one of the hosts (the host `prepare` runs on)")
    return {"v": SCHEMA_V, "self": doc["self"], "hosts": out}


def load_spec(path: str | Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _refuse(f"{path}: {exc}") from None
    return validate_spec(doc)


def _sans(addresses: list[str]) -> tuple[list[str], list[str]]:
    """(IP names, DNS names). The loopback names stay in every server certificate: a host's own gate and its
    watcher ask their server at 127.0.0.1."""
    import ipaddress

    ips, dns = ["127.0.0.1"], ["localhost"]
    for a in addresses:
        try:
            ipaddress.ip_address(a)
            if a not in ips:
                ips.append(a)
        except ValueError:
            if a not in dns:
                dns.append(a)
    return ips, dns


def _issue(out_dir: Path, *, file_name: str, common_name: str, role: str, pki: dict, ips: list[str], dns: list[str],
           server: bool, validity_seconds: int | None = None) -> dict:
    """One leaf under the run CA, written as ``<out_dir>/<file_name>.{crt,key}``; the certificate's own name says
    the host."""
    from mesh.runtime.backbone.tls import issue_run_cert

    out_dir.mkdir(parents=True, exist_ok=True)
    rg_hex = str(pki.get("run_genesis_digest_hex") or pki.get("run_genesis_id_hex") or "")
    got = issue_run_cert(out_dir, name=common_name, role=role,
                         run_genesis_id=bytes.fromhex(rg_hex),
                         ca_cert_path=pki["ca_cert_path"], ca_key_path=pki["ca_key_path"],
                         san_ips=ips, san_dns=dns, is_server=server, is_client=True,
                         validity_seconds=validity_seconds)
    crt, key = out_dir / f"{file_name}.crt", out_dir / f"{file_name}.key"
    if Path(got["cert_path"]) != crt:
        os.replace(got["cert_path"], crt)
        os.replace(got["key_path"], key)
    try:
        os.chmod(key, 0o600)
    except OSError:
        pass
    return dict(got, cert_path=str(crt), key_path=str(key), name=common_name)


def issue_voter_tls(work: str | Path, index: int, *, addresses: list[str], valid_s: int | None = None) -> tuple[str, str]:
    """Issue and atomically install a fresh TLS server/peer leaf for control-store voter ``index`` under the run CA.

    etcd v3.5 automatically reloads ``--cert-file``/``--key-file`` and ``--peer-cert-file``/``--peer-key-file``
    on new connections when replaced atomically on disk (zero voter restart needed).
    """
    w = Path(work)
    pki = None
    for info_name, key in (("cluster_info.json", "tls_pki"), ("prep_info.json", "pki")):
        p = w / info_name
        if p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                cand = doc.get(key)
                if isinstance(cand, dict) and cand.get("ca_cert_path") and cand.get("ca_key_path"):
                    pki = cand
                    break
            except (OSError, ValueError):
                pass
    if pki is None:
        raise _refuse(f"{w}: missing cluster_info.json/prep_info.json with run CA paths")
    existing = (pki.get("etcd_voters") or {}).get(str(int(index))) if isinstance(pki.get("etcd_voters"), dict) else None
    if isinstance(existing, dict) and existing.get("cert_path") and existing.get("key_path"):
        dst_crt = Path(str(existing["cert_path"]))
        dst_key = Path(str(existing["key_path"]))
    else:
        dst_dir = w / "pki" / "etcd_voters"
        dst_crt = dst_dir / f"v{int(index)}.crt"
        dst_key = dst_dir / f"v{int(index)}.key"
    dst_crt.parent.mkdir(parents=True, exist_ok=True)
    ips, dns = _sans(list(addresses))
    tmp_dir = dst_crt.parent / f".renew-v{int(index)}-{os.getpid()}"
    try:
        got = _issue(
            tmp_dir,
            file_name=f"v{int(index)}",
            common_name=f"etcd-voter-{int(index)}",
            role="etcd_voter",
            pki=pki,
            ips=ips,
            dns=dns,
            server=True,
            validity_seconds=int(valid_s) if valid_s is not None else None,
        )
        # Write key first then cert atomically via os.replace so etcd sees a consistent pair.
        tmp_key = dst_key.with_name(f".{dst_key.name}.{os.getpid()}.tmp")
        tmp_crt = dst_crt.with_name(f".{dst_crt.name}.{os.getpid()}.tmp")
        shutil.copyfile(got["key_path"], tmp_key)
        os.chmod(tmp_key, 0o600)
        shutil.copyfile(got["cert_path"], tmp_crt)
        os.chmod(tmp_crt, 0o644)
        os.replace(tmp_key, dst_key)
        os.replace(tmp_crt, dst_crt)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return str(dst_crt), str(dst_key)


def _copy_pair(src_dir: Path, dst_dir: Path, file_name: str) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for ext, mode in ((".crt", 0o644), (".key", 0o600)):
        tmp = dst_dir / f".{file_name}{ext}.tmp"
        shutil.copyfile(src_dir / f"{file_name}{ext}", tmp)
        os.chmod(tmp, mode)
        os.replace(tmp, dst_dir / f"{file_name}{ext}")


REVOKED = "pki/client_revoked.json"
CRL = "pki/client.crl"


def crl_path_beside(ca_cert_path: str | Path) -> Path:
    """Where a control store voter looks for the run's list of revoked client certificates: beside the run CA's
    certificate. A tree made before per-host certificates has no such file and its voters are started as before."""
    return Path(ca_cert_path).resolve().parent / Path(CRL).name


def write_crl(work: str | Path, pki: dict) -> Path:
    """The run's revocation list for control store CLIENT certificates (``pki/client.crl``, signed by the run CA)
    from ``pki/client_revoked.json``. The voters read it at every new connection (their ``--client-crl-file``): a
    certificate named in it is refused from then on; no voter is restarted. Written whole and moved into place."""
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization

    work = Path(work)
    ca = x509.load_pem_x509_certificate(Path(pki["ca_cert_path"]).read_bytes())
    key = serialization.load_pem_private_key(Path(pki["ca_key_path"]).read_bytes(), password=None)
    try:
        rows = json.loads((work / REVOKED).read_text(encoding="utf-8"))["revoked"]
    except (OSError, ValueError, KeyError):
        rows = []
    now = datetime.datetime.now(datetime.timezone.utc)
    b = (x509.CertificateRevocationListBuilder().issuer_name(ca.subject).last_update(now - datetime.timedelta(minutes=5))
         .next_update(now + datetime.timedelta(days=3650)))
    for r in rows:
        b = b.add_revoked_certificate(x509.RevokedCertificateBuilder().serial_number(int(r["serial_hex"], 16)).revocation_date(
            datetime.datetime.fromtimestamp(int(r["revoked_unix"]), datetime.timezone.utc)).build())
    out = work / CRL
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp")
    tmp.write_bytes(b.sign(key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM))
    os.chmod(tmp, 0o644)
    os.replace(tmp, out)
    return out


def _run_leaf(pki: dict, cert_path: str | Path):
    """The certificate at ``cert_path`` when the run CA signed it and it is not the CA itself; refused by name otherwise."""
    from cryptography import x509

    try:
        cert = x509.load_pem_x509_certificate(Path(cert_path).read_bytes())
        cert.verify_directly_issued_by(x509.load_pem_x509_certificate(Path(pki["ca_cert_path"]).read_bytes()))
        is_ca = cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    except Exception as exc:  # noqa: BLE001 - not a certificate, or another CA's
        raise _refuse(f"{cert_path} is not a certificate of this run's CA ({type(exc).__name__})") from None
    if is_ca:
        raise _refuse(f"{cert_path} is not a certificate of this run's CA but a CA itself")
    return cert


def revoke_cert(work: str | Path, pki: dict, host: str, cert_path: str | Path, why: str) -> dict:
    """Name one client certificate in the run's revocation list (by its serial number) and write the list."""
    import time

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    work = Path(work)
    cert = _run_leaf(pki, cert_path)
    try:
        doc = json.loads((work / REVOKED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {"v": SCHEMA_V, "revoked": []}
    row = {"host": host, "serial_hex": format(cert.serial_number, "x"), "revoked_unix": int(time.time()), "why": why,
           "cert_sha256_hex": hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()}
    if not any(r["serial_hex"] == row["serial_hex"] for r in doc["revoked"]):
        doc["revoked"].append(row)
    tmp = (work / REVOKED).with_name(".client_revoked.json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, work / REVOKED)
    write_crl(work, pki)
    return row


def issue_store_admin(work: str | Path, pki: dict) -> dict:
    """Issue the ceremony-only etcd root admin client certificate (``pki/control_client/store-admin.{crt,key}``).

    Its CN (``mesh-store-root``) maps to etcd's ``root`` role when ``store_role_auth`` is sealed.
    Never leaves the ceremony host (``NEVER_NAMES`` / ``CEREMONY_ONLY``).
    """
    from mesh.control import store_role_auth as SRA

    base = Path(work) / CC_DIR
    return _issue(
        base,
        file_name=ADMIN_NAME,
        common_name=SRA.ROOT_USER,
        role="store_admin",
        pki=pki,
        ips=["127.0.0.1"],
        dns=["localhost"],
        server=False,
    )


def issue_role_client(work: str | Path, pki: dict, *, host: str, role: str, is_self: bool = False) -> dict:
    """Issue one per-host role-scoped control-store client certificate under ``pki/control_client/roles/<host>/``.

    Used for roles that have no dedicated TLS leaf of their own (e.g. ``owner`` -> CN ``store-owner-<host>``).
    When ``is_self`` is True (ceremony host), also installs the pair at ``pki/control_client/role-<role>.{crt,key}``.
    """
    if not _HOST.match(host):
        raise _refuse(f"host name {host!r}")
    r = str(role).strip()
    if r not in ("owner", "home"):
        raise _refuse(f"unsupported role client cert {role!r}")
    rdir = Path(work) / CC_DIR / ROLE_DIR / host
    fname = f"role-{r}"
    got = _issue(
        rdir,
        file_name=fname,
        common_name=f"store-{r}-{host}",
        role=f"store_{r}",
        pki=pki,
        ips=["127.0.0.1"],
        dns=["localhost"],
        server=False,
    )
    if is_self:
        _copy_pair(rdir, Path(work) / CC_DIR, fname)
    return got


def issue_control_clients(work: Path, pki: dict, spec: dict) -> dict:
    """``prepare``: this host's own client certificate at the standard path, every other host's under ``hosts/``.
    Returns the standard one (what ``prep_info.json`` records as ``pki.control_client``)."""
    base = Path(work) / CC_DIR
    own = _issue(base, file_name=CC_NAME, common_name=f"{CC_NAME}-{spec['self']}", role="control_client", pki=pki,
                 ips=["127.0.0.1"], dns=["localhost"], server=False)
    for h in spec["hosts"]:
        if h["name"] != spec["self"]:
            _issue(base / HOSTS / h["name"], file_name=CC_NAME, common_name=f"{CC_NAME}-{h['name']}",
                   role="control_client", pki=pki, ips=["127.0.0.1"], dns=["localhost"], server=False)
    write_crl(work, pki)                 # empty: the voters are started with it and read it at every new connection
    return own


def origin_addresses(spec: dict) -> list[str]:
    out: list[str] = []
    for h in spec["hosts"]:
        if "origin" in h["corpus"]:
            out += [a for a in h["addresses"] if a not in out]
    return out


def issue_corpus_servers(work: Path, pki: dict, spec: dict) -> dict:
    """``prepare``: the origin's certificate at ``tls/canon-origin.*`` (the origin's addresses only) and one
    certificate per replica host under ``tls/hosts/<host>/`` (that host's addresses only; this host's own also at
    ``tls/canon-replica.*``). Returns the origin's (what ``prep_info.json`` records as the corpus TLS files)."""
    tls = Path(work) / TLS_DIR
    if not origin_addresses(spec):
        raise _refuse("no host has corpus 'origin': the origin's certificate would name no address")
    ips, dns = _sans(origin_addresses(spec))
    origin = _issue(tls, file_name=ORIGIN_NAME, common_name=ORIGIN_NAME, role="corpus_origin", pki=pki, ips=ips, dns=dns,
                    server=True)
    for h in spec["hosts"]:
        if "replica" in h["corpus"]:
            ips, dns = _sans(h["addresses"])
            _issue(tls / HOSTS / h["name"], file_name=REPLICA_NAME, common_name=f"{REPLICA_NAME}-{h['name']}",
                   role="corpus_replica", pki=pki, ips=ips, dns=dns, server=True)
            if h["name"] == spec["self"]:
                _copy_pair(tls / HOSTS / h["name"], tls, REPLICA_NAME)
    return origin


def record(spec: dict) -> dict:
    """What ``prep_info.json`` keeps under ``pki.host_certs`` (names and addresses only)."""
    return {"v": SCHEMA_V, "self": spec["self"],
            "hosts": {h["name"]: {"addresses": h["addresses"], "corpus": h["corpus"]} for h in spec["hosts"]}}


def per_host(work: str | Path) -> bool:
    """Was this ceremony tree made with a certificate per host?"""
    return (Path(work) / CC_DIR / HOSTS).is_dir() or (Path(work) / TLS_DIR / HOSTS).is_dir()


def install_pairs(host: str) -> list[tuple[str, str]]:
    """(a host's own file in the ceremony tree, the standard path it stands at ON that host), relative to the work
    tree. The launchers read the standard path."""
    out = []
    for ext in (".crt", ".key"):
        out.append((f"{CC_DIR}/{HOSTS}/{host}/{CC_NAME}{ext}", f"{CC_DIR}/{CC_NAME}{ext}"))
        out.append((f"{CC_DIR}/{ROLE_DIR}/{host}/role-owner{ext}", f"{CC_DIR}/role-owner{ext}"))
        out.append((f"{CC_DIR}/{ROLE_DIR}/{host}/role-home{ext}", f"{CC_DIR}/role-home{ext}"))
        out.append((f"{TLS_DIR}/{HOSTS}/{host}/{REPLICA_NAME}{ext}", f"{TLS_DIR}/{REPLICA_NAME}{ext}"))
    return out


def install(work: str | Path, host: str) -> list[str]:
    """ON ``host``: put its own pairs at the standard paths (a copy; the file under ``hosts/<host>/`` stays). An
    older file at the standard path (a shared key of an earlier distribution) is replaced. Returns what was put."""
    work = Path(work)
    done = []
    for src, dst in install_pairs(host):
        s, d = work / src, work / dst
        if not s.is_file():
            continue
        tmp = d.with_name("." + d.name + ".tmp")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s, tmp)
        os.chmod(tmp, 0o600 if dst.endswith(".key") else 0o644)
        os.replace(tmp, d)
        done.append(dst)
    return done


def install_shell(work: str, host: str) -> str:
    """The same as ``install`` as shell lines (the kit runs them on the host through its transport)."""
    import shlex

    lines = []
    for src, dst in install_pairs(host):
        s, d = shlex.quote(f"{work}/{src}"), shlex.quote(f"{work}/{dst}")
        mode = "600" if dst.endswith(".key") else "644"
        lines.append(f"if [ -f {s} ]; then cp -f {s} {d}.tmp && chmod {mode} {d}.tmp && mv -f {d}.tmp {d} && echo HOST_CERT_INSTALLED {dst}; fi")
    return "\n".join(lines)


def clear_own_shell(work: str, host: str, files: list[str]) -> str:
    """Shell lines for ``host``: remove its own pairs under ``hosts/<host>/``, and the origin's pair where this host
    is given it, that the copy about to run supplies again (only names in ``files``, the list of that copy)."""
    import shlex

    again = [src for src, _dst in install_pairs(host)] + [f"{TLS_DIR}/{ORIGIN_NAME}.crt", f"{TLS_DIR}/{ORIGIN_NAME}.key"]
    own = [src for src in again if src in set(files)]
    return "\n".join(f"rm -f {shlex.quote(f'{work}/{src}')}" for src in own) or "true"


def replica_tls_files(work: str | Path) -> tuple[str, str] | None:
    """A replica's own certificate and key on THIS host (``tls/canon-replica.*``), when both stand there."""
    crt, key = Path(work) / TLS_DIR / f"{REPLICA_NAME}.crt", Path(work) / TLS_DIR / f"{REPLICA_NAME}.key"
    return (str(crt), str(key)) if crt.is_file() and key.is_file() else None


def public_fingerprint(path: str | Path) -> str:
    """sha256 of the PUBLIC key (SubjectPublicKeyInfo) of a PEM private key or certificate file; "" when the file
    is neither. Nothing of the private key is returned."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    try:
        raw = Path(path).read_bytes()
        if b"PRIVATE KEY-----" in raw:
            pub = serialization.load_pem_private_key(raw, password=None).public_key()
        elif b"BEGIN CERTIFICATE" in raw:
            pub = x509.load_pem_x509_certificate(raw).public_key()
        else:
            return ""
        return hashlib.sha256(pub.public_bytes(serialization.Encoding.DER,
                                               serialization.PublicFormat.SubjectPublicKeyInfo)).hexdigest()
    except Exception:  # noqa: BLE001 - not a key this function reads
        return ""


def _pki_of(work: Path) -> dict:
    try:
        pki = json.loads((work / "prep_info.json").read_text(encoding="utf-8"))["pki"]
    except (OSError, ValueError, KeyError) as exc:
        raise _refuse(f"{work}/prep_info.json has no pki section: {exc}") from None
    for k in ("ca_cert_path", "ca_key_path"):
        if not pki.get(k) or not Path(str(pki[k])).is_file():
            raise _refuse(f"the run CA's {k} is not on this host (issue on the ceremony host)")
    if not pki.get("run_genesis_digest_hex"):
        raise _refuse("prep_info.json does not name the run (pki.run_genesis_digest_hex)")
    return pki


def issue_host(work: str | Path, name: str, addresses: list[str], corpus: str = "", *, replace: bool = False) -> dict:
    """On the ceremony host, after the ceremony: the certificates of ONE host. A host that joins (a replacement
    host) gets its pairs under ``hosts/<name>/``; a host that has its own keeps them unless ``replace`` (a lost key,
    or the renewal of a pair before its certificate ends: 365 days from its issue). The ceremony host's own client
    pair is issued again where it stands (the standard path). ``corpus='origin'`` issues the ORIGIN's pair again,
    only with ``replace``, only for the host `prepare` was told is the origin, with the addresses it was told
    (learners are told the origin's addresses by the run: a new origin is a new ceremony). `distribute --host`
    then carries a host's new pairs to it; a server reads its certificate when it starts.
    Returns {control_client, corpus_replica?, corpus_origin?}: paths and certificate digests of what was issued."""
    work = Path(work).resolve()
    if not per_host(work):
        raise _refuse("this ceremony tree was made without per-host certificates: its hosts share one client key")
    pki = _pki_of(work)
    rec = pki.get("host_certs") if isinstance(pki.get("host_certs"), dict) else {"self": "", "hosts": {}}
    known = (rec.get("hosts") or {}).get(name) or {}
    if "origin" in corpus:
        if "origin" not in str(known.get("corpus", "")):
            raise _refuse(f"{name!r} is not the corpus origin `prepare` was told (a new corpus ORIGIN is a new ceremony input: "
                          "learners are told the origin's addresses by the run)")
        if not replace:
            raise _refuse("the origin's pair exists: say --replace to issue it again")
        addresses = list(known.get("addresses") or [])
    spec = validate_spec({"v": SCHEMA_V, "self": name, "hosts": [{"name": name, "addresses": list(addresses), "corpus": corpus}]})
    h = spec["hosts"][0]
    out: dict = {}
    is_self = bool(rec.get("self")) and name == rec["self"]
    cdir = work / CC_DIR if is_self else work / CC_DIR / HOSTS / name
    if replace or not (cdir / f"{CC_NAME}.key").is_file():
        if (cdir / f"{CC_NAME}.crt").is_file() and (work / CRL).is_file():
            # the pair this one replaces stops working at the store (a lost host still holds it)
            out["revoked"] = revoke_cert(work, pki, name, cdir / f"{CC_NAME}.crt", "replaced by a new pair")
        out["control_client"] = _issue(cdir, file_name=CC_NAME, common_name=f"{CC_NAME}-{name}", role="control_client",
                                       pki=pki, ips=["127.0.0.1"], dns=["localhost"], server=False)
    if "replica" in h["corpus"]:
        rdir = work / TLS_DIR / HOSTS / name
        if replace or not (rdir / f"{REPLICA_NAME}.key").is_file():
            ips, dns = _sans(h["addresses"])
            out["corpus_replica"] = _issue(rdir, file_name=REPLICA_NAME, common_name=f"{REPLICA_NAME}-{name}",
                                           role="corpus_replica", pki=pki, ips=ips, dns=dns, server=True)
            if is_self:
                _copy_pair(rdir, work / TLS_DIR, REPLICA_NAME)
    if "origin" in h["corpus"]:
        every = [a for n, x in sorted((rec.get("hosts") or {}).items()) if "origin" in str(x.get("corpus", "")) for a in x.get("addresses") or []]
        ips, dns = _sans(list(dict.fromkeys(every)))
        out["corpus_origin"] = _issue(work / TLS_DIR, file_name=ORIGIN_NAME, common_name=ORIGIN_NAME, role="corpus_origin", pki=pki,
                                      ips=ips, dns=dns, server=True)
    return out


def revoke_host(work: str | Path, name: str, certs: list[str] | None = None) -> list[dict]:
    """On the ceremony host: a host is lost or retired. Its control store client certificate, and every other
    certificate of the run CA named in ``certs`` (the store accepts ANY certificate of the run CA as a client, also a
    relay's, a home's, a voter's or a validator's TLS certificate, and a lost host holds those keys too:
    `fleetctl revoke-host-certs --host` lists them from the plan), is named in the run's revocation list. The
    voters refuse each at its next connection to the store; nothing else reads the list (a relay's certificate
    keeps serving the relay's own connections: the relay is replaced with a new key by `replace-host`)."""
    work = Path(work).resolve()
    if not per_host(work) or not (work / CRL).is_file():
        raise _refuse("this ceremony tree has no revocation list (it was made without per-host certificates, or before the "
                      "list existed: its voters were not started with one)")
    pki = _pki_of(work)
    rec = pki.get("host_certs") if isinstance(pki.get("host_certs"), dict) else {}
    if not _HOST.match(name):
        raise _refuse(f"host name {name!r}")
    crt = (work / CC_DIR if name == rec.get("self") else work / CC_DIR / HOSTS / name) / f"{CC_NAME}.crt"
    role_crts = sorted((work / CC_DIR / ROLE_DIR / name).glob("role-*.crt")) if (work / CC_DIR / ROLE_DIR / name).is_dir() else []
    paths = ([crt] if crt.is_file() else []) + role_crts + [Path(c) for c in certs or []]
    paths = list(dict.fromkeys(p.resolve() for p in paths))
    if not paths:
        raise _refuse(f"no client certificate of a host named {name!r} in this tree and no --cert given")
    for p in paths:                      # every file is judged before anything is listed
        _run_leaf(pki, p)
    return [revoke_cert(work, pki, name, p, "host lost or retired") for p in paths]


def issue_standby_cert(work: str | Path, name: str, addresses: list[str]) -> dict:
    """Issue a store_voter TLS pair for the non-voting standby store member (e.g. standby-0) on the ceremony host
    and record it under ``prep_info.json['pki']['etcd_voters'][name]`` so role_exec finds it like any voter."""
    work = Path(work).resolve()
    pki = _pki_of(work)
    ips, dns = _sans(list(dict.fromkeys(a.strip() for a in addresses if a.strip())))
    got = _issue(work / "pki" / "etcd_voters", file_name=name, common_name=name, role="store_voter", pki=pki,
                 ips=ips, dns=dns, server=True)
    prep_path = work / "prep_info.json"
    if prep_path.is_file():
        prep = json.loads(prep_path.read_text(encoding="utf-8"))
        prep.setdefault("pki", {}).setdefault("etcd_voters", {})[name] = got
        tmp = prep_path.with_name(prep_path.name + ".tmp")
        tmp.write_text(json.dumps(prep, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, prep_path)
    return got


def spec_of_plan(plan: dict, addresses: dict[str, list[str]]) -> dict:
    """The file for ``prepare`` from a kit plan: every planned host, the ceremony host as ``self``."""
    kinds: dict[str, set] = {}
    for d in plan["dist"]:
        kinds.setdefault(d["host"], set()).add(d["kind"])
    hosts = []
    for name in sorted(plan["hosts"]):
        k = kinds.get(name, set())
        corpus = "+".join(x for x in ("origin", "replica") if x in k)
        hosts.append({"name": name, "addresses": list(addresses.get(name) or []), "corpus": corpus})
    return validate_spec({"v": SCHEMA_V, "self": plan["ceremony"], "hosts": hosts})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("issue", help="on the ceremony host: the certificates of one host that joins later")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--addresses", default="", help="comma separated (a corpus replica's certificate names them)")
    p.add_argument("--corpus", default="", choices=["", "replica", "origin", "origin+replica"],
                   help="origin: only with --replace, only for the origin `prepare` was told, with its addresses")
    p.add_argument("--replace", action="store_true", help="issue again for a host that has its own (its old key is lost)")
    p = sub.add_parser("revoke", help="on the ceremony host: the store refuses this host's client certificate from now on")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--cert", action="append", default=[], help="another certificate of the run CA whose key that host held (repeat)")
    p = sub.add_parser("install", help="on a host: put its own pairs at the standard paths")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--host", required=True)
    p = sub.add_parser("standby-cert", help="on the ceremony host: issue a store TLS pair for the standby store member")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--name", default="standby-0")
    p.add_argument("--addresses", required=True, help="comma separated private IP and standby DNS hostname")
    a = ap.parse_args(argv)
    if a.cmd == "standby-cert":
        got = issue_standby_cert(a.work_dir, a.name, [x for x in a.addresses.split(",") if x.strip()])
        print("STANDBY_CERT_ISSUED " + json.dumps({"name": a.name, "cert_path": got["cert_path"], "key_path": got["key_path"]}, sort_keys=True))
        return 0
    if a.cmd == "issue":
        got = issue_host(a.work_dir, a.host, [x for x in a.addresses.split(",") if x.strip()], a.corpus, replace=a.replace)
        gone = got.pop("revoked", None)
        if gone:
            print(f"HOST_CERT_REVOKED host={gone['host']} serial={gone['serial_hex']} ({gone['why']}; `fleetctl distribute` carries "
                  "the list to the voters' hosts)")
        print("HOST_CERTS_ISSUED " + json.dumps({k: {"cert_path": v["cert_path"], "cert_sha256_hex": v["cert_sha256_hex"]}
                                                 for k, v in got.items()}, sort_keys=True))
        return 0
    if a.cmd == "revoke":
        for gone in revoke_host(a.work_dir, a.host, a.cert):
            print(f"HOST_CERT_REVOKED host={gone['host']} serial={gone['serial_hex']}")
        print("HOST_CERTS_REVOKED (`fleetctl distribute` carries the list to the voters' hosts; a voter on THIS host reads it already)")
        return 0
    print("HOST_CERTS_INSTALLED " + json.dumps(install(a.work_dir, a.host)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
