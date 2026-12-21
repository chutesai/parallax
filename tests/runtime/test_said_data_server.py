"""Audit 3.2 place 12: the corpus server.  ``/healthz`` answers ``{"ok":true}`` whatever the
state of the member store it authenticates against or of the origin a replica reads from, and
nothing the server refused was written anywhere.  ``/healthz`` is left as it is (launch tools
wait on it); beside it ``/healthz/deep`` says what the server last saw of its two dependencies
(how long ago the member store answered or failed; how long ago the origin answered or failed)
and answers 503 when the newest of either is a failure; every answer of 400 or above is counted by
code and reason and said with the caller's address.  A real origin and a real replica over TLS;
the learner, the stranger and the health reader are separate clients."""
from __future__ import annotations

import http.client
import json
import logging
import os
import ssl
import time
from pathlib import Path

import pytest

from mesh.data.canon_server import CanonAsyncServer, CanonReplicaStore, FleetMemberAuthenticator, serve_canon
from mesh.data.canon_stream import CanonBlockHttpError, CanonHttpClient
from mesh.runtime.said import parse_line
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from tests.data.test_canon_two_host_auth_and_outage import _setup_corpus, _signer_for


def _plain_get(host: str, port: int, path: str):
    """An HTTPS GET with no learner signature (an operator's curl -k)."""
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    conn = http.client.HTTPSConnection(host, port, timeout=10.0, context=ctx)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8") or "{}")
    finally:
        conn.close()


def _rows(caplog):
    return [r for r in (parse_line(rec.getMessage()) for rec in caplog.records) if r is not None]


def test_deep_health_tells_the_truth_and_refusals_are_said(tmp_path: Path, caplog):
    env = _setup_corpus(tmp_path)
    node_seed, replica_seed, rogue_seed = os.urandom(32), os.urandom(32), os.urandom(32)
    node_pub, replica_pub = envelope.pubkey_of_seed(node_seed), envelope.pubkey_of_seed(replica_seed)
    node_pid, replica_pid = ids.participant_id(node_pub), ids.participant_id(replica_pub)
    store_state = {"down": False}

    def lookup(p: str, i: int):
        if store_state["down"]:
            raise DynError(D.RETRY_UNAVAILABLE, "simulated member store outage")
        return node_pub if (p, i) == (node_pid, 1) else None

    origin = serve_canon(
        env["canon_root"], env["manifest_path"], signed_manifest_path=env["signed_path"],
        control_pubkey=env["control_pub"], val_dir=env["val_dir"], cidx_cache_dir=env["cidx_dir"],
        host="127.0.0.1", port=0, tls_cert=env["cert"], tls_key=env["key"],
        authenticator=FleetMemberAuthenticator(binding=env["binding"], pubkey_lookup=lookup,
                                               extra_allowed={(replica_pid, 1): replica_pub}, cache_ttl_s=0.1))
    oh, op = origin.start_background()
    rep_store = CanonReplicaStore(f"https://{oh}:{op}", tmp_path / "replica_cache",
                                  auth_signer=_signer_for(replica_seed, env["binding"]), upstream_tls_sha256=env["tls_sha"])
    replica = CanonAsyncServer(
        "127.0.0.1", 0, rep_store, ssl_context=origin.ssl_context,
        authenticator=FleetMemberAuthenticator(binding=env["binding"], upstream_auth_lookup=rep_store.lookup_member_pubkey,
                                               cache_ttl_s=0.1))
    rh, rp = replica.start_background()
    origin_open = True
    try:
        learner_o = CanonHttpClient([f"https://{oh}:{op}"], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        learner_r = CanonHttpClient([f"https://{rh}:{rp}"], auth_signer=_signer_for(node_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        rogue = CanonHttpClient([f"https://{rh}:{rp}"], auth_signer=_signer_for(rogue_seed, env["binding"]), tls_cert_sha256=env["tls_sha"])
        with caplog.at_level(logging.WARNING, logger="mesh.data.canon_server"):
            # before any learner: nothing known, and the page says so
            code, page = _plain_get(oh, op, "/healthz/deep")
            assert code == 200 and page["ok"] is True and page["member_store"]["state"] == "not_seen"
            assert learner_o.get("/v1/block/fwhq_sel/0")[0] == 200
            assert learner_r.get("/v1/block/fwhq_sel/0")[0] == 200
            code, page = _plain_get(oh, op, "/healthz/deep")
            assert code == 200 and page["ok"] is True and page["role"] == "origin"
            assert page["member_store"]["state"] == "answering" and page["member_store"]["last_ok_age_s"] < 30
            code, page = _plain_get(rh, rp, "/healthz/deep")
            assert code == 200 and page["role"] == "replica" and page["upstream"]["state"] == "answering"

            for _ in range(3):                                   # a stranger: refused, said once
                with pytest.raises(DynError):
                    rogue.get("/v1/block/fwhq_sel/0")

            store_state["down"] = True                           # the member store stops answering
            time.sleep(0.15)
            with pytest.raises(CanonBlockHttpError):
                learner_o.get("/v1/block/fwhq_sel/1")
            assert _plain_get(oh, op, "/healthz") == (200, {"ok": True})        # unchanged, and blind
            code, page = _plain_get(oh, op, "/healthz/deep")
            assert code == 503 and page["ok"] is False and page["member_store"]["state"] == "failing", page
            assert page["refused"]["http"]["503:RETRY_UNAVAILABLE"] >= 1

            store_state["down"] = False
            assert learner_o.get("/v1/block/fwhq_sel/1")[0] == 200
            assert _plain_get(oh, op, "/healthz/deep")[1]["ok"] is True

            origin.server_close()                                # the origin is gone
            origin_open = False
            time.sleep(0.15)
            with pytest.raises(Exception):
                learner_r.get("/v1/block/owm/5")                 # not in the replica's cache
            assert _plain_get(rh, rp, "/healthz") == (200, {"ok": True})
            code, page = _plain_get(rh, rp, "/healthz/deep")
            assert code == 503 and page["ok"] is False and page["upstream"]["state"] == "failing", page
            assert page["upstream"]["last_error_age_s"] < 30

        rows = _rows(caplog)
        strangers = [r for r in rows if r["reason"] == "401:REFUSED_AUTH"]
        assert len(strangers) == 1 and strangers[0]["who"] == "127.0.0.1" and strangers[0]["role"] == "data_server", rows
        assert any(r["reason"] == "503:RETRY_UNAVAILABLE" for r in rows), rows
    finally:
        replica.server_close()
        if origin_open:
            origin.server_close()
