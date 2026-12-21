"""Audit 3.2 place 13: what the admission coordinator and the validators' signers refuse (a bad
request, a full class, a rate limit, no quorum) and a signer the coordinator cannot reach are
counted by reason, said in the service's log with the caller's address (or the signer's address),
and shown on /stats.  Three real signer servers and a real coordinator server in this process,
asked over HTTP by the test as a separate client; the store is the one of the neighbouring test."""
from __future__ import annotations

import base64
import json
import logging
import urllib.error
import urllib.request

from mesh.control import open_admission as OA, schema as S
from mesh.runtime.said import parse_line
from tests.runtime.test_open_admission_limits_and_service_m3 import _MemStore, _make_ro_and_table


def _ask(url: str, path: str, payload=None):
    req = urllib.request.Request(
        f"{url}{path}", data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _rows(caplog, role):
    out = []
    for rec in caplog.records:
        got = parse_line(rec.getMessage())
        if got is not None and got["role"] == role:
            out.append(got)
    return out


def test_admission_refusals_and_an_unreachable_signer_are_said_and_on_stats(caplog):
    from mesh.control import validator_admission_service as VAS

    ro, table, vseeds = _make_ro_and_table(max_nodes=2, class_limits={"spark-gb10-128": 1, "m5max-128": 2})
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    signers, urls = [], []
    for vid, seed in sorted(vseeds.items()):
        srv = VAS.start_validator_signer_server(host="127.0.0.1", port=0, validator_id=vid, validator_seed=seed,
                                                run_object=ro, store=store, partition=part)
        signers.append(srv)
        urls.append(f"http://127.0.0.1:{srv.server_port}")
    coord = VAS.DistributedAdmissionCoordinator(
        run_object=ro, capability_table=table, store=store, validator_urls=urls, partition=part,
        rate_limit_per_source_s=100.0, rate_limit_burst=20, coordinator_seed=bytes([0x55]) * 32)
    coord_srv = VAS.start_coordinator_server(host="127.0.0.1", port=0, coordinator=coord)
    coord_url = f"http://127.0.0.1:{coord_srv.server_port}"

    def admit(seed_byte: int, cls: str):
        raw = OA.build_admission_request(run_object=ro, node_seed=bytes([seed_byte]) * 32, capacity_class=cls)
        return _ask(coord_url, "/admit", {"admission_request_b64": base64.b64encode(raw).decode("ascii")})

    try:
        with caplog.at_level(logging.WARNING, logger="mesh.control.validator_admission_service"):
            for _ in range(3):                                   # no proof of possession: refused
                code, body = _ask(coord_url, "/admit", {"node_pubkey_hex": "00" * 32, "capacity_class": "spark-gb10-128"})
                assert code == 403 and body["ok"] is False
            assert admit(0x91, "spark-gb10-128")[0] == 200
            code, body = admit(0x92, "spark-gb10-128")           # the class is full
            assert code == 403 and body["status"] == "REFUSED_CAPACITY", body
            # a signer asked directly by something that is not the coordinator
            code, _body = _ask(urls[0], "/sign_admit", {"x": 1})
            assert code >= 400
            signers[2].shutdown(); signers[2].server_close()     # one signer gone: quorum still signs
            assert admit(0x93, "m5max-128")[0] == 200
            code, stats = _ask(coord_url, "/stats")
            signer_code, signer_stats = _ask(urls[0], "/stats")
        assert code == 200 and signer_code == 200

        rows = _rows(caplog, "admission_coordinator")
        by_reason = {}
        for r in rows:
            by_reason.setdefault((r["place"], r["reason"]), []).append(r)
        first = [k for k in by_reason if k[0] == "http" and k[1].startswith("403")]
        assert len(first) >= 2, by_reason                         # the bad request and the full class: two reasons
        assert all(len(v) == 1 for v in by_reason.values()), by_reason   # three bad requests: one line
        assert any(k[1].startswith("403:REFUSED_CAPACITY") for k in first), first
        assert all(r["who"] == "127.0.0.1" for k in first for r in by_reason[k]), by_reason
        gone = [r for (place, _reason), v in by_reason.items() if place == "signer_call" for r in v]
        assert gone and gone[0]["who"] == urls[2], by_reason      # the unreachable signer is named
        # /stats carries the same counters
        said = stats["said"]
        assert sum(n for reason, n in said["http"].items() if reason.startswith("403")) == 4
        assert sum(said["signer_call"].values()) >= 1
        signer_rows = _rows(caplog, "admission_signer")
        assert len(signer_rows) >= 1 and signer_rows[0]["who"] == "127.0.0.1"
        assert sum(signer_stats["said"]["http"].values()) >= 1
    finally:
        coord_srv.shutdown(); coord_srv.server_close()
        for srv in signers:
            try:
                srv.shutdown(); srv.server_close()
            except Exception:
                pass
