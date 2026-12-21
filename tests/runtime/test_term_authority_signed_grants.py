"""Lease terms granted outside the relay: two homes never hold one term for one fragment.

Sealed ``legacy_trunk_home.signed_terms`` (mesh/runtime/trunk_term_grant.py). Everything here is
real and separate: the control store binary (three members), three validators each in its OWN
process with a seed only that process ever reads, trunk homes each in their own process claiming
with their own key, and a compromised relay in its own process holding what a relay holds (a relay
key, store credentials, the validators' addresses, every public grant, captured claims) and
neither a home key nor a validator key. This file starts processes, reads what they print and the
store, and verifies grants with the same function a relay or learner would use. It signs no grant.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mesh.control import open_admission as OA
from mesh.control.client import EtcdControlStore
from mesh.runtime import trunk_term_grant as TG
from mesh.wire import cbor
from mesh.wire.status import DynError

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN_ID = "7e" * 16
HOLDERS = (101, 102, 103)


def _etcd_bin() -> str | None:
    for cand in (os.environ.get("DYN_ETCD_BIN", ""),
                 "/opt/parallax/mesh/_tools/etcd/etcd-v3.5.17-darwin-arm64/etcd",
                 shutil.which("etcd") or ""):
        if cand and Path(cand).is_file():
            return cand
    return None


def _env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


class World:
    def __init__(self, tmp_path: Path, *, threshold: int = 2, run_id: str = RUN_ID, home_seeds: dict | None = None,
                 n_fragments: int = 24, sealed: bool = True):
        from ops.launch.fine3.local_env import ProcessTable, _allocate, start_local_etcd

        etcd_bin = _etcd_bin()
        if not etcd_bin:
            pytest.skip("control store binary not found")
        os.environ["DYN_ETCD_BIN"] = etcd_bin
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.tmp = tmp_path
        self.run_id = run_id
        self.table = ProcessTable(track_descendants=True)
        self.signers: dict[str, subprocess.Popen] = {}
        self.urls: dict[str, str] = {}
        try:
            etcd = start_local_etcd(tmp_path / "etcd", self.table, deadline_s=30.0,
                                    client_ports=_allocate("127.0.0.1", 3))
            self.endpoints = ",".join(etcd["endpoints"])
            self.store = EtcdControlStore(etcd["endpoints"], expected_cluster_id=int(etcd["cluster_id_hex"], 16))
            # each validator makes its own key in its own process; only the public half comes back
            pubs = {}
            for i in range(3):
                vid = f"val-{i}"
                out = subprocess.run([sys.executable, str(HERE / "_term_signer_proc.py"), "keygen",
                                      str(tmp_path / vid)], env=_env(), capture_output=True, text=True, timeout=60)
                assert out.returncode == 0, out.stderr[-2000:]
                pubs[vid] = bytes.fromhex(out.stdout.strip())
            # the homes' keys: one file per home, read only by that home's process (and by this file where
            # it stands in for a relay that CAPTURED a claim in transit)
            self.home_seed_files, self.home_pubs = {}, {}
            for h in (home_seeds or dict.fromkeys(HOLDERS)):
                seed = (home_seeds or {}).get(h) or os.urandom(32)
                path = tmp_path / f"home-{h}.seed"
                path.write_bytes(seed)
                self.home_seed_files[h], self.home_pubs[h] = path, OA.public_from_seed(seed)
            self.ro = {
                "v": 1, "run_id": run_id, "run_genesis_id": "2" * 64, "lineage_id": "3" * 64,
                "allowed_capacity_classes": ["spark-gb10-128"],
                "open_admission": {
                    "v": 1, "enabled": True,
                    "validators": [{"validator_id": v, "pubkey": pubs[v]} for v in sorted(pubs)],
                    "quorum_threshold": int(threshold), "default_record_ttl_ms": 3_600_000,
                    "max_record_ttl_ms": 86_400_000, "require_attestation": False,
                    "attestation_allowlist_mode": "validator_signed",
                },
                "capability_limits": {"v": 3, "classes": {"spark-gb10-128": {"max_tokens_per_step": 16384, "owner_eligible": True}}},
                "legacy_trunk_home": {
                    "v": 1, "run_id": run_id, "relays": ["10.0.0.1:9500", "10.0.0.2:9500"], "n_fragments": n_fragments,
                    "home_pubkeys": {str(h): self.home_pubs[h].hex() for h in self.home_pubs},
                    **({"signed_terms": True} if sealed else {}),
                },
            }
            self.ro_path = tmp_path / "run_object.cbor"
            self.ro_path.write_bytes(cbor.encode(self.ro))
            if 2 * threshold > 3 and sealed:
                for vid in sorted(pubs):
                    self.operator_floor(vid, 0)            # the genesis step: "nothing was granted yet"
                    self.start_signer(vid)
        except BaseException:
            self.close()
            raise

    def restart_store(self, *, lose_data: bool = False) -> None:
        """Stop every member of the control store (each by its own process handle) and start it again
        with the command line it was started with; ``lose_data`` empties every member's data directory
        in between (the whole store is lost and a new, empty one answers at the same addresses)."""
        members = [r for r in self.table.records if str(r["argv0"]).endswith("etcd") and r["proc"].poll() is None]
        assert len(members) == 3, [r["argv0"] for r in self.table.records]
        argvs = []
        for rec in members:
            # -ww: the whole command line. Without it the ps of Linux cuts the line at 80 columns when its
            # output is not a terminal, and the data directory read from it was a cut path.
            out = subprocess.run(["ps", "-ww", "-o", "args=", "-p", str(rec["pid"])], capture_output=True, text=True)
            argvs.append(out.stdout.strip().split())
        try:
            self.store.close()
        except Exception:  # noqa: BLE001
            pass
        for rec in members:
            rec["proc"].terminate()
        for rec in members:
            rec["proc"].wait(timeout=30)
        if lose_data:
            for argv in argvs:
                shutil.rmtree(argv[argv.index("--data-dir") + 1])
        for argv in argvs:
            log = open(argv[argv.index("--data-dir") + 1] + ".restart.log", "ab")
            proc = subprocess.Popen(argv, stdout=log, stderr=log)
            self.table.add(proc, argv, "etcd-restarted")
        self.store = EtcdControlStore(self.endpoints.split(","), timeout=5.0)
        deadline = time.time() + 60
        while True:
            try:
                self.store.get(f"/{self.run_id}/probe")
                return
            except Exception:  # noqa: BLE001 - not up yet
                if time.time() > deadline:
                    raise
                time.sleep(0.5)

    def operator_floor(self, vid: str, floor: int) -> None:
        """The operator's step for a validator whose record file is gone: a floor file (run as its own
        process, like every step that touches a validator's directory)."""
        out = subprocess.run([sys.executable, str(HERE / "_term_signer_proc.py"), "floor", str(self.tmp / vid),
                              str(self.ro_path), str(int(floor))], env=_env(), capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr[-2000:]

    def captured_claim(self, holder: int, fragment: int, term: int) -> tuple[str, str]:
        """A claim of ``holder`` as a relay would have captured it on the wire: (payload hex, signature hex)."""
        payload = cbor.encode(TG.build_payload(self.ro, fragment=fragment, term=term, holder_id=holder,
                                               home_pubkey=self.home_pubs[holder]))
        return payload.hex(), TG.sign_claim(self.home_seed_files[holder].read_bytes(), payload).hex()

    def start_signer(self, vid: str) -> None:
        proc = subprocess.Popen(
            [sys.executable, str(HERE / "_term_signer_proc.py"), "serve", str(self.tmp / vid), vid,
             str(self.ro_path), self.endpoints],
            env=_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.table.add(proc, ["term-signer", vid], f"term-signer-{vid}")
        line = proc.stdout.readline()
        assert line.startswith("URL "), (line, proc.stderr.read()[-2000:] if proc.poll() is not None else "")
        self.signers[vid], self.urls[vid] = proc, line.split()[1]

    def stop_signer(self, vid: str) -> None:
        proc = self.signers.pop(vid)
        proc.stdin.close()
        proc.wait(timeout=20)
        self.urls.pop(vid)

    def url_list(self) -> str:
        return ",".join(self.urls[v] for v in sorted(self.urls))

    def homes(self, holders, fragments, rounds: int = 1, *, endpoints: str | None = None, timeout: float = 240.0):
        """Start one home process per holder at the same instant; return every line each printed."""
        start_at = time.time() + 2.0
        procs = {
            h: subprocess.Popen(
                [sys.executable, str(HERE / "_term_home_proc.py"), str(self.ro_path), endpoints or self.endpoints,
                 str(h), str(self.home_seed_files[h]), self.url_list(), ",".join(str(f) for f in fragments),
                 str(rounds), repr(start_at)],
                env=_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for h in holders
        }
        out = {}
        for h, proc in procs.items():
            self.table.add(proc, ["term-home", str(h)], f"term-home-{h}")
        for h, proc in procs.items():
            stdout, stderr = proc.communicate(timeout=timeout)
            assert proc.returncode == 0, stderr[-3000:]
            out[h] = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        return out

    def home(self, holder: int, fragment: int) -> dict:
        got = self.homes([holder], [fragment])[holder]
        assert len(got) == 1
        return got[0]

    def relay_attacker(self, fragment: int, mode: str, *args) -> dict:
        out = subprocess.run(
            [sys.executable, str(HERE / "_term_relay_attacker.py"), str(self.ro_path), self.endpoints,
             self.url_list(), str(fragment), mode, *[str(a) for a in args]],
            env=_env(), capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr[-3000:]
        return json.loads(out.stdout.strip().splitlines()[-1])

    def logged(self, fragment: int) -> list[dict]:
        rows, _ = self.store.range_prefix(f"/{self.run_id}/trunk/term_grant_log/{int(fragment)}/")
        return [TG.verify_grant(bytes(r.value), self.ro, fragment=fragment) for r in rows]

    def close(self) -> None:
        for proc in list(self.signers.values()):
            try:
                proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.store.close()
        except Exception:  # noqa: BLE001
            pass
        self.table.close()


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    try:
        yield w
    finally:
        w.close()


def _holders_by_term(ro, lines_by_home, logged) -> dict[tuple[int, int], set[int]]:
    """(fragment, term) -> every holder any quorum-valid grant names. Each grant is verified here."""
    seen: dict[tuple[int, int], set[int]] = {}
    for lines in lines_by_home.values():
        for line in lines:
            if "raw" in line:
                g = TG.verify_grant(bytes.fromhex(line["raw"]), ro, fragment=line["fragment"])
                assert g["term"] == line["term"] and g["holder_id"] == line["holder_id"]
                seen.setdefault((g["fragment"], g["term"]), set()).add(g["holder_id"])
    for g in logged:
        seen.setdefault((g["fragment"], g["term"]), set()).add(g["holder_id"])
    return seen


def test_three_homes_racing_for_the_same_fragments_never_share_a_term(world):
    fragments = list(range(6))
    out = world.homes(HOLDERS, fragments, rounds=5)
    logged = [g for f in fragments for g in world.logged(f)]
    by_term = _holders_by_term(world.ro, out, logged)
    shared = {k: v for k, v in by_term.items() if len(v) != 1}
    assert not shared, f"one term, two homes: {shared}"
    granted = sum(1 for lines in out.values() for line in lines if "raw" in line)
    assert granted >= len(fragments) * len(HOLDERS), out            # every home got terms; none was starved out
    for f in fragments:
        terms = sorted(t for (ff, t) in by_term if ff == f)
        assert len(terms) >= len(HOLDERS), (f, terms)               # the homes really took the fragment from each other
        cur, _raw, _mod = TG.read_grant(world.store, world.ro, f)
        assert cur is not None and cur["term"] == max(terms), (f, cur, terms)   # the store's row is the newest grant
        # the validators agree with the row: the home it names keeps its term on a restart
        again = world.home(cur["holder_id"], f)
        assert again.get("term") == cur["term"], again


def test_a_compromised_relay_cannot_obtain_a_term_for_any_home(world):
    f = 3
    first = world.home(101, f)
    assert first["term"] == 1 and first["holder_id"] == 101
    got = world.relay_attacker(f, "claim", 102, 2)
    for name in ("own_key_as_home", "sealed_key_relay_signature", "unsealed_holder"):
        assert [r["code"] for r in got[name]] == [409, 409, 409], (name, got[name])
        assert all("sig_b64" not in r["body"] for r in got[name])
    # nothing the relay asked was recorded by a validator: the next honest claim gets exactly the next term
    second = world.home(102, f)
    assert second["term"] == 2 and second["holder_id"] == 102
    # a captured claim replayed after the holder was deposed is refused by every validator
    payload = TG.build_payload(world.ro, fragment=f, term=1, holder_id=101, home_pubkey=world.home_pubs[101])
    old = cbor.decode(bytes.fromhex(first["raw"]), max_size=8192)["payload"]
    assert set(old) == set(payload)
    old_cbor = cbor.encode(old)
    captured_sig = TG.sign_claim(world.home_seed_files[101].read_bytes(), old_cbor)   # what the relay saw on the wire
    replay = world.relay_attacker(f, "replay_claim", old_cbor.hex(), captured_sig.hex())
    assert [r["code"] for r in replay["replay"]] == [409, 409, 409], replay
    assert {(g["term"], g["holder_id"]) for g in world.logged(f)} == {(1, 101), (2, 102)}


def test_rows_a_relay_writes_to_the_store_are_not_terms(world):
    f = 4
    g1 = world.home(101, f)
    g2 = world.home(102, f)
    assert (g1["term"], g2["term"]) == (1, 2)
    book = TG.GrantBook(world.ro)                    # a relay or learner that has followed the fragment
    book.offer(bytes.fromhex(g1["raw"]))
    book.offer(bytes.fromhex(g2["raw"]))
    pub101, pub102 = world.home_pubs[101], world.home_pubs[102]

    def reader_view():
        fresh = TG.GrantBook(world.ro)               # a process that starts now and only has the store
        fresh.refresh_from_store(world.store, f)
        book.refresh_from_store(world.store, f)
        return fresh

    # an unsigned row and a row signed by the relay's key under validators' names, both naming home 101 at term 2
    for kind in ("unsigned", "self_signed"):
        assert world.relay_attacker(f, "write_rows", kind, 101, 2)["written"] is True
        fresh = reader_view()
        assert fresh.term(f) == 0 and not fresh.allows(f, 2, pub101)       # proves nothing to anyone
        assert book.term(f) == 2 and book.allows(f, 2, pub102) and not book.allows(f, 2, pub101)
    # the genuine older grant put back over the newer one (a rollback), then the row deleted
    assert world.relay_attacker(f, "write_rows", "rollback", 101, 1, g1["raw"])["written"] is True
    fresh = reader_view()
    assert fresh.term(f) == 1 and fresh.allows(f, 1, pub101) and not fresh.allows(f, 2, pub101)
    assert book.term(f) == 2 and book.holder(f) == (102, pub102)           # a reader never goes back
    # the deposed home restarts on the rolled-back row: the validators tell it a higher term exists, so it
    # does not go on at term 1; it has to claim above the term its successor holds
    back = world.home(101, f)
    assert back.get("term") == 3 and back["holder_id"] == 101, back
    assert world.relay_attacker(f, "write_rows", "delete", 101, 1)["written"] is True
    nxt = world.home(102, f)
    assert nxt.get("term") == 4, nxt                                       # not 1: the validators remember
    by_term = _holders_by_term(world.ro, {0: [g1, g2, back, nxt]}, world.logged(f))
    assert by_term == {(f, 1): {101}, (f, 2): {102}, (f, 3): {101}, (f, 4): {102}}
    # a record signed at a term nobody was granted (what a lying relay would report as the head) is believed by no reader
    book.offer(bytes.fromhex(back["raw"]))
    book.offer(bytes.fromhex(nxt["raw"]))
    assert not book.allows(f, 7, pub101) and not book.allows(f, 4, pub101) and book.allows(f, 4, pub102)
    assert book.allows(f, 1, pub101) and book.allows(f, 3, pub101) and not book.allows(f, 3, pub102)
    assert book.conflicts == 0


def test_validators_restarted_and_the_store_row_deleted_still_refuse_the_term_again(world):
    f = 5
    g1 = world.home(101, f)
    assert g1["term"] == 1
    for vid in ("val-0", "val-1", "val-2"):
        world.stop_signer(vid)
    for vid in ("val-0", "val-1", "val-2"):
        world.start_signer(vid)
    assert world.relay_attacker(f, "write_rows", "delete", 101, 1)["written"] is True
    rows, _ = world.store.range_prefix(f"/{RUN_ID}/trunk/term_grant/{f}")
    assert not [r for r in rows if r.key.rstrip("/").endswith(f"term_grant/{f}")]      # the row is really gone
    g2 = world.home(102, f)
    assert g2.get("term") == 2 and g2["holder_id"] == 102, g2          # term 1 is never handed out a second time
    # with only one validator answering there is no term at all (and nothing is minted locally)
    world.stop_signer("val-1")
    world.stop_signer("val-2")
    none = world.home(103, f)
    assert "error" in none and "raw" not in none and "no term grant" in none["error"], none
    cur, _raw, _mod = TG.read_grant(world.store, world.ro, f)
    assert cur["term"] == 2 and cur["holder_id"] == 102


def test_no_term_while_the_control_store_does_not_answer(world):
    out = world.homes([101], [6], endpoints="http://127.0.0.1:9")[101]
    assert len(out) == 1 and "error" in out[0] and "raw" not in out[0], out
    assert world.logged(6) == []


def test_a_threshold_that_is_not_a_majority_is_refused_everywhere(tmp_path):
    w = World(tmp_path, threshold=1)
    try:
        with pytest.raises(DynError, match="majority"):
            TG.GrantBook(w.ro).offer(b"\xa0")
        with pytest.raises(DynError, match="majority"):
            TG.claim(w.store, w.ro, fragment=0, holder_id=101, home_seed=w.home_seed_files[101].read_bytes(), ask=[])
        proc = subprocess.run([sys.executable, str(HERE / "_term_signer_proc.py"), "serve", str(tmp_path / "val-0"),
                               "val-0", str(w.ro_path), w.endpoints], env=_env(), capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=60)
        assert proc.returncode != 0 and "majority" in proc.stderr       # a validator will not start as a term signer
    finally:
        w.close()


def test_the_sealed_key_is_off_by_default_and_needs_the_sealed_home_keys(world):
    from mesh.control import trunk_authority

    assert "signed_terms" in trunk_authority._OPTIONAL_CONFIG_KEYS
    assert TG.enabled(world.ro)
    plain = dict(world.ro, legacy_trunk_home={k: v for k, v in world.ro["legacy_trunk_home"].items() if k != "signed_terms"})
    assert not TG.enabled(plain)
    with pytest.raises(DynError):
        TG.GrantBook(plain)
    with pytest.raises(DynError):
        TG.claim(world.store, plain, fragment=0, holder_id=101, home_seed=world.home_seed_files[101].read_bytes(), ask=[])
    with pytest.raises(DynError, match="home_pubkeys"):
        TG.validate_sealed({"signed_terms": True})
    with pytest.raises(DynError):
        TG.validate_sealed({"signed_terms": False, "home_pubkeys": {"101": "00" * 32}})
    TG.validate_sealed(world.ro["legacy_trunk_home"])
