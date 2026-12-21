"""The tokens of a signed data span, read from a corpus server (the spot validator's loader).

A span (`mesh/guards/spot_span.py`) names grants by the data authority's range id. For each one this
loader takes the grant's record from the control store (the authority's own rows: which member, epoch,
ranks, block indices, tokens per part), turns it into parts with the manifest's own function
(`CanonManifestStore.parts`, as the learner's data client does), fetches every block from a corpus server
over the learners' authenticated read, and VERIFIES it against the signed manifest with the stream's own
method (`CanonFleetStream._fetch_and_verify_block`: frame, decompression, commitment and proof, the
recomputed block coordinate, the keyed rotation of the documents). Nothing of that method is copied: a
stream object is constructed and never started, and only that method of it is called.

The reader has its own key (32 byte seed); the corpus origin must list its public key
(`canon_server --allow-pubkey-file`; the launch kit adds every `<work>/keys/canon-allow-*.pub`).

    blocks = CorpusBlocks.from_work_dir(work, seed_file=<key>)       trusted host with the run's work directory
    parts = blocks.blocks_of(range_id)       -> list of 1-D uint32 arrays, one per part of the grant, in order
    batches = spot_span.pack_span(span, blocks.blocks_of)
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


class CorpusUnavailable(Exception):
    """The grant's record or one of its blocks could not be had (a replay then answers `could_not_replay`,
    which strikes nobody)."""


def write_reader_key(seed_file: str | Path, pub_file: str | Path) -> str:
    """A new reader key: the seed stays in `seed_file` (mode 600), the public key goes to `pub_file` for
    the corpus origin's allow list. Returns the reader's participant id."""
    from nacl.signing import SigningKey

    from mesh.wire import ids

    seed = os.urandom(32)
    sp = Path(seed_file)
    sp.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(sp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(seed)
    pub = bytes(SigningKey(seed).verify_key)
    Path(pub_file).parent.mkdir(parents=True, exist_ok=True)
    Path(pub_file).write_bytes(pub)
    return ids.participant_id(pub)


class CorpusBlocks:
    def __init__(self, run_object: Mapping[str, Any], manifest_store: Any, http_client: Any, *, control_pubkey: bytes,
                 grant_interval: Callable[[str], Mapping[str, Any] | None], max_grants: int = 12, quiet: bool = True) -> None:
        from mesh.data.canon_stream import CanonFleetStream

        if quiet:       # the stream logs one line per fetched block: a loader reads thousands
            import logging

            logging.getLogger("mesh.data.canon_stream").setLevel(logging.WARNING)

        self.run_object = dict(run_object)
        self.manifest = manifest_store
        self.grant_interval = grant_interval
        # never started: no producer thread, no grant client; only the block read and its verification
        self._stream = CanonFleetStream(
            participant_id="spot-validator", incarnation=1, run_object=self.run_object, manifest_store=manifest_store,
            client=SimpleNamespace(path=None), http_client=http_client, control_pubkey=bytes(control_pubkey),
            start_immediately=False,
        )
        self._lock = threading.Lock()
        self._cache: "OrderedDict[str, list]" = OrderedDict()
        self._max = max(1, int(max_grants))
        self.stats = {"grants": 0, "blocks": 0, "tokens": 0, "seconds": 0.0, "cache_hits": 0}

    def interval_of(self, range_id: str) -> Mapping[str, Any]:
        try:
            iv = self.grant_interval(str(range_id))
        except CorpusUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CorpusUnavailable(f"grant_record_unreadable:{type(exc).__name__}") from None
        if not isinstance(iv, Mapping) or not iv.get("block_indices"):
            raise CorpusUnavailable("grant_record_absent")
        return iv

    def blocks_of(self, range_id: str) -> list:
        rid = str(range_id)
        with self._lock:
            hit = self._cache.get(rid)
            if hit is not None:
                self._cache.move_to_end(rid)
                self.stats["cache_hits"] += 1
                return hit
        iv = self.interval_of(rid)
        t0 = time.perf_counter()
        try:
            parts = list(self.manifest.parts(dict(iv)))
        except Exception as exc:  # noqa: BLE001
            raise CorpusUnavailable(f"grant_interval_not_in_the_manifest:{type(exc).__name__}") from None
        out = []
        for p, item in enumerate(parts):
            unit = {"range_id": rid, "part": p, "tokens": int(item["tokens"]), "member": str(item["member"]), "epoch": int(item["epoch"]),
                    "rank": int(item["rank"]), "block_idx": int(item["block_idx"]), "manifest_revision": int(item["manifest_revision"])}
            try:
                blk = self._stream._fetch_and_verify_block(unit)
            except Exception as exc:  # noqa: BLE001
                raise CorpusUnavailable(f"granted_block_unavailable:{type(exc).__name__}:{str(exc)[:120]}") from None
            if int(blk.tokens.size) != int(item["tokens"]):
                raise CorpusUnavailable("granted_block_size_differs_from_the_grant")
            out.append(blk.tokens)
        with self._lock:
            self.stats["grants"] += 1
            self.stats["blocks"] += len(out)
            self.stats["tokens"] += int(sum(int(b.size) for b in out))
            self.stats["seconds"] += time.perf_counter() - t0
            self._cache[rid] = out
            while len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return out

    def close(self) -> None:
        try:
            self._stream.http.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------------------------------------
    @classmethod
    def from_work_dir(cls, work: str | Path, *, seed_file: str | Path, run_object: Mapping[str, Any] | None = None, store: Any = None,
                      urls: Sequence[str] | None = None) -> "CorpusBlocks":
        """On a trusted host that has the run's work directory (cluster_info.json, the signed manifest, the
        control service's public key, etcd_info.json and the control store client certificate)."""
        from mesh.control import schema as S
        from mesh.data.canon_authority_state import CanonManifestStore
        from mesh.data.canon_stream import CanonHttpClient
        from mesh.data.canon_trust import sign_block_http_request

        work = Path(work).resolve()
        info = json.loads((work / "cluster_info.json").read_text(encoding="utf-8"))
        cc = info.get("canon_corpus") or {}
        if run_object is None:
            from mesh.wire import cbor, envelope

            run_object = cbor.decode(envelope.open_envelope((Path(info["run_dir"]) / "run-object.cbor").read_bytes())["body"])
        ro = dict(run_object)
        control_pub = (work / "keys" / "control-service.pub").read_bytes()
        manifest = CanonManifestStore(Path(cc["signed_manifest_path"]).read_bytes(), control_pub, ro, require_initial_pin=False)
        policy = ro.get("canon_corpus") or {}
        use = list(urls or policy.get("block_server_urls") or ())
        if not use:
            raise CorpusUnavailable("no_corpus_server_sealed")
        seed = Path(seed_file).read_bytes()
        binding = S.binding_of(ro)

        def sign(method: str, path: str) -> dict[str, str]:
            return sign_block_http_request(method=method, path=path, node_seed=seed, incarnation=1, binding=binding,
                                           timestamp_ms=int(time.time() * 1000), nonce=uuid.uuid4().hex)

        tls_pin = bytes(policy["server_tls_sha256"]) if "server_tls_sha256" in policy else None
        http = CanonHttpClient(use, auth_signer=sign, tls_cert_sha256=tls_pin, timeout_s=15.0)
        if store is None:
            from mesh.control.open_admission_cli import open_etcd_store

            # the control store's client certificate, from the work directory, as every trusted role of the
            # launch kit takes it (the first real run of the validator had no such values in its environment
            # and every audit window was answered grant_record_unreadable:StoreUnavailable)
            try:
                from ops.launch.fine3.launch_common import _propagate_etcd_tls_env_from_work

                _propagate_etcd_tls_env_from_work(work)
            except ImportError:
                pass
            store = open_etcd_store(work)
        return cls(ro, manifest, http, control_pubkey=control_pub, grant_interval=grant_interval_reader(store, ro))


def grant_interval_reader(store: Any, run_object: Mapping[str, Any], *, claimant_of: Callable[[str], str] | None = None
                          ) -> Callable[[str], Mapping[str, Any] | None]:
    """range id -> the `visit_interval` of the data authority's record of that grant (completed, or still
    outstanding), read from the control store with the home's own lookup. A run whose data authority
    writes the durable completed-grant record (every run that seals grant-bound weights) needs nothing
    else; `claimant_of(range id)` (the participant the grant is said to belong to) also lets the lookup
    read that participant's saved grant replies where no such record is written."""
    from mesh.guards.intake import GrantScopeRegistry

    reg = GrantScopeRegistry()
    reg.attach_control_store(store, dict(run_object))
    reg.need_intervals = True
    reg.span_intervals = True
    seen: dict[str, Mapping[str, Any]] = {}

    def interval(range_id: str) -> Mapping[str, Any] | None:
        hit = seen.get(range_id)
        if hit is not None:
            return hit
        who = str(claimant_of(str(range_id)) or "") if claimant_of is not None else ""
        rec = reg.lookup_grant_durable(str(range_id), who, allow_archive_scan=bool(who))
        iv = getattr(rec, "visit_interval", None) if rec is not None else None
        if isinstance(iv, Mapping) and iv.get("block_indices"):
            if getattr(rec, "completed", False):
                seen[range_id] = dict(iv)
                while len(seen) > 4096:
                    seen.pop(next(iter(seen)))
            return dict(iv)
        return None

    return interval


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m mesh.guards.spot_corpus --keygen --seed-file F --pub-file P`: the reader's key."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--keygen", action="store_true")
    ap.add_argument("--seed-file", required=True)
    ap.add_argument("--pub-file", default="")
    a = ap.parse_args(argv)
    if a.keygen:
        print(write_reader_key(a.seed_file, a.pub_file))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
