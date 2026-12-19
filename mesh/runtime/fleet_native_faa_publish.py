"""Drive the elected cold FAA preparation and its two durable copies from the restored export owner."""

import time
from contextlib import closing
from pathlib import Path

from mesh.control import schema as S
from mesh.control.native_faa_seed import NAMES, validate
from mesh.runtime import native_faa_pages as pages
from mesh.runtime.committed_reads import ReadBudget
from mesh.runtime.fleet_cpu_bootstrap import InitialPublication
from mesh.runtime.fleet_native_faa_install import _resident
from mesh.runtime.fleet_native_initial_publish import publication_peers
from mesh.runtime.fleet_owner import OwnerRpcJournal
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_faa_seed import encode_initial
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D

PROGRESS_LOG_INTERVAL_S = 15.0


def resident_pages(backend, run, name, budget):
    """Capture the cold canonical state under the original optimizer boundary for physical upload."""
    policy = validate(run)
    parts = {}

    def put(data):
        cid = ids.cid(data)
        parts[cid] = data
        return cid

    with _resident(backend, budget) as (tensor, boundary):
        raw = encode_initial(
            run,
            name=name,
            config=policy["configs"][name],
            tensor=tensor,
            boundary=boundary,
        )
        require(ids.cid(raw) == policy["states"][name], D.REFUSED_DIGEST)
        entry = pages.stage(
            raw, run=run, name=name, version=0, put=put, boundary=boundary
        )
        require(entry["cid"] == policy["indexes"][name], D.REFUSED_DIGEST)
    uploads = [
        (put(S.dependency_vector_bytes([entry])), "dependencies"),
        (entry["cid"], pages.INDEX),
    ]
    uploads.extend(
        (cid, pages.PAGE) for cid in cbor.decode(parts[entry["cid"]])["page_cids"]
    )
    return parts, uploads


class ElectedNativePublication(InitialPublication):
    def __init__(self, bootstrap, journal_suffix, identity):
        self.bootstrap, self.fleet = bootstrap, bootstrap.fleet
        self.run = bootstrap.inputs.run_object
        self.budget = ReadBudget(bootstrap._end, self.fleet.client.endpoint.cancel)
        self.identity = {
            **identity,
            "run_cid": ids.cid(S.RUN_OBJECTS.encode(self.run)),
            "participant_id": bootstrap.inputs.participant_id,
            "incarnation": bootstrap.inputs.incarnation,
            "source": bootstrap.source,
        }
        path = Path(bootstrap.state_path).with_suffix(journal_suffix)
        self.journal = OwnerRpcJournal(path, concurrent_readers=True)
        try:
            require(self.journal.same_boot, D.UNKNOWN_COMMIT)
            self.journal.db.execute(
                "CREATE TABLE IF NOT EXISTS cpu_initial "
                "(id INTEGER PRIMARY KEY CHECK(id=1),raw BLOB NOT NULL)"
            )
            row = self.journal.db.execute(
                "SELECT raw FROM cpu_initial WHERE id=1"
            ).fetchone()
            self.value = None if row is None else cbor.decode(row[0])
            if self.value is not None:
                require(self.value["identity"] == self.identity, D.PAYLOAD_FORK)
        except BaseException:
            self.close()
            raise

    def initialize(self, observation):
        if self.value is not None:
            return
        self.bootstrap.check()
        relays = self.bootstrap.request("OwnerRelays", {})["relays"]
        peers = publication_peers(relays)
        self.value = {
            "identity": self.identity,
            "peers": peers,
            "index": 0,
            "leader_index": 0,
            "receipts": [],
            "metadata": b"",
            "pending": b"",
            "deadline": b"",
            "reply": b"",
        }
        self.save()

    def prepare_action(self):
        self.budget.check()
        self.bootstrap.check()

    def _prepare_pending(self, action):
        if not self.value["deadline"]:
            self.prepare_action_inputs(*action)
            client = self.fleet.client
            span = min(
                self.run["limits"]["rpc_submit_deadline_ms"] / 1000,
                client.timeout,
                client.query_budget,
                client.submit_budget,
            )
            self.value["deadline"] = cbor.f64be(
                min(time.monotonic() + span, self.budget.deadline)
            )
            self.save()
        return super()._prepare_pending(action, deadline_limit=self.budget.deadline)

    def send_pending(self, pending, peer):
        if peer is not None:
            return super().send_pending(pending, peer)
        # A definite non-leader response is the only reason to change the target
        # of this original request. A lost response retains its exact target.
        v = self.value
        while True:
            self.budget.check()
            require(
                time.monotonic() < cbor.from_f64be(pending["deadline"]),
                D.REFUSED_DEADLINE,
            )
            try:
                reply = super().send_pending(pending, v["peers"][v["leader_index"]])
            except DynError as exc:
                if exc.status != D.RETRY_NOT_LEADER:
                    raise
                reply = {"status": int(D.RETRY_NOT_LEADER)}
            if reply["status"] != int(D.RETRY_NOT_LEADER):
                return reply
            v["leader_index"] = (v["leader_index"] + 1) % len(v["peers"])
            self.save()
            if v["leader_index"] == 0:
                delay = min(
                    self.run["limits"]["cas_retry_min_ms"] / 1000,
                    max(0, cbor.from_f64be(pending["deadline"]) - time.monotonic()),
                )
                require(not self.budget.cancel.wait(delay), D.REVOKED)


class ElectedFaaPublication(ElectedNativePublication):
    def __init__(self, bootstrap, name, suffix, identity):
        self.name = name
        self.policy = validate(bootstrap.inputs.run_object)
        super().__init__(bootstrap, f".native-faa-{name}-{suffix}.sqlite",
                         dict(identity, name=name, state_cid=self.policy["states"][name]))


class NativeFaaSeedPublication(ElectedFaaPublication):
    layout = "native-faa-seed-publication-v1"

    def __init__(self, bootstrap, backend, name):
        policy = validate(bootstrap.inputs.run_object)
        budget = ReadBudget(bootstrap._end, bootstrap.fleet.client.endpoint.cancel)
        from mesh.participant.backends.spark import SparkAttachment

        require(
            bootstrap._active and bootstrap.source == policy["export_cid"],
            D.REFUSED_AUTH,
        )
        require(
            (
                backend.bootstrap
                if type(backend) is SparkAttachment
                else getattr(backend, "_bootstrap", None)
            )
            is bootstrap,
            D.REFUSED_BINDING,
        )
        self.parts, self.uploads = resident_pages(backend, bootstrap.inputs.run_object, name, budget)
        self.dependencies = self.uploads[0][0]
        self._pub_t0: float | None = None
        self._pub_last_log: float | None = None
        self._pub_uploads_done: int = 0
        self._pub_bytes_done: int = 0
        super().__init__(bootstrap, name, 'origin', dict(layout=self.layout))

    def _publish_action(self, action):
        kind, body, _peer = action
        now = time.monotonic()
        if kind == "upload" and self._pub_t0 is None:
            self._pub_t0 = now
            self._pub_last_log = now
        super()._publish_action(action)
        if kind == "upload":
            self._pub_uploads_done += 1
            self._pub_bytes_done += len(body["raw"])
            total = 2 * len(self.uploads)
            now = time.monotonic()
            if (
                self._pub_uploads_done == total
                or self._pub_last_log is None
                or (now - self._pub_last_log) >= PROGRESS_LOG_INTERVAL_S
            ):
                dt = max(1e-3, now - (self._pub_t0 or now))
                mib = self._pub_bytes_done / (1024 * 1024)
                print(
                    f"NATIVE_FAA_SEED_PUB name={self.name} uploads={self._pub_uploads_done}/{total} "
                    f"mib={mib:.2f} elapsed_s={dt:.1f} rate_mib_s={mib / dt:.2f}",
                    flush=True,
                )
                self._pub_last_log = now

    def _action(self):
        v = self.value
        i = v["index"]
        if i == 0:
            return "seed", {"kind": "native-faa-seed", "name": self.name}, None
        uploads = 2 * len(self.uploads)
        if i <= uploads:
            replica, which = divmod(i - 1, len(self.uploads))
            cid, role = self.uploads[which]
            return (
                "upload",
                {
                    "kind": "native-faa-part",
                    "metadata": v["metadata"],
                    "role": role,
                    "raw": self.parts[cid],
                },
                v["peers"][replica],
            )
        if i <= uploads + 2:
            return (
                "ack",
                {"kind": "faa-state", "metadata": v["metadata"]},
                v["peers"][i - uploads - 1],
            )
        if i == uploads + 3:
            return (
                "import",
                {
                    "kind": "native-faa-seed-import",
                    "name": self.name,
                    "metadata": v["metadata"],
                    "receipts": v["receipts"],
                },
                None,
            )
        return None

    def consume_reply(self, kind, body, reply):
        self.budget.check()
        if kind == "seed":
            candidate = cbor.decode(reply["body"])
            require(
                set(candidate)
                == {"record", "parent", "proposal", "dependencies", "metadata"},
                D.REFUSED_BINDING,
            )
            record = S.FAA_RECORD_V2.validate(candidate["record"])
            from mesh.runtime.faa_retention import initial_proposal

            initial_proposal(
                cbor.decode(candidate["proposal"]),
                record=record,
                binding=S.binding_of(self.run),
            )
            parent = S.validate_faa_parent(
                cbor.decode(candidate["parent"]),
                binding=S.binding_of(self.run),
                name=self.name,
                version=0,
                term=1,
            )
            require(
                (record["name"], record["term"], record["round"], record["settlement"])
                == (self.name, 1, 0, "canonical")
                and record["cohort_digest"]
                == ids.sha256(cbor.encode({"accepted": [], "excluded": []}))
                and S.binding_of(record) == S.binding_of(self.run)
                and parent["seed_cid"]
                == record["state_cid"]
                == self.identity["state_cid"]
                and record["state_digest"]
                == parent["seed_digest"]
                == self.identity["state_cid"][len(ids.CID_PREFIX) :]
                and ids.cid(candidate["parent"]) == record["source_cid"]
                and ids.cid(candidate["dependencies"])
                == parent["dependencies"]
                == record["dependencies"]
                == self.dependencies,
                D.REFUSED_DIGEST,
            )
            actual = envelope.verify(
                "faa-state", candidate["metadata"], self.fleet.client.control_key
            ).body
            require(
                actual == {f.name: record[f.name] for f in S.FAA_STATE_METADATA.fields},
                D.REFUSED_SIGNATURE,
            )
            require(
                self.value["metadata"] in (b"", candidate["metadata"]), D.PAYLOAD_FORK
            )
            self.value["metadata"] = candidate["metadata"]
            self.save()
        elif kind == "upload":
            require(
                cbor.decode(reply["body"]) == {"cid": ids.cid(body["raw"])},
                D.REFUSED_DIGEST,
            )
        elif kind == "import":
            result = cbor.decode(reply["body"])
            require(
                set(result) == {"revision"}
                and type(result["revision"]) is int
                and result["revision"] > 0,
                D.REFUSED_RECEIPT,
            )


def publish(bootstrap, backend):
    if bootstrap.source != validate(bootstrap.inputs.run_object)["export_cid"]:
        return
    current = bootstrap.check()
    # Wait for all declared initial owners/verifiers to join and publish their
    # genesis heads (OPENING -> GENESIS) before invoking FAA seed assignment,
    # which requires every assigned owner and verifier pterm to be live.
    while current["run_status"] == "OPENING":
        require(time.monotonic() < bootstrap._end, D.REFUSED_DEADLINE)
        if bootstrap.fleet.client.endpoint.cancel.is_set():
            raise DynError(D.CANCELLED, "cancelled awaiting GENESIS for FAA seed publication")
        time.sleep(0.25)
        current = bootstrap.check()
    if current["run_status"] == "TRAINING":
        require(not bootstrap.fleet.pending(), D.UNKNOWN_COMMIT)
        return
    for name in NAMES:
        with closing(NativeFaaSeedPublication(bootstrap, backend, name)) as workflow:
            workflow.publish(None)
