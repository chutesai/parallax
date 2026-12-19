"""Observe original Join/G3/R1 from live production files and native WAL.

The observer starts before evidence exists. Missing files, a pre-G3 heartbeat
or a genuinely earlier accepted R1 sequence are absence, never success. All
positive premises still use the original independent progress verifier.
"""
from pathlib import Path
import math
import time

from mesh.control import members as M, schema as S
from mesh.participant.cpu_heartbeat_evidence import history, inventory
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor, envelope
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
from ops.qual.dyn_fin.causal_faa_journal import FaaInstallObserver
from ops.qual.dyn_fin.causal_fold_journal import NativeExportAbsent, _latest
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.causal_progress import verify
from ops.qual.dyn_fin.causal_heartbeat import original_ack, snapshot_ack_retained


def _retained_ack(path):
    # The bounded writer can retire a completed file after inventory selected
    # its pathname. Only ENOENT is absence; malformed bytes, links, signatures
    # and original R1 body mismatches must retain their existing refusals.
    try:
        return read_bytes(path, 64 << 10)
    except FileNotFoundError as exc:
        raise JournalPending('original heartbeat acknowledgment retired during observation') from exc


class ProgressObserver:
    def __init__(self, *, run_dir, journal, boot_dir, participant_id, install_readers=()):
        self.oracle = external_oracle(run_dir)
        self.steps = S.cpu_qualification_steps(self.oracle.run)
        self.journal, self.boot = Path(journal), Path(boot_dir)
        self.pid = participant_id
        self.subject = next((s for s in self.oracle.run['cpu_execution']['subjects']
            if s['participant_id'] == participant_id), None)
        require(self.subject is not None, D.REFUSED_AUTH)
        self.observed = None
        self.install_readers = tuple(install_readers)
        require(all(type(reader) is FaaInstallObserver and reader.journal == self.journal
            and reader.pid == self.pid and reader.oracle.run_env == self.oracle.run_env
            and reader.oracle.anchors == self.oracle.anchors for reader in self.install_readers), D.REFUSED_BINDING)

    def _source(self, deadline):
        try:
            _, head, raw = _latest(self.journal, limit=self.oracle.run['retained_head_window'])
            return head, raw
        except NativeExportAbsent:
            # The verified install identifies the original WAL record. Reopen
            # it before using its native reads for a new progress observation.
            for reader in self.install_readers:
                if reader.observed is None:
                    continue
                # An independently verified FAA head may still contain the
                # previous rank heartbeat. Its immutable R1 cannot establish
                # final progress, even while its native witnesses are live.
                checked = reader.observed.checked
                session = M.SESSION_RECORD.decode(
                    checked.row('members', '0', 'sess/'+self.pid, M.SESSION_RECORD))
                ranks = session['rank_progress']
                require((session['participant_id'], session['incarnation']) == (self.pid, 1)
                    and len(ranks) == 1 and type(ranks[0]) is int
                    and 0 <= ranks[0] <= self.steps, D.REFUSED_BINDING)
                if ranks[0] < self.steps:
                    continue
                install = reader.poll(deadline=deadline)
                return install.checked.head_cid, install.source
            raise

    def poll(self, *, deadline=None, native_source=None):
        # The collector's standalone progress worker has no owning upload
        # scope. Bound pure immutable decoding/hashing to THIS observation
        # across the original native, R1 and numerical replay consumers. Their live
        # authority/signature/deadline checks still run independently.
        with cbor.decoding_scope():
            return self._poll(deadline=deadline, native_source=native_source)

    def _poll(self, *, deadline=None, native_source=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        if self.observed is not None:
            # This process already checked these immutable historical facts.
            # Returning them grants no current native or mutation authority.
            return self.observed
        try:
            request, reply, heartbeat = (read_bytes(self.boot/name, 64 << 10)
                for name in ('join-request.cbor', 'join-reply.cbor', 'heartbeat.cbor'))
        except FileNotFoundError as exc:
            raise JournalPending('original boot evidence not retained yet') from exc
        body = M.HEARTBEAT.decode(envelope.verify('heartbeat', heartbeat,
            self.subject['node_pubkey']).body_bytes)
        require(S.binding_of(body) == S.binding_of(self.oracle.run)
            and (body['participant_id'], body['incarnation']) == (self.pid, 1)
            and len(body['rank_progress']) == 1 and 0 <= body['rank_progress'][0] <= self.steps,
            D.REFUSED_BINDING)
        if body['rank_progress'] != [self.steps]:
            raise JournalPending(f'original acknowledged heartbeat has not reached G{self.steps}')
        if native_source is None:
            head, source = self._source(end)
        else:
            # An owning workflow may pin its original native source before
            # this reader's first observation. Authenticate those exact bytes
            # with the SAME oracle, floor and current clock. A later generic
            # checkpoint cannot choose the signed input's historical anchor.
            require(type(native_source) is bytes, D.RECORD_REJECTED)
            source, head = native_source, None
        checked = self.oracle.verify_attested(source, deadline=end)
        require(head is None or checked.head_cid == head, D.REFUSED_BINDING)
        cut = self.oracle.committed_cut(checked, participant_id=self.pid, incarnation=1, deadline=end)
        _live_cut(cut)
        session = M.SESSION_RECORD.decode(checked.row('members', '0', 'sess/'+self.pid, M.SESSION_RECORD))
        try: retained = inventory(history(self.boot/'heartbeat.cbor'))
        except FileNotFoundError: retained = {}
        if body['sequence'] in retained:
            require(_retained_ack(retained[body['sequence']]) == heartbeat, D.PAYLOAD_FORK,
                'latest heartbeat differs from its original acknowledged bytes')
        # An R1 commit may precede publication of its local acknowledgment.
        # The same signed native head can still carry the earlier body's exact
        # original delta and live relay registration. Once its delta retires,
        # only the exact committed successor can establish the observation.
        use_earlier = (session['heartbeat_seq'] > body['sequence']
            and session['heartbeat_seq'] not in retained
            and snapshot_ack_retained(checked.rows, S.binding_of(checked.run), body, session))
        if session['heartbeat_seq'] != body['sequence'] and not use_earlier:
            path = retained.get(session['heartbeat_seq'])
            if path is None:
                cut._participant_fences(); cut._check_current()
                require(time.monotonic() < end, D.REFUSED_DEADLINE)
                raise JournalPending('exact original native R1 acknowledgment is not locally retained yet')
            heartbeat = _retained_ack(path)
            # Either side can advance between the boot-file and native WAL
            # reads. In particular two genuine R1s can retire the old body's
            # delta while its ORIGINAL successor acknowledgment is already
            # retained. Select the exact committed sequence in either case;
            # no missing receipt or verifier refusal is treated as success.
            # Selection is not verification: the unchanged consumer below
            # checks the signature, R1 body hash, current cut and all signed steps.
            matched = M.HEARTBEAT.decode(envelope.verify('heartbeat', heartbeat,
                self.subject['node_pubkey']).body_bytes)
            require(S.binding_of(matched) == S.binding_of(self.oracle.run)
                and (matched['participant_id'], matched['incarnation'], matched['sequence']) ==
                    (self.pid, 1, session['heartbeat_seq'])
                and len(matched['rank_progress']) == 1 and 0 <= matched['rank_progress'][0] <= self.steps
                and matched['rank_progress'] == session['rank_progress'], D.REFUSED_RECEIPT)
            if matched['rank_progress'] != [self.steps]:
                # A genuine earlier R1/native checkpoint can precede the final step
                # after the boot has retained its newer actual acknowledgment.
                # Check the ORIGINAL committed body hash/relay registration;
                # malformed or never-committed earlier bytes remain refusals.
                original_ack(checked, matched, session)
                cut._participant_fences(); cut._check_current()
                require(time.monotonic() < end, D.REFUSED_DEADLINE)
                raise JournalPending(f'original native acknowledgment has not reached G{self.steps}')
        self.observed = verify(self.oracle, checked, participant_id=self.pid,
            request=request, reply=reply, heartbeat=heartbeat, deadline=end, native_source=source)
        return self.observed

    def wait(self, *, timeout_s):
        require(type(timeout_s) in (int, float) and math.isfinite(timeout_s) and 0 < timeout_s <= 600,
            D.REFUSED_DEADLINE)
        end = time.monotonic()+timeout_s
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try: return self.poll(deadline=end)
            except JournalPending: time.sleep(min(.01, max(0, end-time.monotonic())))
