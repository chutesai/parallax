"""Production participant composition; no trainer control-store connection."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import time
import threading
import logging
import os
import re
import sqlite3
from pathlib import Path

from mesh.control import schema as S
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


class _AttemptCancel:
    """Cap one IPC attempt without changing its durable operation deadline."""
    def __init__(self, deadline, cancel):
        self.deadline, self.cancel = deadline, cancel

    def is_set(self):
        return time.monotonic() >= self.deadline or bool(self.cancel and self.cancel.is_set())


_OWNER_RPC_RECLAIM_LOGGED = False
_OWNER_RPC_PAT = re.compile(
    r"^owner-rpc-(\d+)\.sqlite(?:-wal|-shm)?$|^owner-rpc-(\d+)\.native-drain\.sqlite(?:-wal|-shm)?$"
)


def owner_rpc_reclaim_enabled() -> bool:
    """Kill switch for reclaiming superseded owner-rpc sqlite files and anonymous hydration pages."""
    global _OWNER_RPC_RECLAIM_LOGGED
    raw = os.environ.get("MESH_OWNER_RPC_RECLAIM", "1").strip().lower()
    enabled = raw not in ("0", "false", "no", "off")
    if not _OWNER_RPC_RECLAIM_LOGGED:
        _OWNER_RPC_RECLAIM_LOGGED = True
        logging.getLogger(__name__).info("OWNER_RPC_RECLAIM enabled=%s env=%r", int(enabled), raw)
    return enabled


def reclaim_superseded_owner_rpc(dyn_dir: Path, *, current_inc: int) -> int:
    """Remove strictly older ``owner-rpc-<old_inc>.sqlite*`` files once a newer incarnation is live."""
    if not owner_rpc_reclaim_enabled() or int(current_inc) <= 1:
        return 0
    dyn = Path(dyn_dir)
    if not dyn.is_dir():
        return 0
    removed = 0
    freed_bytes = 0
    for child in list(dyn.iterdir()):
        if not child.is_file():
            continue
        m = _OWNER_RPC_PAT.match(child.name)
        if not m:
            continue
        inc_str = m.group(1) or m.group(2)
        if inc_str is None or int(inc_str) >= int(current_inc):
            continue
        try:
            sz = child.stat().st_size
            child.unlink(missing_ok=True)
            removed += 1
            freed_bytes += sz
        except OSError:
            pass
    if removed:
        logging.getLogger(__name__).info(
            "OWNER_RPC_RECLAIM_SUPERSEDED current_inc=%d removed_files=%d freed_mib=%.2f",
            int(current_inc),
            removed,
            freed_bytes / float(1 << 20),
        )
    return removed


def reclaim_anonymous_state_pages(journal_path: Path) -> dict[str, int]:
    """Delete unreferenced anonymous ``trainer_state_page`` rows and VACUUM the sqlite file.

    Preserves every page explicitly referenced in ``trainer_page_ref`` as well as all boot/dispatch
    metadata tables. Frees ~7.7 GiB of initial-hydration staging pages once training is running.
    """
    if not owner_rpc_reclaim_enabled():
        return {"deleted_rows": 0, "freed_bytes": 0}
    p = Path(journal_path)
    if not p.is_file():
        return {"deleted_rows": 0, "freed_bytes": 0}
    size_before = p.stat().st_size
    con = sqlite3.connect(str(p), timeout=30.0)
    try:
        con.execute("PRAGMA busy_timeout=10000")
        has_pages = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_state_page'"
        ).fetchone()
        if has_pages is None:
            return {"deleted_rows": 0, "freed_bytes": 0}
        has_refs = con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='trainer_page_ref'"
        ).fetchone()
        if has_refs is not None:
            cur = con.execute(
                "DELETE FROM trainer_state_page WHERE NOT EXISTS "
                "(SELECT 1 FROM trainer_page_ref WHERE trainer_page_ref.cid = trainer_state_page.cid)"
            )
        else:
            cur = con.execute("DELETE FROM trainer_state_page")
        deleted = int(cur.rowcount or 0)
        con.commit()
        if deleted > 0:
            con.execute("VACUUM")
            try:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
    finally:
        con.close()
    size_after = p.stat().st_size if p.is_file() else 0
    freed = max(0, size_before - size_after)
    if deleted > 0:
        logging.getLogger(__name__).info(
            "OWNER_RPC_RECLAIM_ANON_PAGES path=%s deleted_rows=%d freed_mib=%.2f",
            str(p),
            deleted,
            freed / float(1 << 20),
        )
    return {"deleted_rows": deleted, "freed_bytes": freed}


def _start_reads_on_one_head(keeper, read, *, deadline, cancel):
    """Make the supervisor's committed start reads on ONE accepted head; follow a newer one.

    ``read`` builds everything from the keeper's current accepted head and ends ``HEAD_BELOW_FLOOR``
    when that head is no longer the accepted one at its end. Between an accepted boot and the rank
    launch that used to end the learner (exit 24), although the only thing that had happened was that
    its own keeper adopted the NEXT head of the relays under the read.

    The read is made again only on positive evidence of exactly that: the keeper's usable accepted
    head now has a strictly higher sequence in the same lineage than the head the read began on, and
    it is the acceptor's adopted head and its floor. Nothing is relaxed: every comparison inside the
    read runs again, in full, on the newer head. A refusal with the head unchanged, with an older
    head, another lineage, no usable head, or any other status is raised as it was; so is the refusal
    once the boot deadline has passed or the start is cancelled. Each further pass needs one more
    head adopted by the acceptor, which alone moves the floor and never moves it back.
    """
    log = logging.getLogger(__name__)
    while True:
        began = keeper.current()
        try:
            return read()
        except DynError as exc:
            if exc.status != D.HEAD_BELOW_FLOOR or began is None:
                raise
            now = keeper.current()
            acceptor = getattr(keeper, 'acceptor', None)
            floor = getattr(acceptor, 'floor', None)
            moved_forward = (
                now is not None and now is not began and now.head_cid != began.head_cid
                and type(now.head.get('seq')) is int and type(began.head.get('seq')) is int
                and now.head['seq'] > began.head['seq']
                and now.head.get('lineage_id') == began.head.get('lineage_id')
                and getattr(acceptor, 'adopted', None) is now
                and floor is not None and floor.head_cid == now.head_cid)
            if not moved_forward or time.monotonic() >= deadline or (cancel is not None and cancel.is_set()):
                raise
            log.warning("START_READS_AGAIN a head was adopted under the supervisor's start reads "
                        "(seq %d -> %d): %s; reading again on the newer head",
                        began.head['seq'], now.head['seq'], exc)


def _session_proof_while_the_first_view_is_awaited(session, state, *, every_s=1.0, clock=time.monotonic, say=None):
    """Called after an attempt to read the supervisor's FIRST view failed with a status that is read again.

    A learner of the learner tier holds one session at a relay, opened by its boot; the supervisor's
    reports renew it once the rank runs. Until then nothing did: a supervisor that stood still for longer
    than the session lease between its accepted boot and its rank launch (on macOS a fork made while the
    networking library creates a connection holds the whole interpreter for 60 s) found its session ended
    by the relays (``session_expired``), its view request refused (``REFUSED_AUTH``) every time, and waited
    for its first view until the launch bound.

    Here the supervisor asks its own session client for the session proof, at most once every ``every_s``:
    the call every later user of the proof makes (``LearnerSessionClient.proof``). It sends nothing while
    the held session is not within a few seconds of its lease; it renews one that is, and opens a NEW
    session when the held one has lapsed. The relays judge that request as they judge any other: a
    revoked or fenced learner is refused as before, and so is its view. Nothing happens in a run without
    the learner tier (no session client). Never raises: the wait for the view goes on either way.
    """
    now = clock()
    if now - state.get('asked', float('-inf')) < every_s:
        return False
    state['asked'] = now
    try:
        sink = getattr(session, 'sink', None)
        client = getattr(sink, 'learner_session_client', None)
        proof = getattr(sink, 'current_learner_proof', None)
        if client is None or not callable(proof):
            return False
        before = getattr(client, '_nonce', None)
        proof()
        opened = getattr(client, '_nonce', None) != before
        if opened:
            state['opened'] = state.get('opened', 0) + 1
            (say or (lambda text: print(text, flush=True)))(
                f"LEARNER_SESSION_OPENED_AGAIN_BEFORE_THE_RANK opens={state['opened']} (the session the boot "
                f"opened lapsed before the rank was launched; a new one is opened and the first view is asked for again)")
        return opened
    except Exception:
        return False


def supervisor_service(ctx, result):
    """Build one learner from L1's already authenticated in-process session.

    Called only by rank_bridge.open after boot. Repeated opens are refused:
    rank generation changes attach to the same service and grant signer.
    """
    from mesh.participant.reads import ParticipantReads
    from mesh.runtime.join_dynamic import JoinedLearner
    from mesh.runtime.join_provider import SupervisorJoinService, _retry_read
    from mesh.runtime.join_rpc import PooledBlobSource

    session = getattr(result, '_participant_session', None)
    require(session is not None and not getattr(session, '_bridge_opened', False), D.REFUSED_STATE)
    require(session.join.reply['participant_id'] == result.participant_id
            and session.join.reply['incarnation'] == result.incarnation, D.WRONG_INCARNATION)
    ro = session.keeper.current()
    if ro is None:
        from mesh.control import open_admission as _OA_fp
        if _OA_fp.is_enabled(getattr(session.keeper, '_last_run_object', None)):
            _wait_end = time.monotonic() + 15.0
            while ro is None and time.monotonic() < _wait_end and not ctx.cancel.is_set():
                ctx.cancel.wait(0.25)
                ro = session.keeper.current()
    require(ro is not None, D.HEAD_STALE)
    ro = ro.run_object
    blob = PooledBlobSource(session.pool, session.poller.signer,
                            timeout_s=ro['limits']['rpc_query_deadline_ms']/1000,
                            spread=True)
    open_admission_reader = None
    from mesh.control import open_admission as _OA
    if _OA.is_enabled(ro):
        def _rpc_open_admit_lookup(req_dict):
            payload = cbor.encode({"open_admission_lookup": req_dict})
            signed = session.poller.signer.sign("Get", payload)
            auth_seq = envelope.open_envelope(signed)["_body"]["sequence"]
            try:
                _peer, rep = session.pool.call(
                    lambda client, timeout_s, cancel: client.read(signed, payload, timeout_s=timeout_s, cancel=cancel),
                    budget_s=min(10.0, ro['limits']['rpc_query_deadline_ms'] / 1000.0),
                    attempt_s=min(5.0, ro['limits']['rpc_query_deadline_ms'] / 1000.0),
                    cancel=ctx.cancel,
                )
                require(rep.ok, rep.status, 'OpenAdmissionLookup RPC refused')
                return cbor.decode(rep.body)
            finally:
                session.poller.signer.forget_reply("Get", auth_seq)
        _anchor_cache = {"seq": -1, "raw": None}
        def _head_log_head_provider():
            acc = session.keeper.current()
            if acc is None:
                return None
            seq = int(acc.head.get("seq", -1))
            if seq == _anchor_cache["seq"]:
                return _anchor_cache["raw"]
            # Unreadable is not absent: errors propagate and the request at hand is refused.
            raw = _OA.log_head_anchor_from_head_bundle(
                session.keeper.fetch(acc.head["head_bundle_cid"]), session.keeper.fetch,
            )
            _anchor_cache["seq"], _anchor_cache["raw"] = seq, raw
            return raw
        _relay_oa_store = _OA.RelayOpenAdmissionStore(_rpc_open_admit_lookup, ro, cache_ttl_s=2.0)
        _node_oa_hwm = Path(ctx.volume) / 'dyn' / 'open-admit-hwm.json'
        open_admission_reader = _OA.OpenAdmissionStoreReader(
            _relay_oa_store, ro,
            hwm_path=_node_oa_hwm,
            head_log_head_provider=_head_log_head_provider,
        )
    reads = ParticipantReads(session.keeper, binding=session.anchors.binding,
        participant_id=result.participant_id, incarnation=result.incarnation,
        timeout_s=ro['limits']['rpc_query_deadline_ms']/1000, cancel=ctx.cancel, blob_get=blob,
        open_admission_reader=open_admission_reader)
    from mesh.control import trunk_authority as _ta_fp
    from mesh.participant import local_options as _local_options
    _default_pub_cache = (
        Path(ctx.volume) / 'published_blob_cache'
        if _ta_fp.is_checkpoint_free(ro)
        else None
    )
    _local_options.apply_blob_sources(reads, ctx.volume, default_cache_dir=_default_pub_cache)
    if ro['v'] == 2:
        from mesh.participant.relay_reads import ParticipantRelayReads
        relay_reads = ParticipantRelayReads(reads,session.pool,session.poller.signer,
            request_refresh=(session.poller.request_head_refresh
                if ro.get('cpu_execution',{}).get('v')==2 else session.poller.request_refresh))
        require(not callable(getattr(session.keeper,'verify_relay_read',None)),D.REFUSED_STATE)
        session.keeper.verify_relay_read = relay_reads.verify_read
        session.keeper.verify_relay_reads = relay_reads.verify_many
        session.keeper.verify_relay_read_at_cut = relay_reads.verify_at_cut
        session.keeper.verify_relay_reads_at_cut = relay_reads.verify_many_at_cut
        session.keeper.verify_exact_relay_reads_at_cut = relay_reads.verify_exact_many_at_cut
        session.keeper.native_read_evidence = relay_reads.evidence
    if ro.get('cpu_lifecycle', {}).get('v') == 2:
        # E2 exports traverse the complete cut, including both page sets.
        # Give these supervisors room for one bounded evidence export.
        # Each use still checks the original floor, deadline and object cap.
        from mesh.runtime.accepted_cut_export import MAX_BYTES
        from mesh.runtime.committed_reads import CidCache
        reads.cache = CidCache(MAX_BYTES)
    def committed_start_inputs():
        cut = reads.cut()
        # The member table must be part of the accepted dependency closure (legacy tile runs);
        # canon_corpus runs bind the corpus by revision id and Merkle root in canon-manifest.
        accepted = session.keeper.current()
        bundle = S.HEAD_BUNDLE.decode(cut.blob(accepted.head['head_bundle_cid']))
        dependencies = cbor.decode(cut.blob(bundle['dependency_vector_cid']))
        if S.data_source_of(ro) == S.DATA_SOURCE_CANON_SERVER:
            table_signed = None
        else:
            tables = [e['cid'] for e in dependencies if e['record'] == 'corpus-member-table']
            require(len(tables) == 1, D.REFUSED_RECEIPT, 'one accepted member table required')
            table = cut.corpus_members(tables[0], seq_len=ro.get('model', {}).get('sequence_length', 4096))
            table_signed = table.signed
        learner = JoinedLearner(session, ctx.identity, state_dir=Path(ctx.volume)/'dyn',
            lookup_range=reads.lookup_range, clock_source=reads.clock_source)
        return table_signed, learner
    # The cut, the documents read through it and the join gate each end by comparing the accepted
    # head with the one they began on. The relays publish a head every few seconds: one adopted
    # under these reads is the next head, not a fault, and the reads are made again on it.
    table_signed, learner = _start_reads_on_one_head(session.keeper, committed_start_inputs,
        deadline=ctx.deadline_monotonic, cancel=ctx.cancel)
    learner.corpus_source = reads.source
    try:
        # JoinedLearner deliberately starts without a view. Observe the
        # original relay-signed committed view before exposing Describe or
        # any rank operation; constructing the adapter grants no permission.
        session_asked = {}
        def initial_view():
            query_end=min(ctx.deadline_monotonic,
                time.monotonic()+ro['limits']['rpc_query_deadline_ms']/1000)
            try:
                with learner._wire.scope(deadline=query_end,cancel=ctx.cancel):
                    return learner.observe_initial(deadline=query_end,cancel=ctx.cancel)
            except DynError as exc:
                from mesh.runtime.join_provider import _effective_read_transients
                if exc.status in _effective_read_transients() or exc.status==D.REFUSED_DEADLINE:
                    # the view is awaited: the learner's session must not lapse (or stay lapsed) meanwhile
                    _session_proof_while_the_first_view_is_awaited(session, session_asked)
                if (exc.status==D.REFUSED_DEADLINE and not ctx.cancel.is_set()
                        and time.monotonic()<ctx.deadline_monotonic):
                    # Discard this expired pure observation. A subsequent
                    # query still needs the genuine delivery and the SAME
                    # original boot deadline; no mutation exists to renew.
                    raise DynError(D.RETRY_UNAVAILABLE,'original initial view query unavailable') from None
                raise
        live = _retry_read(initial_view,max(0,ctx.deadline_monotonic-time.monotonic()),
            deadline=ctx.deadline_monotonic, cancel=ctx.cancel)
        require(live, D.INCARNATION_STALE, 'joined view is not live')
        reclaim_superseded_owner_rpc(Path(ctx.volume)/'dyn', current_inc=learner.inc)
        fleet = SupervisorFleetProvider(learner, reads,
            journal_path=Path(ctx.volume)/'dyn'/f'owner-rpc-{learner.inc}.sqlite')
        service = SupervisorJoinService(learner, member_table_env=table_signed, fleet=fleet)
    except BaseException:
        learner.close()
        raise
    session._bridge_opened = True
    session.learner = learner
    return service, session


def install_rank_provider(trainer, environ):
    """Install the real rank provider before trainer main's mandatory L2 seam."""
    from mesh.node_supervisor.rank_bridge import RankClient
    from mesh.runtime.join_provider import RankDataProvider
    client = RankClient.from_environment(environ)
    try:
        provider = RankDataProvider(client.request, inputs_type=trainer._DynDataSeamInputs,
            member_table_type=trainer._DynMemberTable, control_key=client.control_key, corpus_source=True,
            deadline_request=client.request,cancel=client.endpoint.cancel)
        trainer._set_dyn_data_seam_provider(provider)
        inputs = trainer._dyn_data_seam_inputs()
        require((inputs.participant_id, inputs.incarnation) ==
                (client.context['participant_id'], client.context['incarnation']), D.WRONG_INCARNATION)
        require(all(inputs.run_object[k] == client.context[k] for k in S.binding_of(inputs.run_object)), D.WRONG_RUN)
        client.fleet = RankFleetProvider(client, run_object=inputs.run_object)
        return client, inputs
    except BaseException:
        trainer._set_dyn_data_seam_provider(None)
        trainer._DYN_DATA_SEAM_INPUTS = None
        client.close()
        raise


def stream_for_inputs(inputs, *, state_path, batch_rows, completion_source=None,
                      document_source=None, prefetch_ahead=0):
    from mesh.control import canon_corpus_policy as CCP
    from mesh.data.fleet_stream import CorpusIdentity, FleetStream
    from mesh.data.tiles import CorpusMemberTable
    from mesh.data.trainer import TrainerDataClient
    ro = inputs.run_object
    if S.data_source_of(ro) == S.DATA_SOURCE_CANON_SERVER:
        CCP.validate(ro)
        from mesh.data.canon_stream import CanonFleetStream
        return CanonFleetStream.from_rank(
            inputs,
            state_path=state_path,
            batch_rows=batch_rows,
            completion_source=completion_source,
        )
    require(callable(inputs.corpus_source), D.RETRY_UNAVAILABLE, 'authenticated corpus source unavailable')
    CCP.optional(ro)
    identity = CorpusIdentity(ro['model']['tokenizer_id'], 201_216, ro['model']['sequence_length'])
    table = CorpusMemberTable(inputs.member_table.signed, inputs.member_table.resolver)
    client = TrainerDataClient(inputs.participant_id, inputs.incarnation, ro, inputs.manifest,
        inputs.transport, lookup_range=inputs.lookup_range, state_path=state_path, completion_source=completion_source)
    source = inputs.corpus_source
    if prefetch_ahead and int(prefetch_ahead) > 0:
        from mesh.data.canon_fleet import AsyncTilePrefetchSource
        source = AsyncTilePrefetchSource(source, inputs.manifest, prefetch_ahead=int(prefetch_ahead))
    if document_source is not None:
        from mesh.runtime.fleet_native_documents import NativeDocumentStream
        return NativeDocumentStream(document_source=document_source, client=client, manifest=inputs.manifest,
            member_table=table, run_object=ro, source=source, identity=identity, batch_rows=batch_rows)
    return FleetStream(client=client, manifest=inputs.manifest, member_table=table, run_object=ro,
        source=source, identity=identity, batch_rows=batch_rows)


def permission(inputs):
    """No grant or completion is authorized by elapsed time or a local step."""
    batch_enabled = os.environ.get('MESH_PERMISSION_BATCH', '1').strip().lower() not in ('0', 'false', 'no', 'off')
    bundle = getattr(inputs, '_permission_bundle', None)
    sources = getattr(inputs, '_permission_bundle_sources', None)
    if (
        batch_enabled
        and callable(bundle)
        and sources is not None
        and (inputs.permission_source, inputs.fence_source, inputs.clock_source) == sources
    ):
        return bundle()
    reason = inputs.permission_source()
    require(reason is None, D.REFUSED_STATE, f'training held or withdrawn ({reason!r})')
    require(inputs.fence_source() is None, D.REFUSED_AUTH, 'incarnation fenced')
    return inputs.clock_source()


def run_spark_backend(*, backend_api, argv):
    """Installed Spark entrypoint; never fall back to the research trainer."""
    try:
        from mesh.node_supervisor.stack_dump import register_stack_dump_signal
        register_stack_dump_signal()
    except Exception:
        pass
    import argparse
    import sys
    from mesh.participant.backends import spark
    from mesh.runtime.fleet_native_host import run_rank
    require(backend_api is spark, D.REFUSED_BINDING)
    parser = argparse.ArgumentParser(description='Installed one-rank Spark host')
    parser.add_argument('--state-path', default='dyn/spark-grants.cbor')
    parser.add_argument('--batch-rows', type=int, default=None)
    parser.add_argument('--shape', default='fine3_f7168_k10')
    parser.add_argument('--optimized-recipe', action='store_true')
    parser.add_argument('--ordered-reductions', action='store_true')
    parser.add_argument('--trunk-authority', default=None)
    parser.add_argument('--accum-rows', type=int, default=1)
    parser.add_argument('--microbatch-rows', type=int, default=None)
    parser.add_argument('--allow-legacy-canon-cursor', action='store_true')
    args = parser.parse_args(argv)
    if args.allow_legacy_canon_cursor:
        os.environ['MESH_ALLOW_LEGACY_CANON_CURSOR'] = '1'
    try:
        return run_rank(os.environ, backend='cuda', shape=args.shape,
                        state_path=args.state_path, batch_rows=args.batch_rows,
                        optimized_recipe=bool(args.optimized_recipe),
                        ordered_reductions=bool(args.ordered_reductions),
                        trunk_authority=args.trunk_authority,
                        accum_rows=int(args.accum_rows),
                        microbatch_rows=args.microbatch_rows)
    except Exception as exc:
        # The reviewed entrypoint is provenance-pinned. Keep refusal handling
        # here without exposing provider payloads, credentials, argv or env.
        import traceback
        frames = [(f.filename.rsplit('/', 1)[-1], f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-4:]]
        if isinstance(exc, DynError):
            msg = str(exc)
            detail = f' [{msg}] at {frames}'
        else:
            msg = str(exc)
            detail = f' [{msg}] at {frames}' if msg else f' at {frames}'
        print('INCOMPLETE Spark participant: ' + type(exc).__name__ + detail, file=sys.stderr, flush=True)
        return 3


class SupervisorFleetProvider:
    """Supervisor-owned durable transport, using the existing owner producers.

    This mounts available operations, not missing numerical/authority callbacks.
    The public trainer checks mounts before training. Backends must not
    interpret transport availability as a complete training provider chain.
    """
    def __init__(self, learner, reads, *, journal_path):
        from mesh.runtime.fleet_owner import OwnerRpcJournal, SupervisorOwnerProvider
        self.learner, self.reads = learner, reads
        self._opening = None
        self._opening_measurement = ContextVar("opening_measurement", default=None)
        self._verified_faa_states = {}
        self._verified_faa_pages = {}
        self._state_pages = None
        run = learner.run_object
        live_observers = (
            (run.get('cpu_lifecycle', {}).get('v') == 2 and S.cpu_qualification_steps(run) == 4)
            or S.is_native_owner_layout(run)
        )
        self.journal = OwnerRpcJournal(journal_path, concurrent_readers=live_observers)
        self.cpu_drain_sources = None
        self.cpu_departure = None
        self.native_owner_pipeline = None
        self.native_faa_receiver = None
        self.native_trunk_receiver = None
        self.native_owner_readback = None
        self.native_handoff_pipeline = None
        self.native_drain_sources = None
        self.native_departure = None
        try:
            self.owner = SupervisorOwnerProvider(learner, reads, journal=self.journal)
            if S.is_native_owner_layout(learner.run_object):
                if ('native_learner_roster' in run and run.get('native_trunk_model', {}).get('v') in (3, 4, 5)):
                    from mesh.runtime.fleet_native_trunk_receiver import NativeTrunkReceiver
                    self.native_trunk_receiver = NativeTrunkReceiver(self)
                if learner.run_object.get('native_faa_seed', {}).get('v') == 2:
                    from mesh.runtime.fleet_native_faa_receiver import NativeFaaReceiver
                    self.native_faa_receiver = NativeFaaReceiver(self)
                from mesh.runtime.fleet_native_opening_numerical import enabled
                if 'native_fold_round' in learner.run_object and enabled(learner.run_object) and self.journal.same_boot:
                    from mesh.runtime.fleet_native_owner_pipeline import NativeOwnerPipeline
                    try:
                        self.native_owner_pipeline = NativeOwnerPipeline(self)
                    except DynError as exc:
                        if exc.status != D.RETRY_UNAVAILABLE:raise
                elif (learner.run_object.get('native_initialization', {}).get('v') == 1
                        and 'verification_policy' not in learner.run_object
                        and self.journal.same_boot):
                    from mesh.runtime.fleet_native_owner_pipeline import NativeInitialOwnerPipeline
                    try:
                        self.native_owner_pipeline = NativeInitialOwnerPipeline(self)
                    except DynError as exc:
                        if exc.status != D.RETRY_UNAVAILABLE:raise
                from mesh.runtime.fleet_native_handoff import NativeHandoffPipeline
                self.native_handoff_pipeline = NativeHandoffPipeline(self)
                from mesh.runtime.fleet_native_drain import NativeDrainSources
                self.native_drain_sources = NativeDrainSources(self,
                    Path(journal_path).with_suffix('.native-drain.sqlite'))
            # Restore retained identities before accepting another preparation.
            self._pending = {self._handle(p): p for p in self.journal.pending()}
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_owner_success '
                                    '(handle BLOB PRIMARY KEY, reply BLOB NOT NULL)')
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_owner_peer_success '
                                    '(handle BLOB NOT NULL, peer BLOB NOT NULL, reply BLOB NOT NULL, '
                                    'PRIMARY KEY(handle,peer))')
            self.journal.db.execute('CREATE TABLE IF NOT EXISTS trainer_cpu_work '
                                    '(capture_seq INTEGER PRIMARY KEY, report BLOB NOT NULL, signed BLOB NOT NULL)')
            self.cpu_faa_pipeline = None
            if learner.run_object.get('cpu_lifecycle',{}).get('v') == 2:
                from mesh.runtime.fleet_cpu_faa_trained import CpuFaaPipeline
                try:
                    self.cpu_faa_pipeline = CpuFaaPipeline(self)
                except DynError as exc:
                    # The lower byte transport can exist before its read
                    # authority. Keep the complete FAA mount unavailable.
                    if exc.status != D.RETRY_UNAVAILABLE:raise
            self.cpu_handoff_pipeline = None
            if 'cpu_ownership' in learner.run_object:
                from mesh.runtime.fleet_cpu_handoff import CpuHandoffPipeline
                try:
                    self.cpu_handoff_pipeline = CpuHandoffPipeline(self)
                except DynError as exc:
                    if exc.status != D.RETRY_UNAVAILABLE:raise
            self.cpu_owner_pipeline = None
            if 'cpu_ownership' in learner.run_object and learner.run_object.get('cpu_execution',{}).get('v') == 2:
                from mesh.runtime.fleet_cpu_trained import CpuOwnerPipeline
                try:
                    self.cpu_owner_pipeline = CpuOwnerPipeline(self)
                except DynError as exc:
                    # Byte transport is independently usable. Missing read
                    # authority keeps the complete owner mount unavailable;
                    # it must not masquerade as a bound numerical pipeline.
                    if exc.status != D.RETRY_UNAVAILABLE:raise
            if 'cpu_ownership' in learner.run_object and self.journal.same_boot:
                from mesh.runtime.fleet_cpu_drain import CpuDrainSources
                try:
                    self.cpu_drain_sources = CpuDrainSources(self,Path(journal_path).with_suffix('.drain.sqlite'))
                except DynError as exc:
                    if exc.status != D.RETRY_UNAVAILABLE:raise
            if self.cpu_drain_sources is not None and learner.run_object.get('cpu_lifecycle',{}).get('v') == 2:
                from mesh.runtime.fleet_cpu_departure import CpuDrainLifecycle
                self.cpu_departure = CpuDrainLifecycle(self)
            if learner.run_object.get('native_departure', {}).get('v') == 2:
                from mesh.runtime.fleet_native_lifecycle import NativeDrainLifecycle
                self.native_departure = NativeDrainLifecycle(self)
        except BaseException:
            if self.cpu_drain_sources is not None:self.cpu_drain_sources.close()
            if self.native_drain_sources is not None:self.native_drain_sources.close()
            self.journal.close()
            raise
        self._lock = threading.RLock()
        self._send_condition = threading.Condition(self._lock)
        self._last_e2_replica_refusal = None
        self._send_locks = {}
        self._send_inflight = {}
        self._send_modes = {}
        self._closing = False
        self._closed = False

    @staticmethod
    def _handle(pending):
        from mesh.runtime.fleet_owner import OwnerRpcJournal
        return ids.sha256(OwnerRpcJournal.identity(pending))

    def _check_pending(self, pending):
        auth = envelope.open_envelope(pending.auth)['_body']
        require(all(auth[k] == v for k, v in S.binding_of(self.learner.run_object).items())
                and (auth['participant_id'], auth['incarnation']) ==
                (self.learner.pid, self.learner.inc), D.WRONG_INCARNATION)

    def state_pages_for(self, *, deadline, cancel):
        """Bound lazy page-store access by the original query allocation."""
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, cancel)
        with budget.locked(self._lock), budget.locked(self.journal.lock):
            return self._open_state_pages(budget)

    @contextmanager
    def live_journal(self, budget):
        """Keep the supervisor connection open across its bounded disk operation."""
        with budget.locked(self._lock):
            require(not self._closing and not self._closed, D.REFUSED_STATE)
            yield

    def assemble_state_pages(self, descriptor, *, block, budget):
        """Keep the journal open for the snapshot while allowing concurrent rank reads."""
        store = self.state_pages_for(deadline=budget.deadline, cancel=budget.cancel)
        raw = store.assemble(descriptor, block=block, deadline=budget.deadline,
            cancel=budget.cancel, snapshot_scope=self.live_journal(budget))
        with self.live_journal(budget):
            return raw

    @property
    def state_pages(self):
        with self._lock:
            return self._open_state_pages()

    def _open_state_pages(self, budget=None):
        from mesh.runtime.fleet_state_transfer import LocalStatePages
        require(not self._closed, D.REFUSED_STATE)
        if self._state_pages is None:
            self._state_pages = LocalStatePages(self.learner.run_object, self.journal, budget=budget)
        return self._state_pages

    @property
    def opening(self):
        from mesh.control.services.genesis_producers import GenesisProducers
        from mesh.runtime.opening_provider import SupervisorOpeningProvider
        with self._lock:
            require(not self._closed, D.REFUSED_STATE)
            if self._opening is None:
                trunk = None
                if ('cpu_lifecycle' in self.learner.run_object or
                        self.learner.run_object.get('native_trunk_model', {}).get('v') in (3, 4, 5)):
                    trunk = self._measure_trunk
                native_faa = None
                if 'native_faa_paging' in self.learner.run_object:
                    native_faa = self._measure_native_faa
                self._opening = SupervisorOpeningProvider(self.learner,
                    GenesisProducers(self.reads, trunk_readiness=trunk, native_faa_read=native_faa),
                    clock=lambda: time.time_ns() // 1_000_000, journal=self.journal)
            return self._opening

    def _measure_trunk(self, cut):
        if 'cpu_lifecycle' in self.learner.run_object:
            from mesh.runtime.cpu_trunk_seed import snapshots
        else:
            from mesh.runtime.native_trunk_retention import snapshots
        with self._opening_io(cut):
            return snapshots(cut)

    def _measure_native_faa(self, cut, row):
        from mesh.runtime.fleet_faa_read import verify_commitments, verify_copies
        from mesh.runtime.fleet_native_faa import accepted_version, opening_state
        record = getattr(row, 'value', None)
        cache_key = (
            (record['name'], record['state_cid'])
            if isinstance(record, dict) and 'name' in record and 'state_cid' in record
            else None
        )
        if cache_key is not None:
            cached = self._verified_faa_states.get(cache_key)
            if cached is not None and ids.cid(cached) == record['state_cid']:
                with self._opening_io(cut):
                    accepted_version(cut, row, record['name'])
                    verify_commitments(cut, record)
                    verify_copies(cut, record, cached)
                    cut._check_current()
                    return cached
        with self._opening_io(cut):
            raw = opening_state(self, cut, row)
        if cache_key is not None and isinstance(raw, bytes) and ids.cid(raw) == record['state_cid']:
            self._verified_faa_states[cache_key] = raw
            self._verified_faa_pages.pop(cache_key, None)
        return raw

    @contextmanager
    def _opening_io(self, cut):
        suspended = self._opening_measurement.get()
        if suspended is None or suspended[0] is not cut or suspended[1] != threading.get_ident():
            yield
        else:
            with suspended[2]():
                yield

    def _refresh_target_head(self,*,deadline,cancel):
        """Supply original native input after an obsolete read, never send it.

        The failed cut stays refused. Only a subsequent complete read may use
        the new head, with its full matching signed view and live proof. An
        existing pending operation retains its exact auth/body/deadline.
        """
        from mesh.participant.session import HeadKeeper
        keeper=getattr(getattr(self.learner,'session',None),'keeper',None)
        if not isinstance(keeper,HeadKeeper):return
        try:keeper.adopt_current(deadline=deadline,cancel=cancel)
        except DynError as exc:
            if (cancel is not None and cancel.is_set()) or exc.status not in (
                    D.HEAD_BELOW_FLOOR,D.HEAD_STALE,D.RETRY_UNAVAILABLE,D.REFUSED_DEADLINE):raise

    def _opening_snapshot(self,*,deadline,cancel,cut=None):
        """Serialize the full LOCAL opening read with accepted-head adoption.

        Native target IO precedes the source comparison. The independent
        physical E/F measurement may overlap adoption. Its original cut and
        the matching signed learner view must still close under both locks.
        """
        learner=self.learner
        learner._check()
        # Opening provider construction can replay the READY journal. Wait for
        # its locks before acquiring the learner and accepted-head locks.
        from mesh.runtime.committed_reads import ReadBudget
        provider_budget = ReadBudget(deadline, cancel)
        with provider_budget.locked(self._lock), ExitStack() as startup:
            if self._opening is None:
                startup.enter_context(provider_budget.locked(self.journal.lock))
            opening = self.opening
            provider_budget.check()
        with ExitStack() as preparation:
            cpu_seeds = learner.run_object.get('cpu_lifecycle', {}).get('v') == 2
            if cpu_seeds or S.is_native_owner_layout(learner.run_object):
                if cut is None:
                    cut = opening._cut(deadline, cancel)
                deadline = min(deadline, cut.budget.deadline)
            if cpu_seeds:
                from mesh.runtime.cpu_trunk_seed import prepare_opening_seeds
                # Build the same accepted source under its own read lock.
                # The independent numerical initializer only needs this cut's
                # signed recipe. It must not hold the learner and keeper locks
                # through tensor allocation. The closing read consumes it once
                # and checks all original physical E/F bytes and live guards.
                preparation.enter_context(prepare_opening_seeds(cut, 1))
                provider_budget.check()
            keeper = learner.session.keeper
            with ExitStack() as guards:
                def acquire():
                    learner._observation_locks(deadline,cancel)
                    guards.callback(learner._lock.release)
                    guards.callback(keeper._lock.release)
                    require(not self._closed and not self._closing, D.REFUSED_STATE)
                    require(not learner.closed and not learner.stopped and not learner.gate.revoked
                        and learner._view_env is not None,D.REFUSED_STATE)
                    accepted = keeper.current()
                    require(accepted is not None,D.HEAD_STALE)
                    require(envelope.open_envelope(learner._view_env)['_body']['head_cid']==accepted.head_cid,
                        D.HEAD_BELOW_FLOOR,'opening read requires its matching current signed view')
                    if cut is not None:
                        cut._check_current()

                @contextmanager
                def measure():
                    # The original cut checks each E/F page and both receipts
                    # under its own budget. A new head, fence or stopped rank
                    # during the physical measurement must refuse at reentry.
                    guards.close()
                    yield
                    acquire()

                acquire()
                options = {} if cut is None else dict(cut=cut)
                if cut is not None and learner.run_object.get('cpu_lifecycle', {}).get('v') == 2:
                    options['readiness_scope'] = measure
                elif cut is not None:
                    token = self._opening_measurement.set((cut, threading.get_ident(), measure))
                    preparation.callback(self._opening_measurement.reset, token)
                result = opening.snapshot(deadline=deadline, **options)
                if cut is not None:
                    cut._participant_fences()
                    learner._check()
                    cut._check_current()
                return result

    def _target_openings(self, cut, checks, workers):
        from mesh.runtime.cpu_trunk_seed import split_opening_seed_context

        def measure(count):
            with cbor.decoding_scope():
                for _ in range(count):
                    result = self._opening_snapshot(deadline=cut.budget.deadline,
                        cancel=cut.budget.cancel, cut=cut)
            return result

        # The native reads have all returned. Each kernel closes its original
        # physical E/F and FAA measurements against the same live cut. Only
        # the detached, individually computed numerical seeds cross threads.
        per_kernel = checks // 2
        context = split_opening_seed_context(cut, per_kernel)
        if context is None:
            return measure(checks)
        sibling = workers.submit(context.run, measure, per_kernel)
        local = measure(per_kernel)
        other = sibling.result()
        require(local['source_head_cid'] == other['source_head_cid'] == cut.head_cid
            and local['proof'] == other['proof'], D.REFUSED_DIGEST)
        self.learner._check()
        cut._check_current()
        return max((local, other), key=lambda row: row['clock_unix_ms'])

    def _sign_cpu_work(self, report, run, deadline, cancel):
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_state_transfer import _bounded_statements

        raw = S.CPU_WORK_REPORTS.encode(report)
        budget = ReadBudget(deadline, cancel)
        db = self.journal.db

        def retained(execute):
            row = execute('SELECT report,signed FROM trainer_cpu_work WHERE capture_seq=?',
                          (report['capture_seq'],)).fetchone()
            if row is None:
                return None
            saved_report, signed = row
            require(saved_report == raw, D.PAYLOAD_FORK, 'CPU work retry changed original capture/deadline')
            require(envelope.verify('cpu-work-report', signed, self.learner.identity.node_pubkey).body_bytes
                    == raw, D.REFUSED_DIGEST)
            return signed

        with self.live_journal(budget), budget.locked(self.journal.lock):
            with _bounded_statements(db, deadline, cancel) as execute:
                signed = retained(execute)
            if signed is not None:
                return dict(signed=signed)

            cut = self.reads.cut(deadline=deadline, cancel=cancel)
            require(S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(run), D.WRONG_RUN)
            grant = cut.issued_range(report['range_id'])
            current = cut.lookup_range(report['range_id'])
            require(current == grant and grant['part_count'] == 1 and grant['token_count'] == 8, D.REFUSED_BINDING)
            subject = next((s for s in run['cpu_execution']['subjects']
                            if s['participant_id'] == self.learner.pid), None)
            require(subject is not None and subject['node_pubkey'] == self.learner.identity.node_pubkey, D.REFUSED_AUTH)
            measurement = S.CPU_EXECUTION_MEASUREMENT.decode(envelope.open_envelope(subject['measurement'])['body'])
            require(report['package_digest'] == measurement['package_digest'], D.REFUSED_PACKAGE)
            expiry = report['original_deadline_unix_ms']
            require(expiry <= measurement['expiry_unix_ms'], D.REFUSED_DEADLINE)

            def check_work_deadline():
                require(time.time_ns() // 1_000_000 < expiry, D.REFUSED_DEADLINE)

            # Competing openers can both miss the first read. Reserve the
            # writer and re-read the original before creating any signature.
            with _bounded_statements(db, cut.budget.deadline, cut.budget.cancel,
                                     check_source=check_work_deadline) as execute:
                execute('BEGIN IMMEDIATE')
                try:
                    signed = retained(execute)
                    if signed is None:
                        cut._participant_fences()
                        cut._check_current()
                        check_work_deadline()
                        signed = envelope.sign('cpu-work-report', raw, self.learner.identity.seed)
                        require(len(signed) <= 4096, D.REFUSED_LIMIT, 'original G signed-report cap exceeded')
                        execute('INSERT INTO trainer_cpu_work VALUES (?,?,?)', (report['capture_seq'], raw, signed))
                    execute('COMMIT')
                finally:
                    if db.in_transaction:
                        db.execute('ROLLBACK')
            return dict(signed=signed)

    # Sealed outage.relay_loss_wait_s only: the same refusal of the same question is printed once, and then
    # one line every this many seconds that says how often it was given since.
    _REFUSAL_LINE_EVERY_S = 30.0

    def _say_refusal(self, op, exc, *, clock=time.monotonic, out=None):
        """One plain line per refusal. In a run that seals ``outage.relay_loss_wait_s`` a rank holds its
        step and asks again for as long as the supervisor has no usable head (minutes after a control
        store stall): the same line 20 times a second (49,563 lines in the first production run on
        hardware) says nothing the first did not. There the line is printed when the question or the
        answer changes, and every 30 s with the number of repeats. Without the sealed key: every time,
        as before."""
        import sys as _sys
        out = _sys.stderr if out is None else out
        text = f'[supervisor-fleet] {op} refused: {exc.status.name} {exc}'
        from mesh.runtime.join_provider import _sealed_relay_loss_wait_s
        if _sealed_relay_loss_wait_s(getattr(self.learner, 'run_object', None)) is None:
            print(text, file=out, flush=True)
            return
        with self._refusal_lines_lock:
            now = clock()
            first, count = self._refusal_lines.get(text, (None, 0))
            if first is not None and now - first < self._REFUSAL_LINE_EVERY_S:
                self._refusal_lines[text] = (first, count + 1)
                return
            if len(self._refusal_lines) > 256:
                self._refusal_lines.clear()
            self._refusal_lines[text] = (now, 0)
        if count:
            text += (f' (the same answer {count} more times in the last {now - first:.0f} s; '
                     f'it is printed again every {self._REFUSAL_LINE_EVERY_S:.0f} s while it lasts)')
        print(text, file=out, flush=True)

    _refusal_lines: dict = {}
    _refusal_lines_lock = threading.Lock()

    def request(self, op, body, *, deadline, cancel):
        try:
            return self._request_inner(op, body, deadline=deadline, cancel=cancel)
        except DynError as exc:
            self._say_refusal(op, exc)
            raise

    def _request_inner(self, op, body, *, deadline, cancel):
        require(not self._closed and not self._closing and deadline is not None, D.REFUSED_STATE)
        require(time.monotonic() < deadline and not (cancel and cancel.is_set()), D.REFUSED_DEADLINE)
        if op == 'NativeFaaCopyWork':
            from mesh.runtime.fleet_native_faa_round_copies import work
            return work(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeFaaRoundWork':
            from mesh.runtime.fleet_native_faa_round_verifier import work
            return work(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeFaaRoundSign':
            from mesh.runtime.fleet_native_faa_round_verifier import sign
            return sign(self, body, deadline=deadline, cancel=cancel)
        if op in ('NativeFaaFirstWork', 'NativeFaaFirstSign'):
            from mesh.runtime.fleet_native_faa_verifier import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op in ('NativeFirstProofWork', 'NativeFirstProofSign'):
            from mesh.runtime.fleet_native_first_proof import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op == 'NativeBatchInputs':
            from mesh.runtime.fleet_native_input import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op in ('NativeReplayClock', 'NativeReplayClockBind', 'NativeReplayClockRead'):
            from mesh.runtime.fleet_native_replay_clock import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op == 'NativeReplayBatchInputs':
            from mesh.runtime.fleet_native_replay_inputs import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeRecomputeSource':
            from mesh.runtime.fleet_native_recompute_source import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op in ('NativeCheckpointSource', 'NativeCheckpointRead'):
            from mesh.runtime.fleet_native_checkpoint_source import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op == 'NativeScheduledWorker':
            from mesh.runtime.native_scheduled_worker import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeGrantRelay':
            from mesh.runtime.native_grant_route import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeVerificationInbox':
            from mesh.runtime.fleet_native_verifier_inbox import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeReplayWorkerSource':
            from mesh.runtime.fleet_native_worker_source import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeReplayWorkerContext':
            from mesh.runtime.fleet_native_worker_source import context
            return context(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeReplayWorkerRead':
            from mesh.runtime.fleet_native_worker_source import read
            return read(self, body, deadline=deadline, cancel=cancel)
        if self.native_owner_pipeline is not None and op in self.native_owner_pipeline.operations:
            return self.native_owner_pipeline.request(op, body, deadline=deadline, cancel=cancel)
        if op == 'NativeFoldOwnerWork':
            from mesh.runtime.fleet_native_owner_publication import request
            return request(self,body,deadline=deadline,cancel=cancel)
        if op == 'NativeFoldPacketWork':
            from mesh.runtime.fleet_native_fold_work import request
            return request(self,body,deadline=deadline,cancel=cancel)
        if op == 'NativeTrainedProofWork':
            from mesh.runtime.fleet_native_trained_verifier_work import work
            return work(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeTrainedProofSign':
            from mesh.runtime.fleet_native_trained_proof import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op in ('NativeFoldObservationSign', 'NativeFoldObservationRead'):
            from mesh.runtime.fleet_native_fold_observation import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op == 'NativeFoldSourceContext':
            from mesh.runtime.fleet_native_fold_query import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeHydrate':
            from mesh.runtime.fleet_native_hydration import supervisor_hydrate
            return supervisor_hydrate(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeTrunkInstalled':
            require(self.native_trunk_receiver is not None, D.RETRY_UNAVAILABLE)
            return self.native_trunk_receiver.report(body, deadline=deadline, cancel=cancel)
        if op == 'NativeFaaColdInstalled':
            require(self.native_faa_receiver is not None, D.RETRY_UNAVAILABLE)
            return self.native_faa_receiver.report(body, deadline=deadline, cancel=cancel)
        if op in ('NativeFaaSnapshot', 'NativeFaaTarget'):
            from mesh.runtime.fleet_native_faa import TARGET, request
            return request(self, body, deadline=deadline, cancel=cancel, discover=op == TARGET)
        if op == 'NativeFoldSourceRead':
            from mesh.runtime.fleet_native_fold_source import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op in ('NativeReplayJobSign', 'NativeReplayObservationSign', 'NativeReplayJobRead', 'NativeReplayWorkerBatch', 'NativeReplayObservationRead', 'NativeReplayWorkerClock', 'NativeReplayWorkerSources'):
            from mesh.runtime.fleet_native_job_transport import request
            return request(self, op, body, deadline=deadline, cancel=cancel)
        if op in ('NativeSource', 'NativeSourceRead'):
            from mesh.runtime.fleet_native_artifacts import SupervisorNativeArtifacts
            return SupervisorNativeArtifacts(self).request(op, body, deadline=deadline, cancel=cancel)
        if op in ('NativeClass', 'NativeClassCheck'):
            from mesh.runtime.fleet_native_window import supervisor_class
            return supervisor_class(self, op, body, deadline=deadline, cancel=cancel)
        if op in ('NativeStateSnapshot','NativeStateInstalled'):
            from mesh.runtime.fleet_native_state import SupervisorNativeState
            return SupervisorNativeState(self).request(op,body,deadline=deadline,cancel=cancel)
        if op == 'NativeTrainingCommitSign':
            from mesh.runtime.fleet_native_training import commitment_request
            return commitment_request(self,body,deadline=deadline,cancel=cancel)
        if op == 'NativeLearnerReplayState':
            from mesh.runtime.fleet_native_sender_state import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeFaaWorkSign':
            from mesh.runtime.native_faa_work import sign
            return sign(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeProductiveObservation':
            from mesh.runtime.native_productive_observation import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeTrainingReceipt':
            from mesh.runtime.fleet_native_training_receipt import request
            return request(self, body, deadline=deadline, cancel=cancel)
        if op == 'NativeTrainingSign':
            from mesh.runtime.fleet_native_training import request
            return request(self,body,deadline=deadline,cancel=cancel)
        if op in ('NativeContributionPrepare','NativeContributionRead','NativeContributionPending'):
            from mesh.runtime.fleet_native_contribution import request
            return request(self,op,body,deadline=deadline,cancel=cancel)
        if op in ('NativeBlockContributionPrepare','NativeBlockContributionRead','NativeBlockContributionPending'):
            from mesh.runtime.fleet_native_block_contribution import request
            return request(self,op,body,deadline=deadline,cancel=cancel)
        if op == 'NativeOwnerNumericalCapture':
            from mesh.runtime.fleet_native_owner_capture import request
            return request(self,body,deadline=deadline,cancel=cancel)
        if op in ('NativeDeparturePrepare','NativeDepartureProof','NativeDepartureObserve','NativeDepartureInbox'):
            from mesh.runtime.fleet_native_departure import request
            return request(self,op,body,deadline=deadline,cancel=cancel)
        if op in ('NativeHandoffSnapshot', 'NativeHandoffInstalled',
                  'NativeHandoffObserve', 'NativeHandoffDonor', 'NativeHandoffWork'):
            from mesh.runtime.fleet_native_handoff import geometry
            geometry(self.learner.run_object)
            require(self.native_handoff_pipeline is not None, D.RETRY_UNAVAILABLE)
            return self.native_handoff_pipeline.request(op,body,deadline=deadline,cancel=cancel)
        if op in ('NativeBootstrap', 'NativeBootstrapInstalled'):
            from mesh.runtime.fleet_native_bootstrap import supervisor_bootstrap
            return supervisor_bootstrap(self,op,body,deadline=deadline,cancel=cancel)
        if op == 'NativeOpeningReadyObserve':
            from mesh.runtime.fleet_native_opening import observe_ready
            return observe_ready(self,body,deadline=deadline,cancel=cancel)
        if op == 'NativeOpeningComplete':
            from mesh.runtime.fleet_native_opening import observe_complete
            return observe_complete(self,body,deadline=deadline,cancel=cancel)
        if op == 'NativeDrainObserve':
            require(self.native_drain_sources is not None, D.RETRY_UNAVAILABLE)
            return self.native_drain_sources.request(body, deadline=deadline, cancel=cancel)
        if op == 'NativeDrainFinish':
            require(self.native_departure is not None, D.RETRY_UNAVAILABLE)
            return self.native_departure.request(body, deadline=deadline, cancel=cancel)
        if op == 'NativeCausalNativeExport':
            from mesh.runtime.native_cut_evidence import supervisor_export
            return supervisor_export(self, body, deadline=deadline, cancel=cancel)
        if op == 'CpuDrainFinish':
            require(self.cpu_departure is not None,D.RETRY_UNAVAILABLE)
            return self.cpu_departure.request(body,deadline=deadline,cancel=cancel)
        self.learner._check()
        if op == 'CpuHydrate':
            from mesh.runtime.fleet_cpu_hydration import supervisor_hydrate
            return supervisor_hydrate(self,body,deadline=deadline,cancel=cancel)
        if op == 'CpuDrainControls':
            from mesh.runtime.committed_reads import ReadBudget
            require(body == {},D.REFUSED_BINDING)
            budget=ReadBudget(deadline,cancel)
            with budget.locked(self.learner._lock):
                view=self.learner.gate.view
                require(view is not None,D.HEAD_STALE)
                result=dict(view=cbor.encode(view))
                budget.check()
                return result
        if op == 'CpuDrainObserve':
            require(body == {},D.REFUSED_BINDING)
            require(self.cpu_drain_sources is not None,D.RETRY_UNAVAILABLE)
            observed=self.cpu_drain_sources.observe(deadline=deadline,cancel=cancel)
            if observed is None:
                return dict(order=b'',held_blocks=[],states=[],completed_blocks=[],head_cid=b'',complete=False)
            return dict(order=observed.order_bytes,held_blocks=list(observed.held_blocks),
                states=[dict(block=b,state=state,own_term=term,**({} if attempt is None else dict(attempt_id=attempt)))
                    for b,state,term,attempt in observed.states],completed_blocks=list(observed.completed_blocks),
                head_cid=observed.head_cid,complete=observed.complete)
        if op in ('CpuHandoffPrepare','CpuHandoffSnapshot','CpuHandoffInstalled'):
            require(self.cpu_handoff_pipeline is not None, D.RETRY_UNAVAILABLE)
            return self.cpu_handoff_pipeline.request(op, body, deadline=deadline, cancel=cancel)
        if op in ('OwnerSend','OwnerSendMany'):
            logging.getLogger(__name__).warning('OwnerSend current view verified remaining_s=%.3f',
                deadline-time.monotonic())
        if op == 'OwnerHead':
            from mesh.runtime.committed_reads import ReadBudget
            require(set(body) in (set(),{'after'}),D.REFUSED_BINDING)
            after=body.get('after')
            if 'after' in body:
                require(type(after) is bytes and ids.is_cid(after),D.REFUSED_BINDING)
            keeper=self.learner.session.keeper
            budget=ReadBudget(deadline,cancel)
            def current():
                with budget.locked(keeper._lock):
                    accepted=keeper.current()
                    require(accepted is not None,D.HEAD_STALE)
                    require(keeper.acceptor.adopted is accepted and keeper.acceptor.floor is not None
                        and keeper.acceptor.floor.head_cid == accepted.head_cid
                        and accepted.head_cid not in keeper.acceptor.disqualified,D.HEAD_BELOW_FLOOR)
                    if time.time_ns()//1_000_000-accepted.head['time_unix_ms'] > self.learner.run_object['limits']['rpc_submit_deadline_ms']//2:
                        self.learner.session.poller.request_head_refresh_once(accepted.head_cid)
                    budget.check()
                    return accepted
            # Pure pacing reads may wait for an actual accepted successor.
            # Leave at least half this ORIGINAL query's remaining allocation
            # for the closing full learner check and authenticated MAC reply.
            # This wait neither creates nor changes a pending mutation.
            until=time.monotonic()+min(.5,max(0,deadline-time.monotonic())*.5)
            while True:
                accepted=current()
                remaining=until-time.monotonic()
                if after is None or accepted.head_cid!=after or remaining<=0:break
                time.sleep(min(.02,remaining))
            if after is not None:
                self.learner._check()
                accepted=current()
            return dict(head=accepted.head_env)
        if op in ('CpuInitialObserve', 'CpuInitialSnapshot', 'CpuInitialInstalled'):
            from mesh.runtime.fleet_cpu_bootstrap import supervisor_initial
            return supervisor_initial(self, op, body, deadline=deadline, cancel=cancel)
        if op == 'CpuOpeningReadyObserve':
            from mesh.runtime.fleet_cpu_opening import observe_ready
            started=time.monotonic()
            read_end=started+max(0,deadline-started)*.8
            try:
                return observe_ready(self,body,deadline=read_end)
            except DynError as exc:
                now=time.monotonic()
                if exc.status == D.REFUSED_DEADLINE and read_end <= now < deadline:
                    # Only the original IO slice expired. Return no READY
                    # proof before the MAC caller expires, so a later query
                    # can obtain its own complete current source. An early
                    # authority deadline refusal retains its original status.
                    raise DynError(D.RETRY_UNAVAILABLE,'READY observation read slice expired') from None
                raise
        if op in ('CpuFaaSnapshot','CpuFaaInstalled'):
            from mesh.runtime.fleet_cpu_faa import supervisor_faa
            return supervisor_faa(self,op,body,deadline=deadline,cancel=cancel)
        if op == 'CpuFaaSeedAuthority':
            from mesh.runtime.fleet_cpu_faa import supervisor_seed_authority
            return supervisor_seed_authority(self,body,deadline=deadline,cancel=cancel)
        if op in ('CpuCohortStep','CpuFaaRoundContext','CpuFaaTrainedSnapshot','CpuFaaTrainedInstalled'):
            require(self.cpu_faa_pipeline is not None,D.RETRY_UNAVAILABLE)
            return self.cpu_faa_pipeline.request(op,body,deadline=deadline,cancel=cancel)
        if op in ('CpuFaaWorkContext','CpuFaaWorkImported'):
            from mesh.runtime.fleet_cpu_faa_packet import supervisor_source
            # These are PURE source queries, including full native RelaySet
            # proofs. Reserve response time inside this same MAC budget, as
            # OwnerRelays does. An unavailable proof must refuse before IPC
            # expiry rather than closing an otherwise live rank channel.
            started=time.monotonic()
            query_end=started+max(0,deadline-started)*.8
            try:return supervisor_source(self,op,body,deadline=query_end,cancel=cancel)
            except DynError as exc:
                if exc.status==D.REFUSED_DEADLINE and time.monotonic()<deadline:
                    raise DynError(D.RETRY_UNAVAILABLE,'CPU FAA source query allocation expired') from None
                raise
        if op == 'CpuFaaWorkPrepare':
            from mesh.runtime.fleet_cpu_faa_work import supervisor_prepare
            return supervisor_prepare(self,body,deadline=deadline,cancel=cancel)
        if op == 'OwnerRelays':
            require(set(body) in (set(), {'peer_id'}, {'peer_id','opening'},
                {'peer_ids','exact'}, {'peer_ids','opening'}, {'peer_ids','opening','exact'},
                {'peer_ids','opening','exact','all_current'},
                {'peer_groups','opening'},{'peer_groups','opening','exact'},
                {'peer_groups','opening','preparation'},{'peer_groups','opening','exact','final_range_ids'}),D.REFUSED_BINDING)
            if 'exact' in body:require(body['exact'] is True,D.REFUSED_BINDING)
            if 'preparation' in body:require(body['preparation'] is True,D.REFUSED_BINDING)
            if 'all_current' in body:require(body['all_current'] is True,D.REFUSED_BINDING)
            if 'opening' in body:
                require(body['opening'] is True,D.REFUSED_BINDING)
            if 'peer_id' in body:
                require(type(body['peer_id']) is bytes,D.NOT_IN_RELAY_SET)
            if 'peer_ids' in body:
                require(type(body['peer_ids']) is list and 0 < len(body['peer_ids']) <= 7
                    and all(type(peer) is bytes for peer in body['peer_ids'])
                    and len(set(body['peer_ids'])) == len(body['peer_ids']),D.NOT_IN_RELAY_SET)
            if 'peer_groups' in body:
                from mesh.runtime import cpu_lifecycle as L,cpu_faa_work as W
                L.work_policy(self.learner.run_object)
                require(type(body['peer_groups']) is dict and set(body['peer_groups'])==set(W.KERNELS),D.REFUSED_BINDING)
                for peers in body['peer_groups'].values():
                    require(type(peers) is list and 0<len(peers)<=7
                        and all(type(peer) is bytes for peer in peers)
                        and len(set(peers))==len(peers),D.NOT_IN_RELAY_SET)
            # This read has no durable mutation/ambiguous outcome. Reserve
            # return time INSIDE the original IPC budget so unavailable
            # native evidence returns a refusal instead of killing the MAC
            # channel at its deadline. Every native proof uses this smaller
            # budget; the rank may make a fresh query in its sealed startup
            # window, never extend a pending mutation or late response.
            query_start = time.monotonic()
            require(query_start < deadline, D.REFUSED_DEADLINE)
            query_end = query_start + (deadline-query_start) * .8
            try:
                cut = self.reads.cut(deadline=query_end,cancel=cancel)
                if 'peer_groups' in body:
                    from concurrent.futures import ThreadPoolExecutor
                    from mesh.runtime.cpu_trunk_seed import prepare_opening_seeds
                    # ONE original read owns this immutable source and budget.
                    # Both independent proof sets still issue every original
                    # signed native request; no eligibility result is shared.
                    with ThreadPoolExecutor(max_workers=2,thread_name_prefix='joined-relay-targets') as workers:
                        jobs={name:workers.submit(cut.current_relays,peers,exact=body.get('exact',False))
                            for name,peers in body['peer_groups'].items()}
                        if 'final_range_ids' in body:
                            from mesh.runtime.fleet_cpu_capture import supervisor_capture_context
                            ranges = body['final_range_ids']
                            require(type(ranges) is list and len(ranges) == 4 and
                                cut.participant_id != cut._run['cpu_ownership']['initial_holder'], D.REFUSED_BINDING)
                            # The receiver's third complete TRAINING observation
                            # and original G receipts run during the six Gets.
                            # All three observations close on this one live cut.
                            work = supervisor_capture_context(self, dict(range_ids=ranges, opening=True),
                                cut=cut, deadline=cut.budget.deadline, cancel=cancel)
                        checks = len(jobs) * (2 if body.get('preparation') else 1)
                        with prepare_opening_seeds(cut, checks, workers=workers):
                            selected = {name: job.result() for name, job in jobs.items()}
                            opening = self._target_openings(cut, checks, workers)
                    result = dict(peer_groups=selected, source_head_cid=cut.head_cid, opening=opening)
                    if 'final_range_ids' in body:
                        require(work['source_head_cid'] == opening['source_head_cid'] == cut.head_cid
                            and work['opening']['proof'] == opening['proof']
                            and work['opening']['run_status'] == 'TRAINING', D.REFUSED_BINDING)
                        result['work_available'] = work['available']
                elif (set(body) == {'peer_ids', 'opening', 'exact'}
                      and self.learner.run_object.get('cpu_lifecycle', {}).get('v') == 2):
                    from concurrent.futures import ThreadPoolExecutor
                    from mesh.runtime.cpu_trunk_seed import prepare_opening_seeds

                    # Only the numerical initializer can precede the native
                    # results. Close the full opening proof after every exact
                    # recipient answers, using the same cut and deadline.
                    with ThreadPoolExecutor(1, thread_name_prefix='owner-exact-relays') as worker:
                        peers = worker.submit(cut.current_relays, body['peer_ids'], exact=True)
                        with prepare_opening_seeds(cut, 1):
                            selected = peers.result()
                            opening = self._opening_snapshot(deadline=cut.budget.deadline,
                                cancel=cancel, cut=cut)
                    result = dict(relays=selected, source_head_cid=cut.head_cid, opening=opening)
                elif 'peer_ids' in body:
                    if body.get('all_current'):
                        peers=[entry['peer_id'] for entry in cut._relay_candidates()['entries']]
                        require(set(body['peer_ids'])<=set(peers),D.NOT_IN_RELAY_SET)
                        # NEW seed preparation needs a coherent physical
                        # serving set, not only its possibly lagging target.
                        # Every peer supplies its OWN full current proof at
                        # this same cut and original query allocation.
                        current={entry['peer_id']:entry for entry in cut.current_relays(peers,exact=True)}
                        selected=[current[peer] for peer in body['peer_ids']]
                    else:selected=cut.current_relays(body['peer_ids'],exact=body.get('exact',False))
                    result = dict(relays=selected,
                        source_head_cid=cut.head_cid)
                else:
                    result = (dict(relay=cut.current_relay(body['peer_id']),source_head_cid=cut.head_cid)
                        if 'peer_id' in body else dict(relays=cut.relay_set()))
                if body.get('opening') and 'opening' not in result:
                    # Keep the original complete opening snapshot and target
                    # in ONE current cut. Separate MAC reads can spend the
                    # fresh native transition's entire window between them.
                    result['opening'] = self._opening_snapshot(deadline=cut.budget.deadline,cancel=cancel,cut=cut)
                elif not body.get('opening'):
                    cut._participant_fences()
                    # The paired local snapshot performs these same closing
                    # checks before releasing its accepted-floor section.
                    self.learner._check()
                    cut._check_current()
                if os.environ.get('MESH_DYN_TRACE')=='1':
                    logging.getLogger(__name__).warning('OwnerRelays completed head_seq=%s exact=%s',
                        cut._head['seq'],body.get('exact',False))
            except DynError as exc:
                if exc.status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                    self._refresh_target_head(deadline=query_end,cancel=cancel)
                if exc.status == D.REFUSED_DEADLINE and time.monotonic() < deadline:
                    # The IO allocation expired; the original IPC request is
                    # still live. Return NO proof and a retryable refusal.
                    raise DynError(D.RETRY_UNAVAILABLE, 'current relay evidence query unavailable') from None
                raise
            return result
        if op == 'CpuTrainedCaptureContext':
            from mesh.runtime.fleet_cpu_capture import supervisor_capture_context
            started=time.monotonic()
            end=started+max(0,deadline-started)*.8
            try:return supervisor_capture_context(self,body,deadline=end,cancel=cancel)
            except DynError as exc:
                if exc.status==D.REFUSED_DEADLINE and time.monotonic()<deadline:
                    raise DynError(D.RETRY_UNAVAILABLE,'CPU capture source query allocation expired') from None
                raise
        if op == 'CpuTrainedCapture':
            from mesh.runtime.fleet_cpu_capture import supervisor_capture
            return supervisor_capture(self, body, deadline=deadline, cancel=cancel)
        if op == 'CpuTrainedCaptureStatus':
            from mesh.runtime.fleet_cpu_capture import supervisor_capture_status
            return supervisor_capture_status(self, body, deadline=deadline, cancel=cancel)
        if op == 'CpuContributionPrepare':
            from mesh.runtime.fleet_cpu_contribution import supervisor_prepare
            return supervisor_prepare(self, body, deadline=deadline, cancel=cancel)
        if op == 'CpuContributionPending':
            from mesh.runtime.fleet_cpu_contribution import supervisor_pending
            return supervisor_pending(self, body, deadline=deadline, cancel=cancel)
        if op in ('CpuFoldCandidate','CpuTrainedObserve','CpuTrainedSnapshot','CpuTrainedInstalled'):
            require(self.cpu_owner_pipeline is not None,D.RETRY_UNAVAILABLE)
            return self.cpu_owner_pipeline.request(op,body,deadline=deadline,cancel=cancel)
        if op == 'CpuWorkSign':
            require(set(body) == {'report'}, D.REFUSED_BINDING)
            run = self.learner.run_object
            report = S.validate_cpu_work_report(run,body['report'])
            require(run['v'] == 2 and run.get('cpu_execution', {}).get('work_verifier') == 'bit-exact-cpu-replay-v1'
                and S.binding_of(report) == S.binding_of(run)
                and (report['participant_id'], report['incarnation'], report['recipe_cid']) ==
                    (self.learner.pid, self.learner.inc, run['model']['recipe_cid']), D.REFUSED_POLICY)
            return self._sign_cpu_work(report, run, deadline, cancel)
        if op == 'TrainerMounts':
            require(body == {}, D.REFUSED_BINDING)
            opening_ready = False
            if ('cpu_lifecycle' in self.learner.run_object or
                    S.is_native_owner_layout(self.learner.run_object)):
                observed = self.opening.observe(deadline=deadline, cancel=cancel)
                from mesh.control import open_admission as _OA_tm
                opening_ready = observed.run_status == 'TRAINING' and (
                    observed.proof is not None
                    or _OA_tm.allow_zero_learners(self.learner.run_object)
                )
            owner_pipeline = (self.native_owner_pipeline
                if S.is_native_owner_layout(self.learner.run_object)
                else self.cpu_owner_pipeline)
            native_faa = self.native_faa_receiver
            v1_faa = (
                native_faa is None
                and self.learner.run_object.get('native_faa_seed', {}).get('v') == 1
            )
            is_open_admitted_learner = False
            if S.legacy_trunk_home_enabled(self.learner.run_object) and opening_ready and not S.is_native_reserved(self.learner.run_object, self.learner.pid, self.learner.inc):
                from mesh.control import open_admission as _OA
                if _OA.is_enabled(self.learner.run_object):
                    try:
                        cut = self.reads.cut(deadline=deadline, cancel=cancel)
                        admit_reader = getattr(cut, '_open_admission_reader', None)
                        if admit_reader is not None:
                            is_open_admitted_learner = admit_reader.is_admitted(
                                self.learner.pid,
                                self.learner.inc,
                                now_ms=cut._head.get('time_unix_ms'),
                            )
                    except DynError:
                        is_open_admitted_learner = False
            legacy_reserved_learner = (
                S.legacy_trunk_home_enabled(self.learner.run_object)
                and (
                    S.is_native_reserved(self.learner.run_object, self.learner.pid, self.learner.inc)
                    or is_open_admitted_learner
                )
                and opening_ready
            )
            legacy_rejoin_faa = (
                (self.learner.inc > 1 or legacy_reserved_learner)
                and S.trunk_authority_of(self.learner.run_object) == S.TRUNK_AUTHORITY_LEGACY_HOME
                and opening_ready
            )
            faa_installed = (
                (
                    (native_faa.installed_for(cancel) or legacy_rejoin_faa)
                    if native_faa is not None
                    else (v1_faa and opening_ready)
                )
                if S.is_native_owner_layout(self.learner.run_object)
                else self.cpu_faa_pipeline is not None
            )
            faa_productive = native_faa is None or (opening_ready and faa_installed and self.journal.same_boot
                and (True if 'native_faa_mount' not in self.learner.run_object
                     else native_faa.productive_for(cancel, deadline=deadline, opening_head=observed.source_head_cid)))
            hydration_missing = False
            from mesh.runtime.fleet_native_hydration import legacy_home_selected, selected as native_hydration_selected
            learner = self.learner
            if self.native_trunk_receiver is not None:
                from mesh.control.native_learner_roster import trains
                if native_hydration_selected(learner.run_object) and trains(learner.run_object, learner.pid, learner.inc):
                    hydration_missing = not (cancel is not None and not cancel.is_set()
                        and getattr(learner.gate, 'hydration_channel', None) is cancel and learner.gate.learner_hydrated)
            elif legacy_home_selected(learner.run_object):
                hydration_missing = not (cancel is not None and not cancel.is_set()
                    and getattr(learner.gate, 'hydration_channel', None) is cancel and learner.gate.learner_hydrated)
            missing=[*(['native-learner-hydration'] if hydration_missing else []),
                *(['owner-capture-fold-install']
                if (owner_pipeline is None and not legacy_reserved_learner) or not self.journal.same_boot else []),
                *([] if opening_ready else ['opening-ready-source']),
                *(['faa-exact-install'] if not faa_installed or not self.journal.same_boot else []),
                *([] if faa_productive else ['native-faa-productive-round']),
                *(['exact-handoff'] if (self.native_handoff_pipeline is None
                    if S.is_native_owner_layout(self.learner.run_object)
                    else self.cpu_handoff_pipeline is None) or not self.journal.same_boot else []),
                *(['drain-departure'] if (self.native_departure is None or not self.native_departure.node_managed
                    if S.is_native_owner_layout(self.learner.run_object)
                    else self.cpu_departure is None or not self.cpu_departure.node_managed) else []),
            ]
            if 'verification_policy' in self.learner.run_object:
                from mesh.runtime.native_verification_grants import mounted
                if not opening_ready or not self.journal.same_boot or not mounted(
                        self, deadline=deadline, cancel=cancel, opening_head=observed.source_head_cid):
                    missing.append('lt-g-selection-accounting')
                if opening_ready and self.native_owner_pipeline is not None and self.journal.same_boot:
                    self.native_owner_pipeline.accepted_result(deadline=deadline, cancel=cancel,
                        opening_head=observed.source_head_cid)
                else:
                    missing.append('lt-accepted-result-source')
                from mesh.runtime.native_trainer_sources import mounted as native_sources
                if (not opening_ready or self.native_owner_pipeline is None or not self.journal.same_boot
                        or not native_sources(self, deadline=deadline, cancel=cancel,
                                              opening_head=observed.source_head_cid)):
                    missing.extend(('lt-qualified-isolated-backend', 'lt-async-productive-source'))
            return dict(ready=not missing,missing=missing)
        if op in ('CpuCausalExport','CpuCausalNativeExport'):
            from mesh.runtime.accepted_cut_export import supervisor_export
            if op == 'CpuCausalNativeExport' and type(body) is dict and set(body) == {'after'}:
                # The same OwnerHead wait/learner checks open the physical
                # export before a second rank round trip can age the new head.
                opening = self.request('OwnerHead', body, deadline=deadline, cancel=cancel)
                raw = opening['head']
                head = S.CONTROL_HEAD.decode(envelope.open_envelope(raw)['body'])
                cid = ids.cid(raw)
                now = time.time_ns() // 1_000_000
                result = dict(head=raw, observed_unix_ms=now)
                age = now - head['time_unix_ms']
                if cid != body['after'] and 0 <= age <= self.learner.run_object['limits']['rpc_submit_deadline_ms'] // 2:
                    result['source'] = supervisor_export(self, {}, deadline=deadline,
                        cancel=cancel, attested=True, expected_head=cid)
                return result
            return supervisor_export(self,body,deadline=deadline,cancel=cancel,
                attested=op == 'CpuCausalNativeExport')
        if op == 'CpuRecipe':
            require(body == {}, D.REFUSED_BINDING)
            cut = self.reads.cut()
            ro = cut._run
            require(ro['v'] == 2 and ro['execution_profile'] in ('cpu', 'sim'), D.REFUSED_POLICY)
            raw = cut.blob(ro['model']['recipe_cid'])
            S.validate_cpu_recipe(S.CPU_RECIPES.decode(raw), run_object=ro)
            cut._check_current()
            return dict(raw=raw)
        if op == 'OpeningObserve':
            require(body == {}, D.REFUSED_BINDING)
            started = time.monotonic()
            query_end = started + (deadline-started)*.8
            try:
                result = self._opening_snapshot(deadline=query_end,cancel=cancel)
                require(time.monotonic() < query_end,D.REFUSED_DEADLINE)
                return result
            except DynError as exc:
                if exc.status == D.REFUSED_DEADLINE and query_end <= time.monotonic() < deadline:
                    # No observation/evidence is returned after its native
                    # allocation expires. Keep return time inside the original
                    # MAC budget so the rank can obtain a fresh actual source.
                    raise DynError(D.RETRY_UNAVAILABLE,'opening source query unavailable') from None
                raise
        if op == 'StatePageStage':
            return self._handle_state_page_stage(body, deadline=deadline, cancel=cancel)
        if op == 'StatePageRead':
            from mesh.runtime.committed_reads import ReadBudget
            require(set(body) == {'cid'}, D.REFUSED_BINDING)
            budget = ReadBudget(deadline, cancel)
            store = self.state_pages_for(deadline=deadline, cancel=cancel)
            raw = store.read(body['cid'], deadline=deadline, cancel=cancel,
                snapshot_scope=self.live_journal(budget))
            with self.live_journal(budget):
                budget.check()
                return dict(raw=raw)
        if op == 'StatePageInventory':
            from mesh.runtime.committed_reads import ReadBudget
            require('model' in body and set(body) <= {'model','cids','owner'} and
                    ('cids' not in body or type(body['cids']) is list) and
                    ('owner' not in body or type(body['owner']) is str),
                D.REFUSED_BINDING)
            start=time.monotonic()
            query_end=start+max(0,deadline-start)*.8
            try:
                budget = ReadBudget(query_end, cancel)
                store = self.state_pages_for(deadline=query_end, cancel=cancel)
                missing = store.missing(body['model'], deadline=query_end, cancel=cancel,
                    cids=body.get('cids'), owner=body.get('owner'), snapshot_scope=lambda: self.live_journal(budget))
                with budget.locked(self._lock):
                    require(not self._closed and not self._closing, D.REFUSED_STATE)
                    budget.check()
                    return dict(missing=missing)
            except DynError as exc:
                if exc.status==D.REFUSED_DEADLINE and query_end<=time.monotonic()<deadline:
                    raise DynError(D.RETRY_UNAVAILABLE,'original state-page inventory query unavailable') from None
                raise
        if op in ('OpeningReady', 'OpeningReadyPaged'):
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.owner_assignment import BlockGeometry
            from mesh.runtime.promotion_adoption import BlockInstallState
            from mesh.runtime.fleet_formats.adapters import load_block
            require(set(body) == {'block', 'state', 'step'} and type(body['state']) is bytes
                    and 0 < len(body['state']) <= (S.CONTROL_BYTES if op == 'OpeningReadyPaged'
                        else S.BULK_BYTES), D.REFUSED_BINDING)
            run = self.learner.run_object
            raw = body['state']
            budget = ReadBudget(deadline, cancel)
            g = run['geometry']
            geometry = BlockGeometry(tuple(sorted((n % g['B'], l, e)
                for n, (l, e) in enumerate((l, e) for l in range(g['layers'])
                                         for e in range(g['experts'])))), run['rank_count'], run['v'])
            if op == 'OpeningReadyPaged':
                journal_path = getattr(self.journal, 'path', None)
                if (self.state_pages.policy['v'] == 4 and journal_path is not None
                        and Path(journal_path).is_file()):
                    from mesh.runtime.fleet_native_pages import (
                        OFF_GIL_STATE_THRESHOLD_BYTES, descriptor as _v5_descriptor,
                        verify_installed_pair_off_gil,
                    )
                    installed_doc = S.BLOCK_STATE_PAGES_V5.decode(raw)
                    _v5_descriptor(installed_doc, run)
                    require(installed_doc['block'] == body['block'], D.REFUSED_BINDING)
                    if installed_doc['byte_length'] >= OFF_GIL_STATE_THRESHOLD_BYTES:
                        with budget.locked(self._lock):
                            require(not self._closed, D.REFUSED_STATE)
                            require(len(self._pending) < 32, D.REFUSED_LIMIT)
                            resolved = None
                            for _attempt in range(8):
                                try:
                                    resolved = self.opening.resolve_ready_source(
                                        block=body['block'], geometry=geometry, step=body['step'],
                                        deadline=deadline, cancel=cancel,
                                    )
                                    break
                                except DynError as exc:
                                    if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or _attempt >= 7:
                                        raise
                                    budget.check()
                                    if cancel is not None and cancel.wait(0.05):
                                        raise DynError(D.RETRY_UNAVAILABLE, 'opening ready cancelled') from None
                        binding, expected_own, expected_head_raw, committed_doc = resolved
                        if committed_doc is not None and committed_doc.get('v') == 5:
                            attested = verify_installed_pair_off_gil(
                                run, journal_path, installed_doc, committed_doc, expected_head_raw,
                                body['block'], binding, check_pin=False, deadline=deadline, cancel=cancel,
                            )
                            if attested.get('ok'):
                                with budget.locked(self._lock):
                                    require(not self._closed, D.REFUSED_STATE)
                                    require(len(self._pending) < 32, D.REFUSED_LIMIT)
                                    pending = None
                                    for _attempt in range(8):
                                        try:
                                            pending = self.opening.prepare_ready_from_attested(
                                                block=body['block'], geometry=geometry, step=body['step'],
                                                attested=attested, expected_own=expected_own,
                                                expected_head_raw=expected_head_raw,
                                                deadline=deadline, cancel=cancel,
                                            )
                                            break
                                        except DynError as exc:
                                            if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or _attempt >= 7:
                                                raise
                                            budget.check()
                                            if cancel is not None and cancel.wait(0.05):
                                                raise DynError(D.RETRY_UNAVAILABLE, 'opening ready cancelled') from None
                                    self._check_pending(pending)
                                    handle = self._handle(pending)
                                    self._pending[handle] = pending
                                    self.state_pages.forget(
                                        body['state'],
                                        owner='opening' if self.state_pages.policy['v'] in (2, 3) else None,
                                        budget=ReadBudget(deadline, cancel),
                                    )
                                    return dict(handle=handle, deadline=cbor.f64be(pending.deadline),
                                        ready=cbor.decode(pending.raw)['ready'])
                with budget.locked(self._lock):
                    require(not self._closed, D.REFUSED_STATE)
                    state = self.state_pages.assemble_state(raw, block=body['block'], deadline=deadline, cancel=cancel)
                del raw
            else:
                state = load_block(raw, geometry=geometry, block=body['block'],
                    expected_digest=ids.sha256(raw), state_type=BlockInstallState)
                del raw
            import gc as _gc
            _gc.collect()
            # prepare_ready independently validates all received components,
            # lineage and intake against the accepted owner/head/origin. The
            # rank's self digest above is only a transport integrity check.
            with budget.locked(self._lock):
                require(not self._closed, D.REFUSED_STATE)
                require(len(self._pending) < 32, D.REFUSED_LIMIT)
                pending = None
                for _attempt in range(8):
                    try:
                        pending = self.opening.prepare_ready(block=body['block'], state_reader=lambda _: state,
                            geometry=geometry, step=body['step'], deadline=deadline, cancel=cancel)
                        break
                    except DynError as exc:
                        if exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE) or _attempt >= 7:
                            raise
                        budget.check()
                        time.sleep(0.05)
                        if cancel is not None and cancel.is_set():
                            raise DynError(D.RETRY_UNAVAILABLE, 'opening ready cancelled') from None
                self._check_pending(pending)
                handle = self._handle(pending)
                self._pending[handle] = pending
                if op == 'OpeningReadyPaged':
                    self.state_pages.forget(body['state'], owner='opening' if self.state_pages.policy['v'] in (2, 3)
                                            else None, budget=ReadBudget(deadline, cancel))
                return dict(handle=handle, deadline=cbor.f64be(pending.deadline),
                    ready=cbor.decode(pending.raw)['ready'])
        if op == 'OwnerFrame':
            require(set(body) == {'block', 'model', 'contribution_ids', 'consumed_vector', 'boundary', 'chunk'},
                    D.REFUSED_BINDING)
            if 'cpu_ownership' in self.learner.run_object:
                from mesh.runtime.fleet_cpu_frame import prepare
                return prepare(self,body,deadline=deadline,cancel=cancel)
            if 'native_initialization' in self.learner.run_object:
                from mesh.runtime.fleet_native_initial_publish import prepare_frame
                return prepare_frame(self,body,deadline=deadline,cancel=cancel)
            q, head, frame = self.owner.prepare_frame(**body, deadline=deadline)
            return dict(q=q, head=head, frame=frame)
        if op == 'OwnerFramePending':
            require('cpu_ownership' in self.learner.run_object or
                    'native_initialization' in self.learner.run_object,D.REFUSED_POLICY)
            from mesh.runtime.fleet_cpu_frame import pending
            return pending(self,body,deadline=deadline,cancel=cancel)
        if op == 'OwnerPending':
            require(body == {}, D.REFUSED_BINDING)
            with self._lock:
                require(len(self._pending) <= 32, D.REFUSED_LIMIT, 'resolve retained owner operations')
                for pending in self._pending.values():
                    self._check_pending(pending)
                return dict(pending=[dict(handle=h, service=p.service, method=p.method,
                    raw=p.raw, deadline=cbor.f64be(p.deadline)) for h, p in self._pending.items()])
        if op in ('OwnerPrepareUpload','OwnerPrepareUploadPages'):
            from mesh.runtime.backbone import backbone_pb2 as pb
            from mesh.runtime.committed_reads import ReadBudget
            budget = ReadBudget(deadline, cancel)
            pages = None
            if op == 'OwnerPrepareUploadPages':
                from mesh.runtime.fleet_state_pages import policy
                require(set(body) == {'cids'} and type(body['cids']) is list
                    and 1 <= len(body['cids']) <= min(128,8*S.BULK_BYTES//policy(self.learner.run_object)['page_bytes'])
                    and all(ids.is_cid(cid) for cid in body['cids']),D.REFUSED_LIMIT)
                store = self.state_pages_for(deadline=deadline, cancel=cancel)
                pages = [store.read(cid, deadline=deadline, cancel=cancel, snapshot_scope=self.live_journal(budget))
                         for cid in body['cids']]
                payloads = tuple(cbor.encode(dict(kind='block-state-page',page=raw)) for raw in pages)
                require(sum(map(len,payloads)) <= 8*S.BULK_BYTES,D.REFUSED_LIMIT)
                # The unsigned private frames need no provider/journal lock. A
                # competing original request may reserve the same Put while
                # these bytes are normalized. Resolve that identity below.
                sign_pages = self.owner.transport.draft_upload(payloads,
                    binding=self.learner.run_object, deadline=deadline)
            else:
                require(set(body) == {'body'}, D.REFUSED_BINDING)
                raw = cbor.encode(body['body'])
                require(len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
                payloads = (raw,)
            # Acquire the journal before signing. Contention must leave this
            # caller free to stop before it consumes a new Put sequence.
            with self.live_journal(budget), budget.locked(self.journal.lock):
                for handle, prior in self._pending.items():
                    if prior.frames and tuple(pb.Frame.FromString(frame).payload for frame in prior.frames) == payloads:
                        self._check_pending(prior)
                        require(prior.deadline == deadline, D.PAYLOAD_FORK,
                                'upload retry must retain the original deadline')
                        budget.check()
                        return dict(handle=handle, deadline=cbor.f64be(prior.deadline))
                require(len(self._pending) < 32, D.REFUSED_LIMIT, 'resolve retained owner operations')
                budget.check()
                pending = (self.owner.transport.prepare_upload(body['body'],binding=self.learner.run_object,
                    deadline=deadline) if pages is None else sign_pages())
                self._check_pending(pending)
                handle = self._handle(pending)
                self._pending[handle] = pending
                budget.check()
                return dict(handle=handle, deadline=cbor.f64be(pending.deadline))
        if op == 'OwnerPrepare':
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.fleet_owner import OwnerRpcJournal
            from mesh.runtime.fleet_state_transfer import _bounded_statements
            require(set(body) == {'service', 'method', 'body'}, D.REFUSED_BINDING)
            service, method, value = body['service'], body['method'], body['body']
            # OwnerTransport is the sole operation allowlist and Put normalizer.
            raw = cbor.encode(value)
            budget = ReadBudget(deadline, cancel)
            with self.live_journal(budget), budget.locked(self.journal.lock):
                for handle, prior in self._pending.items():
                    if (prior.service, prior.method, prior.raw) == (service, method, raw):
                        self._check_pending(prior)
                        require(prior.deadline == deadline, D.PAYLOAD_FORK,
                                'retry must use the retained original deadline')
                        budget.check()
                        return dict(handle=handle, deadline=cbor.f64be(prior.deadline))
                require(len(self._pending) < 32, D.REFUSED_LIMIT, 'resolve retained owner operations')
                # Acquire the SQLite writer before consuming a signer sequence.
                # Publish the durable handle before checking for a lost reply.
                db = self.journal.db
                transport = self.owner.transport
                pending = None
                with _bounded_statements(db, deadline, cancel) as execute:
                    execute('BEGIN IMMEDIATE')
                    try:
                        budget.check()
                        pending = transport.prepare(service, method, value, deadline=deadline, cancel=cancel)
                        self._check_pending(pending)
                        handle = self._handle(pending)
                        execute('COMMIT')
                    except BaseException:
                        if db.in_transaction:
                            db.execute('ROLLBACK')
                            if pending is not None:
                                transport._prepared.pop(OwnerRpcJournal.identity(pending), None)
                        raise
                    self._pending[handle] = pending
                return dict(handle=handle, deadline=cbor.f64be(pending.deadline))
        if op == 'OwnerSendMany':
            run = self.learner.run_object
            native_pub = (S.is_native_owner_layout(run) and (
                'native_fold_round' in run or 'native_initialization' in run
            ))
            require((run.get('cpu_execution',{}).get('v') == 2 or native_pub)
                    and set(body) == {'handle','peer_ids'}, D.REFUSED_BINDING)
            peers=body['peer_ids']
            require(type(peers) is list and 0<len(peers)<=7
                and all(type(peer) is bytes for peer in peers) and len(set(peers))==len(peers),D.NOT_IN_RELAY_SET)
            started=time.monotonic()
            query_end=started+max(0,deadline-started)*.8
            try:
                cut=self.reads.cut(deadline=query_end, cancel=cancel)
                # These are physical byte/receipt recipients. An obsolete
                # proof at one recipient cannot be repaired by spending this
                # original send window on standbys serving that same pinned
                # head. Require each recipient's own full native proof, as
                # preflight does; a refusal leaves the original frame intact
                # for the next fully authenticated attempt.
                require([entry['peer_id'] for entry in cut.current_relays(peers,exact=True)]==peers,D.NOT_IN_RELAY_SET)
                self.learner._check()
                cut._participant_fences();cut._check_current()
            except DynError as exc:
                if exc.status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                    self._refresh_target_head(deadline=query_end,cancel=cancel)
                if exc.status==D.REFUSED_DEADLINE and time.monotonic()<deadline:
                    raise DynError(D.RETRY_UNAVAILABLE,'original send targets unavailable') from None
                raise
            # All independent live native proofs precede any physical send.
            # Each borrower repeats closing fences/current-head checks, owns
            # its original per-peer lock and durably settles its own reply.
            # A failed recipient cannot discard a sibling's real success.
            # Verify pending handle once against the SQLite journal before fanning
            # out to all peers (avoids 3x serialized 7.8 MiB SQLite reads + CBOR encodes).
            from mesh.runtime.committed_reads import ReadBudget as _ReadBudget
            with _ReadBudget(deadline, cancel).locked(self._lock):
                require(not self._closed and not self._closing, D.REFUSED_STATE)
                pending_obj = self._pending.get(body['handle'])
                require(pending_obj is not None, D.REFUSED_BINDING)
                self._check_pending(pending_obj)
            if self.owner.transport.journal is None:
                require(self.owner.transport._prepared.get(OwnerRpcJournal.identity(pending_obj)) == pending_obj,
                        D.PAYLOAD_FORK, 'owner frame or original deadline changed')
            else:
                require(self.owner.transport.journal.contains_for_send(
                    pending_obj, _ReadBudget(pending_obj.deadline, cancel)),
                    D.PAYLOAD_FORK, 'owner frame or original deadline changed')
            from concurrent.futures import ThreadPoolExecutor
            deferred_commits = []
            deferred_lock = threading.Lock()
            handle = body['handle']
            with self._send_condition:
                require(not self._closed and not self._closing, D.REFUSED_STATE)
                prev_count = self._send_inflight.get(handle, 0)
                require(not prev_count or self._send_modes[handle] is False, D.RETRY_UNAVAILABLE,
                        'targeted and untargeted sends cannot overlap')
                self._send_modes[handle] = False
                self._send_inflight[handle] = prev_count + 1
            try:
                def send(peer):
                    try:
                        value, pending_commit = self._send_owner(
                            handle, peer, deadline=deadline, cancel=cancel,
                            cut=cut, _journal_verified=True, _defer_success_commit=True,
                        )
                        if pending_commit is not None:
                            with deferred_lock:
                                deferred_commits.append(pending_commit)
                        return value
                    except DynError as exc:
                        return dict(status=int(exc.status), body=b'', detail=str(exc)[:240])
                with ThreadPoolExecutor(max_workers=min(3,len(peers)),thread_name_prefix='owner-send') as pool:
                    replies=list(pool.map(send,peers))
                if deferred_commits:
                    from mesh.runtime.fleet_state_transfer import _bounded_statements
                    settle_deadline = max(deadline, time.monotonic() + 5.0)
                    with _ReadBudget(settle_deadline, cancel).locked(self.journal.lock), _bounded_statements(
                        self.journal.db, settle_deadline, cancel
                    ) as execute:
                        execute('BEGIN IMMEDIATE')
                        try:
                            for h_key, p_key, val_bytes in deferred_commits:
                                execute(
                                    'INSERT OR IGNORE INTO trainer_owner_peer_success VALUES (?,?,?)',
                                    (h_key, p_key, val_bytes),
                                )
                            execute('COMMIT')
                        except BaseException:
                            try:
                                execute('ROLLBACK')
                            except Exception:
                                pass
                            raise
                return dict(replies=replies)
            finally:
                with self._send_condition:
                    self._send_inflight[handle] -= 1
                    if not self._send_inflight[handle]:
                        del self._send_inflight[handle]
                        self._send_modes.pop(handle, None)
                    self._send_condition.notify_all()
        if op == 'OwnerSend':
            require(set(body) in ({'handle'}, {'handle','peer_id'}), D.REFUSED_BINDING)
            peer = body.get('peer_id')
            if 'peer_id' in body:
                # Caller names a physical replica, never an endpoint. Resolve
                # that recipient from this live authenticated cut and pool.
                # Its complete current proof still precedes every send/cache
                # reply; bootstrap set selection independently checks ALL peers.
                # Target discovery has no effect. Leave time to return its
                # refusal over the original MAC channel; only the evidence
                # read gets this allocation, never the retained signed send.
                query_start = time.monotonic()
                query_end = query_start + max(0,deadline-query_start)*.8
                try:
                    cut = self.reads.cut(deadline=query_end, cancel=cancel)
                    require(type(peer) is bytes,D.NOT_IN_RELAY_SET)
                    if os.environ.get('MESH_DYN_TRACE')=='1':
                        logging.getLogger(__name__).warning('OwnerSend target head_seq=%s target=%s',
                            cut._head['seq'],peer.hex())
                    require(cut.current_relay(peer)['peer_id'] == peer,D.NOT_IN_RELAY_SET)
                    cut._participant_fences()
                    cut._check_current()
                except DynError as exc:
                    if exc.status in (D.HEAD_BELOW_FLOOR,D.HEAD_STALE):
                        self._refresh_target_head(deadline=query_end,cancel=cancel)
                    if exc.status == D.REFUSED_DEADLINE and time.monotonic() < deadline:
                        raise DynError(D.RETRY_UNAVAILABLE,'original send target evidence unavailable') from None
                    raise
                logging.getLogger(__name__).warning('OwnerSend physical target verified remaining_s=%.3f',
                    deadline-time.monotonic())
            if ('cpu_execution' in self.learner.run_object or
                    S.is_native_owner_layout(self.learner.run_object)):
                return self._send_owner(body['handle'],peer,deadline=deadline,cancel=cancel,
                    cut=cut if peer is not None else None)
            with self._lock:
                pending = self._pending.get(body['handle'])
                require(pending is not None, D.REFUSED_BINDING)
                self._check_pending(pending)
                require(deadline <= pending.deadline + 1e-8, D.PAYLOAD_FORK)
                with self.journal.lock:
                    saved = (self.journal.db.execute('SELECT reply FROM trainer_owner_success WHERE handle=?',
                                (body['handle'],)) if peer is None else
                             self.journal.db.execute('SELECT reply FROM trainer_owner_peer_success WHERE handle=? AND peer=?',
                                (body['handle'],peer))).fetchone()
                if saved is not None:
                    return cbor.decode(saved[0])
                target = {} if peer is None else dict(peer_id=peer)
                reply = self.owner.transport.send(pending, cancel=_AttemptCancel(deadline, cancel), **target)
                value = dict(status=int(reply.status), body=reply.body)
                if reply.status in SUCCESS:
                    with self.journal.lock:
                        if peer is None:
                            self.journal.db.execute('INSERT INTO trainer_owner_success VALUES (?,?)',
                                                   (body['handle'], cbor.encode(value)))
                        else:
                            self.journal.db.execute('INSERT INTO trainer_owner_peer_success VALUES (?,?,?)',
                                                   (body['handle'], peer, cbor.encode(value)))
                return value
        if op == 'OwnerRetire':
            from mesh.runtime.committed_reads import ReadBudget
            from mesh.runtime.fleet_state_transfer import _bounded_statements
            # The rank calls only after durably consuming this successful reply.
            require(set(body) == {'handle'} and type(body['handle']) is bytes
                    and len(body['handle']) == 32, D.REFUSED_BINDING)
            handle = body['handle']
            budget = ReadBudget(deadline, cancel)
            db = self.journal.db
            with budget.locked(self._lock), budget.locked(self.journal.lock), _bounded_statements(
                    db, deadline, cancel) as execute:
                require(not self._send_inflight.get(handle), D.RETRY_UNAVAILABLE,
                        'original owner sends still in flight')
                pending = self._pending.get(handle)
                if pending is None:
                    return {}  # Idempotent ACK after a lost retirement reply.
                self._check_pending(pending)
                key = self.journal.identity(pending)
                execute('BEGIN IMMEDIATE')
                try:
                    success = execute('SELECT 1 FROM trainer_owner_success WHERE handle=? '
                        'UNION ALL SELECT 1 FROM trainer_owner_peer_success WHERE handle=?',
                        (handle, handle)).fetchone()
                    require(success is not None, D.REFUSED_STATE)
                    execute('DELETE FROM owner_rpc WHERE identity=?', (key,))
                    execute('DELETE FROM trainer_owner_success WHERE handle=?', (handle,))
                    execute('DELETE FROM trainer_owner_peer_success WHERE handle=?', (handle,))
                    execute('COMMIT')
                except BaseException:
                    if db.in_transaction:
                        db.execute('ROLLBACK')
                    raise
                # If commit won the race with cancellation, make the in-memory
                # handle agree with disk before the final caller-budget check.
                self._pending.pop(handle)
                for pair in [pair for pair in self._send_locks if pair[0] == handle]:
                    del self._send_locks[pair]
                self.owner.transport._prepared.pop(key, None)
                auth = envelope.open_envelope(pending.auth)['_body']
                self.owner.transport.signer.forget_reply(auth['method'], auth['sequence'])
                return {}
        raise DynError(D.RETRY_UNAVAILABLE, 'trainer provider operation unavailable')

    def _handle_state_page_stage(self, body, *, deadline, cancel):
        from mesh.runtime.committed_reads import ReadBudget
        budget = ReadBudget(deadline, cancel)
        keys = set(body)
        if keys == {'raw'} or (keys == {'raw', 'owner', 'model'} and type(body['owner']) is str):
            with self.live_journal(budget):
                return dict(cid=self.state_pages_for(deadline=deadline, cancel=cancel).stage(
                    body['raw'], deadline=deadline, cancel=cancel,
                    owner=body.get('owner'), model=body.get('model')))
        require(keys == {'raws'} or (keys == {'raws', 'owner', 'model'} and type(body['owner']) is str),
                D.REFUSED_BINDING)
        raws = body['raws']
        require(type(raws) is list and 1 <= len(raws) <= 16
                and all(type(r) is bytes and 0 < len(r) <= S.BULK_BYTES for r in raws)
                and sum(len(r) for r in raws) <= S.BULK_BYTES + (32 << 10),
                D.REFUSED_LIMIT)
        cids = [ids.cid(r) for r in raws]
        pages = {cid: raw for cid, raw in zip(cids, raws)}
        store = self.state_pages_for(deadline=deadline, cancel=cancel)
        store.stage_pages(
            pages,
            deadline=deadline,
            cancel=cancel,
            write_scope=self.live_journal(budget),
            owner=body.get('owner'),
            model=body.get('model'),
        )
        return dict(cids=cids)

    def _send_owner(self,handle,peer,*,deadline,cancel,cut,_journal_verified=False,_defer_success_commit=False):
        """Borrow an immutable pending frame through IO and durable settlement.

        Only equal handle/physical-peer sends serialize. Retirement cannot
        remove a borrowed identity, and shutdown drains all borrowers before
        closing their journal. Untargeted pool sends exclude targeted sends
        for that handle because their physical recipient is not yet known.
        """
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_state_transfer import _bounded_statements
        budget = ReadBudget(deadline, cancel)
        with budget.locked(self._lock):
            require(not self._closed and not self._closing,D.REFUSED_STATE)
            pending=self._pending.get(handle)
            require(pending is not None,D.REFUSED_BINDING)
            self._check_pending(pending)
            require(deadline<=pending.deadline+1e-8,D.PAYLOAD_FORK)
            count=self._send_inflight.get(handle,0)
            require(not count or self._send_modes[handle]==(peer is None),D.RETRY_UNAVAILABLE,
                'targeted and untargeted sends cannot overlap')
            self._send_modes[handle]=peer is None
            self._send_inflight[handle]=count+1
            guard=self._send_locks.setdefault((handle,peer),threading.Lock())
        @contextmanager
        def success_journal():
            # The borrower pins this handle and connection until finally.
            # Keep the fleet lock available while SQLite waits for a writer.
            with budget.locked(self._lock):
                require(self._pending.get(handle) is pending, D.PAYLOAD_FORK)
            with budget.locked(self.journal.lock), _bounded_statements(
                    self.journal.db, deadline, cancel) as execute:
                yield execute

        try:
            queue_end=time.monotonic()+max(0,deadline-time.monotonic())*.8
            with ExitStack() as stack:
                try:stack.enter_context(ReadBudget(queue_end,cancel).locked(guard))
                except DynError as exc:
                    if exc.status==D.REFUSED_DEADLINE and time.monotonic()<deadline:
                        raise DynError(D.RETRY_UNAVAILABLE,'original owner send queue unavailable') from None
                    raise
                # Queueing grants no authority, including for a saved
                # success. Repeat the closing original cut checks.
                if cut is not None:
                    cut._participant_fences();cut._check_current()
                with success_journal() as execute:
                    saved=(execute('SELECT reply FROM trainer_owner_success WHERE handle=?',
                        (handle,)) if peer is None else execute(
                        'SELECT reply FROM trainer_owner_peer_success WHERE handle=? AND peer=?',(handle,peer))).fetchone()
                if saved is not None:
                    decoded = cbor.decode(saved[0])
                    return (decoded, None) if _defer_success_commit else decoded
                target={} if peer is None else dict(peer_id=peer)
                reply=self.owner.transport.send(pending,cancel=_AttemptCancel(deadline,cancel),
                                                _journal_verified=_journal_verified,**target)
                value=dict(status=int(reply.status),body=reply.body)
                if reply.status in SUCCESS:
                    if _defer_success_commit and peer is not None:
                        return value, (handle, peer, cbor.encode(value))
                    try:
                        with success_journal() as execute:
                            if peer is None:
                                execute('INSERT INTO trainer_owner_success VALUES (?,?)', (handle, cbor.encode(value)))
                            else:
                                execute('INSERT INTO trainer_owner_peer_success VALUES (?,?,?)',
                                    (handle, peer, cbor.encode(value)))
                    except DynError as exc:
                        if pending.mutation and exc.status in (D.REFUSED_DEADLINE, D.RETRY_UNAVAILABLE):
                            raise DynError(D.UNKNOWN_COMMIT, 'owner reply settlement interrupted') from exc
                        raise
                return (value, None) if _defer_success_commit else value
        finally:
            with self._send_condition:
                self._send_inflight[handle]-=1
                if not self._send_inflight[handle]:
                    del self._send_inflight[handle]
                    del self._send_modes[handle]
                self._send_condition.notify_all()

    def close(self):
        with self._send_condition:
            if not self._closed:
                self._closing=True
                while self._send_inflight:self._send_condition.wait()
                if self._closed:return
                self._closed = True
                if self.cpu_drain_sources is not None:self.cpu_drain_sources.close()
                if self.native_drain_sources is not None:self.native_drain_sources.close()
                self.journal.close()


class RankFleetProvider:
    """Device-free callback protocol for backendmount; no node credential.

    prepare returns a durable handle and original deadline. Persist the handle
    at the model-safe boundary before send; retry send unchanged after UNKNOWN.
    Pending records survive final bridge teardown and same-host process restart.
    """
    def __init__(self, client, *, run_object=None, native_sources=None):
        self.client = client
        self.run = None if run_object is None else S.RUN_OBJECTS.decode(S.RUN_OBJECTS.encode(run_object))
        if self.run is not None:
            require(S.binding_of(self.run) == S.binding_of(client.context), D.WRONG_RUN)
        self._executions = []
        self._execution_lock = threading.RLock()
        self._closed = False
        # Trusted local composition only. Neither a rank MAC report nor a
        # serialized callback name can supply native state/owner authority.
        self._native_sources = native_sources
        require(getattr(client, 'fleet', None) is None, D.REFUSED_STATE)
        client.fleet = self

    def bind_native_run(self, run):
        """Bind Describe's authenticated run once, before native attachment."""
        raw = S.RUN_OBJECTS.encode(run)
        require(S.binding_of(run) == S.binding_of(self.client.context), D.WRONG_RUN)
        require(self.run is None or S.RUN_OBJECTS.encode(self.run) == raw, D.WRONG_RUN)
        require(not self._executions and not self._closed, D.REFUSED_STATE)
        self.run = S.RUN_OBJECTS.decode(raw)

    def native_bindings(self, *, backend, shape, inputs, state_path, batch_rows,
                        optimized_recipe=False, ordered_reductions=False, trunk_authority=None,
                        accum_rows=1, microbatch_rows=None, learner_proof_provider=None):
        """Resolve concrete native producers; absence must fail before math.

        The source is an in-process composition object, never supplied by a
        request or artifact. It must return the real backend/owner/LR mount.
        This method intentionally cannot turn a descriptive capability or an
        argv plan into a production provider chain.
        """
        from mesh.runtime.fleet_native_host import NativeMount
        require(type(optimized_recipe) is bool, D.REFUSED_POLICY, 'boolean optimized_recipe required')
        require(type(ordered_reductions) is bool, D.REFUSED_POLICY, 'boolean ordered_reductions required')
        require(trunk_authority is None or trunk_authority in S.TRUNK_AUTHORITIES,
                D.REFUSED_POLICY, 'unsupported trunk_authority')
        require(type(accum_rows) is int and accum_rows >= 1, D.REFUSED_POLICY, 'positive accum_rows required')
        require(microbatch_rows is None or (type(microbatch_rows) is int and microbatch_rows >= 1),
                D.REFUSED_POLICY, 'positive microbatch_rows required')
        require(backend in ('cuda', 'mlx-metal'), D.REFUSED_POLICY)
        require(self.run is not None and
                S.RUN_OBJECTS.encode(inputs.run_object) == S.RUN_OBJECTS.encode(self.run), D.WRONG_RUN)
        policy_opt = S.optimized_recipe_enabled(self.run)
        require(optimized_recipe == policy_opt, D.REFUSED_POLICY,
                'optimized_recipe launch flag disagrees with authenticated run policy')
        policy_ord = S.ordered_reductions_enabled(self.run)
        require(ordered_reductions == policy_ord, D.REFUSED_POLICY,
                'ordered_reductions launch flag disagrees with authenticated run policy')
        policy_trunk = S.trunk_authority_of(self.run)
        require(trunk_authority == policy_trunk, D.REFUSED_POLICY,
                'trunk_authority launch flag disagrees with authenticated run policy')
        lth_cfg = self.run.get('legacy_trunk_home') if isinstance(self.run.get('legacy_trunk_home'), dict) else {}
        policy_accum = int(lth_cfg.get('accum_rows', 1))
        require(accum_rows == policy_accum, D.REFUSED_POLICY,
                'accum_rows launch flag disagrees with authenticated run policy')
        policy_mb = lth_cfg.get('microbatch_rows')
        if policy_mb is not None and microbatch_rows is not None:
            require(int(microbatch_rows) == int(policy_mb), D.REFUSED_POLICY,
                    'microbatch_rows launch flag disagrees with authenticated run policy')
        valid_shapes = (
            tuple(S.OPTIMIZED_PRODUCTION_SHAPES)
            if policy_opt
            else ('fine3_f7168_k10',)
        )
        require(shape in valid_shapes, D.REFUSED_POLICY)
        require(self.run['model']['shape_id'] == shape, D.WRONG_RUN)
        require(type(batch_rows) is int and batch_rows > 0, D.REFUSED_BINDING)
        # Source preparation may precede the opening barrier. The actual host
        # still requires EVERY mandatory mount before attach or device math.
        source = self.require_native_sources()
        extra_kwargs = {}
        if policy_opt:
            extra_kwargs['optimized_recipe'] = True
        if policy_ord:
            extra_kwargs['ordered_reductions'] = True
        if policy_trunk is not None:
            extra_kwargs['trunk_authority'] = policy_trunk
        if accum_rows > 1:
            extra_kwargs['accum_rows'] = int(accum_rows)
        if microbatch_rows is not None:
            extra_kwargs['microbatch_rows'] = int(microbatch_rows)
        elif policy_mb is not None:
            extra_kwargs['microbatch_rows'] = int(policy_mb)
        if learner_proof_provider is not None:
            extra_kwargs['learner_proof_provider'] = learner_proof_provider
        mount = source.mount(fleet=self, backend=backend, inputs=inputs,
                             state_path=state_path, batch_rows=batch_rows,
                             **extra_kwargs)
        require(type(mount) is NativeMount, D.REFUSED_BINDING)
        return mount

    def require_native_sources(self):
        source = self._native_sources
        if source is None:
            from mesh.node_supervisor.rank_bridge import RankClient
            if type(self.client) is RankClient:
                from mesh.runtime.fleet_native_export import InstalledNativeSources
                source = self._native_sources = InstalledNativeSources(self.client)
        require(source is not None and callable(getattr(source, 'mount', None)), D.RETRY_UNAVAILABLE,
            'native authenticated model/optimizer/document/schedule/owner source unavailable')
        return source

    def execution(self, backend, window, *, inputs, lt=None, asynchronous=None, numerical=None,
                  trunk_adapter=None, expert_adapter=None, checkpoint_hook=None):
        """Bind actual native calls after the independent producer chain exists.

        lt is a trusted local keyword bundle for NativeLT, never a network
        supplied factory/module path or a readiness boolean.
        """
        execution = NativeExecution(backend, window, inputs=inputs,
            require_mounts=self.require_mounts, report=self.report_native, numerical=numerical,
            trunk_adapter=trunk_adapter, expert_adapter=expert_adapter,
            checkpoint_hook=checkpoint_hook)
        try:
            if lt is not None:
                execution.mount_lt(asynchronous=asynchronous, **lt)
        except BaseException:
            execution.close()
            raise
        with self._execution_lock:
            if self._closed:
                execution.close()
                raise DynError(D.REVOKED)
            self._executions.append(execution)
        return execution

    def close(self):
        with self._execution_lock:
            self._closed = True
            executions = tuple(self._executions)
        errors, pending = [], []
        for execution in executions:
            try:
                execution.close()
            except BaseException as exc:
                pending.append(execution)
                errors.append(exc)
        with self._execution_lock:
            self._executions = pending
        if errors:
            raise errors[0]

    def prepare(self, service, method, body, *, deadline):
        return self.client.request('OwnerPrepare', dict(service=service, method=method, body=body), deadline=deadline)

    def prepare_upload(self, body, *, deadline):
        return self.client.request('OwnerPrepareUpload', dict(body=body), deadline=deadline)

    def prepare_upload_pages(self, cids, *, deadline):
        return self.client.request('OwnerPrepareUploadPages',dict(cids=cids),deadline=deadline)

    def send(self, pending, *, cancel=None, peer_id=None):
        target = {} if peer_id is None else dict(peer_id=peer_id)
        return self.client.request('OwnerSend', dict(handle=pending['handle'], **target),
            deadline=cbor.from_f64be(pending['deadline']), cancel=cancel)

    def send_many(self,pending,*,peer_ids,cancel=None):
        return self.client.request('OwnerSendMany',dict(handle=pending['handle'],peer_ids=peer_ids),
            deadline=cbor.from_f64be(pending['deadline']),cancel=cancel)['replies']

    def pending(self):
        return self.client.request('OwnerPending', {})['pending']

    def retire(self, pending, *, deadline=None):
        """Acknowledge a durably consumed success within the caller's allocation."""
        return self.client.request('OwnerRetire', dict(handle=pending['handle']), deadline=deadline)

    def cpu_recipe(self):
        return self.client.request('CpuRecipe', {})['raw']

    def export_cpu_cut(self,*,deadline):
        return self.client.request('CpuCausalExport',{},deadline=deadline)

    def sign_cpu_work(self, report, *, deadline):
        return self.client.request('CpuWorkSign', dict(report=report), deadline=deadline)['signed']

    def capture_cpu_work(self, owner, range_ids, *, deadline):
        from mesh.runtime.fleet_cpu_capture import capture_trained
        return capture_trained(self, owner, range_ids, deadline=deadline)

    def prepare_cpu_contribution(self, owner, range_ids, *, deadline, source_export_cid=None):
        from mesh.runtime.fleet_cpu_contribution import prepare_contribution
        return prepare_contribution(self, owner, range_ids, deadline=deadline,source_export_cid=source_export_cid)

    def complete_cpu_owner(self,owner,range_ids,*,state_dir,before_publication=None):
        from mesh.runtime.fleet_cpu_trained import complete_trained
        return complete_trained(self,owner,range_ids,state_dir=state_dir,before_publication=before_publication)

    def prepare_native_owner_fold(self, execution, **original):
        """Native numerical proposal; independent W6/E publication still required."""
        from mesh.runtime.native_trained_fold import prepare
        return prepare(self, execution, **original)

    def current_native_faa(self, name, *, deadline):
        """Resolve and physically read one certified FAA version under the original budget."""
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_native_faa import TARGET, rank_state
        budget = ReadBudget(deadline, self.client.endpoint.cancel)
        budget.check()
        query = self.client.request(TARGET, dict(name=name), deadline=deadline)
        require(type(query) is dict and set(query) == {'name', 'source_head_cid', 'record_cid', 'peer_id'}
                and query['name'] == name and ids.is_cid(query['source_head_cid'])
                and ids.is_cid(query['record_cid']) and type(query['peer_id']) is bytes, D.REFUSED_BINDING)
        state = rank_state(self, query, deadline=deadline)
        require(self.client.request(TARGET, dict(name=name), deadline=deadline) == query, D.HEAD_BELOW_FLOOR)
        budget.check()
        return state

    def opening_snapshot(self, *, deadline=None):
        return self.client.request('OpeningObserve', {}, deadline=deadline)

    def stage_opening_ready(self, *, block, geometry, state_reader, step, deadline, digest_reader=None):
        """Stage physical input before a NEW READY mutation has a budget.

        This creates no signature or owner operation. Signing subsequently
        repeats both physical readbacks and requires this exact descriptor;
        the supervisor still independently assembles and validates all bytes.
        """
        _,body=self._opening_ready_input(block=block,geometry=geometry,state_reader=state_reader,
            step=step,deadline=deadline,prepared_state=None,digest_reader=digest_reader)
        return body['state']

    def prepare_opening_ready(self, *, block, geometry, state_reader, step, deadline,
                              prepared_state=None, rpc_deadline_fn=None, digest_reader=None):
        """Call under the backend's model lock; credentials stay supervisor-side.

        This prepares only. Persist the returned handle before OwnerSend and
        consume the committed opening barrier before training. A successful
        transport reply is never permission to leave step zero.
        """
        op,body=self._opening_ready_input(block=block,geometry=geometry,state_reader=state_reader,
            step=step,deadline=deadline,prepared_state=prepared_state,digest_reader=digest_reader)
        rpc_deadline = deadline if rpc_deadline_fn is None else rpc_deadline_fn()
        return self.client.request(op,body,deadline=rpc_deadline)

    def _opening_ready_input(self, *, block, geometry, state_reader, step, deadline, prepared_state,
                             digest_reader=None):
        import gc as _gc
        from mesh.runtime.promotion_adoption import BlockInstallState
        require(type(step) is int and step == 0 and callable(state_reader), D.REFUSED_STATE)
        require(digest_reader is None or callable(digest_reader), D.REFUSED_STATE)
        t0 = time.monotonic()
        first = state_reader(block)
        if time.monotonic() - t0 >= 5.0:
            print(f"OPENING_READY_INPUT block={block} phase=capture_1_done dt={time.monotonic() - t0:.1f}s", flush=True)
        require(type(first) is BlockInstallState and first.geometry == geometry
                and first.block == block, D.REFUSED_BINDING)
        encoded_len = first.encoded_length()
        if encoded_len > S.BULK_BYTES:
            from mesh.runtime import fleet_state_pages as P
            require(self.run is not None, D.REFUSED_LIMIT, 'signed state paging policy required')
            from mesh.runtime.fleet_handoff import validate_geometry
            validate_geometry(geometry, self.run)
            lineage = [cbor.decode(value) for l, e, value in first._rows(first.component('publication_lineage'))
                if l is None and e is None]
            require(len(lineage) == 1 and S.binding_of(lineage[0]) == S.binding_of(self.run), D.REFUSED_BINDING)
            paging_v = P.policy(self.run)['v']
            if paging_v == 4:
                from mesh.runtime.committed_reads import ReadBudget
                from mesh.runtime.fleet_native_owner import SparkBlockOwner
                from mesh.runtime.fleet_native_pages import (
                    prepare_descriptor_from_state, stage_state_pages,
                )
                if digest_reader is not None:
                    first_digests = SparkBlockOwner._component_digests_of(first)
                    if prepared_state is not None:
                        model = prepare_descriptor_from_state(
                            first, run_object=self.run, block=block,
                            term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'],
                        )
                        del first
                        _gc.collect()
                        t1 = time.monotonic()
                        second_digests = digest_reader(block)
                        if time.monotonic() - t1 >= 5.0:
                            print(f"OPENING_READY_INPUT block={block} phase=capture_2_done dt={time.monotonic() - t1:.1f}s", flush=True)
                        require(second_digests == first_digests, D.REFUSED_DIGEST,
                                'installed state moved during READY')
                        require(type(prepared_state) is bytes and prepared_state == model, D.REFUSED_DIGEST,
                                'physical READY state changed after staging')
                        return 'OpeningReadyPaged', dict(block=block, state=model, step=step)
                    t1 = time.monotonic()
                    second_digests = digest_reader(block)
                    if time.monotonic() - t1 >= 5.0:
                        print(f"OPENING_READY_INPUT block={block} phase=capture_2_done dt={time.monotonic() - t1:.1f}s", flush=True)
                    require(second_digests == first_digests, D.REFUSED_DIGEST,
                            'installed state moved during READY')
                    cancel = getattr(getattr(self.client, 'endpoint', None), 'cancel', None)
                    model = stage_state_pages(
                        self, first, block=block,
                        term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'],
                        budget=ReadBudget(deadline, cancel),
                    )
                    del first
                    _gc.collect()
                    return 'OpeningReadyPaged', dict(block=block, state=model, step=step)
                t1 = time.monotonic()
                second = state_reader(block)
                if time.monotonic() - t1 >= 5.0:
                    print(f"OPENING_READY_INPUT block={block} phase=capture_2_done dt={time.monotonic() - t1:.1f}s", flush=True)
                require(type(second) is BlockInstallState and second.geometry == geometry
                        and second.block == block, D.REFUSED_BINDING)
                require((first.block, first.components) == (second.block, second.components),
                        D.REFUSED_DIGEST, 'installed state moved during READY')
                del second
                if prepared_state is not None:
                    model = prepare_descriptor_from_state(
                        first, run_object=self.run, block=block,
                        term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'],
                    )
                    del first
                    _gc.collect()
                    require(type(prepared_state) is bytes and prepared_state == model, D.REFUSED_DIGEST,
                            'physical READY state changed after staging')
                    return 'OpeningReadyPaged', dict(block=block, state=model, step=step)
                cancel = getattr(getattr(self.client, 'endpoint', None), 'cancel', None)
                model = stage_state_pages(
                    self, first, block=block,
                    term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'],
                    budget=ReadBudget(deadline, cancel),
                )
                del first
                _gc.collect()
                return 'OpeningReadyPaged', dict(block=block, state=model, step=step)
        if digest_reader is not None:
            from mesh.runtime.fleet_native_owner import SparkBlockOwner
            first_digests = SparkBlockOwner._component_digests_of(first)
            t1 = time.monotonic()
            second_digests = digest_reader(block)
            if time.monotonic() - t1 >= 5.0:
                print(f"OPENING_READY_INPUT block={block} phase=capture_2_done dt={time.monotonic() - t1:.1f}s", flush=True)
            require(second_digests == first_digests, D.REFUSED_DIGEST, 'installed state moved during READY')
        else:
            t1 = time.monotonic()
            second = state_reader(block)
            if time.monotonic() - t1 >= 5.0:
                print(f"OPENING_READY_INPUT block={block} phase=capture_2_done dt={time.monotonic() - t1:.1f}s", flush=True)
            require(type(second) is BlockInstallState and second.geometry == geometry
                    and second.block == block, D.REFUSED_BINDING)
            require((first.block, first.components) == (second.block, second.components),
                    D.REFUSED_DIGEST, 'installed state moved during READY')
            del second
        raw = first.to_bytes()
        if len(raw) > S.BULK_BYTES:
            from mesh.runtime import fleet_state_pages as P
            require(self.run is not None, D.REFUSED_LIMIT, 'signed state paging policy required')
            from mesh.runtime.fleet_handoff import validate_geometry
            validate_geometry(geometry, self.run)
            lineage = [cbor.decode(value) for l, e, value in first._rows(first.component('publication_lineage'))
                if l is None and e is None]
            require(len(lineage) == 1 and S.binding_of(lineage[0]) == S.binding_of(self.run), D.REFUSED_BINDING)
            model, pages = P.prepare(raw, run_object=self.run, block=block,
                term=lineage[0]['term'], fold_seq=lineage[0]['fold_seq'])
            if prepared_state is None:
                custody = dict(owner='opening', model=model) if P.policy(self.run)['v'] in (2, 3) else {}
                missing = list(pages)
                if P.policy(self.run)['v'] >= 2:
                    # Shared pages can already be retained by the completed
                    # initial install. Inventory checks the actual schema,
                    # binding and CID of every cached byte. The READY signer
                    # still independently assembles and validates ALL pages;
                    # this input is only a bounded local transfer inventory.
                    result = self.client.request('StatePageInventory',dict(model=model, owner='opening'),deadline=deadline)
                    require(type(result) is dict and set(result) == {'missing'}
                        and type(result['missing']) is list and all(ids.is_cid(cid) for cid in result['missing'])
                        and len(result['missing']) == len(set(result['missing']))
                        and set(result['missing']) <= set(pages),D.REFUSED_BINDING)
                    missing = result['missing']
                for cid in missing:
                    result = self.client.request('StatePageStage', dict(raw=pages[cid], **custody), deadline=deadline)
                    require(result == dict(cid=cid), D.REFUSED_DIGEST)
            else:
                require(type(prepared_state) is bytes and prepared_state==model,D.REFUSED_DIGEST,
                    'physical READY state changed after staging')
            return 'OpeningReadyPaged',dict(block=block,state=model,step=step)
        require(prepared_state is None or type(prepared_state) is bytes and prepared_state==raw,
            D.REFUSED_DIGEST,'physical READY state changed after staging')
        return 'OpeningReady',dict(block=block,state=raw,step=step)

    _BASE_TRANSIENT_STATUSES = (
        D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
    )
    _TRANSIENT_STATUSES = (
        D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER,
        D.RELAY_BUSY, D.RATE_LIMITED, D.REFUSED_DEADLINE, D.REFUSED_PREDECESSOR,
    )
    _TRANSIENT_RETRY_BUDGET_S = 25.0
    _TRANSIENT_RETRY_SLEEP_S = 0.25

    def _request_with_transient_retry(self, op, body, *, budget_s=None, slow_statuses=(), slow_sleep_s=None):
        from mesh.runtime.join_provider import _rank_bridge_retry_limit_enabled
        from mesh.wire.stability_switches import transient_refusal_retry_enabled
        transient_statuses = (
            self._TRANSIENT_STATUSES
            if transient_refusal_retry_enabled()
            else self._BASE_TRANSIENT_STATUSES
        )
        deadline = time.monotonic() + (self._TRANSIENT_RETRY_BUDGET_S if budget_s is None else float(budget_s))
        while True:
            try:
                return self.client.request(op, body)
            except DynError as exc:
                retry_slot = (
                    exc.status == D.REFUSED_LIMIT
                    and (getattr(exc, 'origin', 'local') == 'bridge_limit' or "rank bridge" in str(exc))
                    and _rank_bridge_retry_limit_enabled()
                )
                if exc.status not in transient_statuses and not retry_slot:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                pause = (float(slow_sleep_s) if slow_sleep_s is not None and exc.status in slow_statuses
                         else self._TRANSIENT_RETRY_SLEEP_S)
                if self.client.endpoint.cancel.wait(min(pause, remaining)):
                    raise DynError(D.REVOKED) from None

    def require_mounts(self):
        if self.run is not None and 'cpu_lifecycle' in self.run:
            from mesh.runtime.fleet_cpu_faa_packet import training_read
            # This is a NEW pure observation after a refused source, bounded
            # by the original signed CPU lifetime. It grants no progress and
            # never replaces a prepared mutation or its original deadline.
            result=training_read(self,self.run,'TrainerMounts',{})
        else:
            from mesh.runtime.join_provider import (_read_through_relay_loss, _sealed_relay_loss_wait_s,
                                                    _supervisor_fence_probe)
            wait_s = _sealed_relay_loss_wait_s(self.run)
            if wait_s is not None:
                # Sealed outage.relay_loss_wait_s (RELAY_DEATH.md): the supervisor's providers are
                # "not ready" while it can reach no relay. The step is held and the question asked
                # again; before, the first "not ready" after an optimizer step ended the rank.
                refused = {'n': 0}

                def mounts(_deadline):
                    # Backs off: after five refused reads in a row the answers "no usable head" and "not
                    # available" are asked about once a second instead of every 250 ms (a supervisor
                    # without a usable head has none 250 ms later either). Every other transient answer
                    # (a head that moved under the read) is asked again as before, inside the same budget:
                    # the wait below does not wait for those.
                    slow = (D.HEAD_STALE, D.RETRY_UNAVAILABLE) if refused['n'] >= 5 else ()
                    try:
                        answer = self._request_with_transient_retry(
                            'TrainerMounts', {}, budget_s=1.0, slow_statuses=slow, slow_sleep_s=1.0)
                    except DynError:
                        refused['n'] += 1
                        raise
                    require(answer['ready'] is True and answer['missing'] == [], D.RETRY_UNAVAILABLE,
                            'mandatory trainer providers unavailable: '+', '.join(answer['missing']))
                    return answer
                _read_through_relay_loss(mounts, 30.0, wait_s, cancel=self.client.endpoint.cancel,
                                         what='trainer providers',
                                         fenced=_supervisor_fence_probe(lambda: self.client.request('Fence', {})))
                return
            result = self._request_with_transient_retry('TrainerMounts', {})
        require(result['ready'] is True and result['missing'] == [], D.RETRY_UNAVAILABLE,
                'mandatory trainer providers unavailable: '+', '.join(result['missing']))

    def report_native(self, *, steps, progress, healthy, phase):
        """Report actual backend observations, through the existing rank MAC.

        This does not complete a grant or certify a capacity class. The bridge
        binds the report to the current rank generation, and rejects regressions.
        """
        from mesh.node_supervisor.benchmark import Progress
        require(type(progress) is Progress, D.REFUSED_BINDING)
        body = dict(steps=steps, tokens=progress.tokens,
                    elapsed_ns=progress.elapsed_ns, healthy=healthy, phase=phase)
        if not healthy:
            return self.client.request('NativeReport', body)
        return self._request_with_transient_retry('NativeReport', body)


class NativeExecution:
    """Serialize actual packaged APIs and LR under one participant-owned lock.

    This consumes independently authenticated mounts and the packaged native
    accumulators. Their configured count must equal the live class policy.
    The same lock must be used by every caller of capture/install/fold/upgrade.
    No numerical step is retried after a post-commit failure.
    """
    def __init__(self, backend, window, *, inputs, require_mounts, report, numerical=None,
                 trunk_adapter=None, expert_adapter=None, checkpoint_hook=None):
        from mesh.participant.backends.spark import SparkAttachment
        from mesh.participant.backends.mlx import MLXParticipant
        from mesh.runtime.fleet_lr import AccumulationWindow
        from mesh.runtime.fleet_native_window import RankAccumulationWindow
        require(type(backend) in (SparkAttachment, MLXParticipant)
                and type(window) in (AccumulationWindow, RankAccumulationWindow), D.REFUSED_BINDING)
        require(callable(require_mounts) and callable(report), D.RETRY_UNAVAILABLE)
        require_mounts()
        window.check_boundary()
        health = backend.health()
        require(health.get('accumulation') == window.accumulation
                and health.get('microsteps_in_window') == 0, D.RETRY_UNAVAILABLE,
                'native accumulator differs from authenticated LR boundary')
        b = window.binding
        require(S.RUN_OBJECTS.encode(inputs.run_object) == S.RUN_OBJECTS.encode(window.policy.reader.cut._run)
                and (inputs.participant_id, inputs.incarnation) == (b.participant_id, b.incarnation),
                D.REFUSED_BINDING)
        self.spark = type(backend) is SparkAttachment
        require(b.capacity_class == ('spark-gb10-128' if self.spark else 'm5max-128'), D.REFUSED_BINDING)
        if self.spark:
            context = backend.backend.context
            require(all(getattr(context, k) == v for k, v in S.binding_of(inputs.run_object).items())
                    and context.execution_profile == ('cuda' if b.execution_profile == 'production'
                                                       else b.execution_profile), D.REFUSED_BINDING)
            if b.execution_profile == 'production' or hasattr(context, 'execution_recipe_id'):
                require(getattr(context, 'execution_recipe_id', None) ==
                        window.policy.reader.assess(b.capacity_class).execution_recipe_id,
                        D.REFUSED_POLICY, 'Spark execution differs from the signed class recipe')
        else:
            require(backend.execution_profile == ('native' if b.execution_profile == 'production'
                                                  else b.execution_profile) and all(
                all(getattr(identity, k) == v for k, v in S.binding_of(inputs.run_object).items())
                for identity in backend.export.identities.values()), D.REFUSED_BINDING)
        require(backend.progress().tokens == window.progress.tokens, D.REFUSED_PREDECESSOR,
                'installed productive counters differ from LR recovery boundary')
        # Serialize all backend calls, but never hold the LR observation lock
        # while a kernel runs. Cancellation must latch that window immediately.
        self._lock = threading.RLock()
        self._operations = threading.RLock()
        self._lt = self._asynchronous = self._productive = None
        self._closed = threading.Event()
        self._stop_fence = None
        self._stop_lock = threading.Lock()
        self._backend, self.window, self.inputs = backend, window, inputs
        self._require_mounts, self._report = require_mounts, report
        self._numerical = numerical
        self._trunk_adapter = trunk_adapter
        self._expert_adapter = expert_adapter
        self._checkpoint_hook = checkpoint_hook
        if self.spark and hasattr(backend.backend, '_defer_step_log'):
            backend.backend._defer_step_log = True
        if trunk_adapter is not None:
            from mesh.runtime.legacy_trunk_binding import LegacyTrunkAdapter
            require(isinstance(trunk_adapter, LegacyTrunkAdapter)
                    and S.legacy_trunk_home_enabled(inputs.run_object), D.REFUSED_POLICY)
        if expert_adapter is not None:
            from mesh.runtime.legacy_expert_binding import LegacyExpertAdapter
            require(isinstance(expert_adapter, LegacyExpertAdapter)
                    and S.legacy_trunk_home_enabled(inputs.run_object), D.REFUSED_POLICY)
        if checkpoint_hook is not None:
            require(callable(checkpoint_hook), D.REFUSED_BINDING)
        if numerical is not None:
            from mesh.runtime.fleet_native_numerical_journal import NativeNumericalJournal
            require(type(numerical) is NativeNumericalJournal, D.REFUSED_BINDING)
            numerical.bind(backend)

    def _check(self, *, boundary=True, training_active=False, verifying=None, budget=None, check_window=True):
        require(not self._closed.is_set(), D.REVOKED)
        if self._numerical is not None and not training_active:
            self._numerical.require_settled(verifying=verifying, budget=budget)
        self._require_mounts()
        if check_window:
            (self.window.check_boundary if boundary else self.window.check_progress)()
        permission(self.inputs)
        if self._lt is not None:
            session = self._lt.session
            ledger = session._load()
            session._healthy(ledger)
            b = session.backend
            require(not session._denied(ledger, b.participant_id, b.incarnation), D.REVOKED)
            pending = session.journal.get(self._lt.training_key)
            require(training_active or pending is None or pending['stage'] in ('RECORDED', 'WAITING'),
                    D.UNKNOWN_COMMIT, 'retain original productive operation; reconcile before another safe point')
        if budget is not None:
            budget.check()

    def _sample(self):
        from dataclasses import replace
        return replace(self._backend.progress(), binding=self.window.binding)

    def _steps(self):
        steps = self._backend.health()['optimizer_steps']
        require(type(steps) is int and 0 <= steps <= cbor.UINT64_MAX, D.REFUSED_STATE)
        return steps

    def _health(self, *, allow_fault=False):
        health = self._backend.health()
        phase = health.get('phase')
        require(type(phase) is str and 0 < len(phase) <= 64
                and all(c.isascii() and (c.isalnum() or c in '_-') for c in phase), D.REFUSED_STATE)
        require(allow_fault or (not health.get('tainted', False) and not health.get('fault')), D.REFUSED_STATE)
        return health

    def _publish(self, healthy=True):
        health = self._health(allow_fault=not healthy)
        steps, progress, phase = self._steps(), self._sample(), health['phase']
        for attempt in range(8):
            try:
                return self._report(steps=steps, progress=progress, healthy=healthy, phase=phase)
            except DynError as exc:
                if (
                    not healthy
                    or exc.status not in (D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.RETRY_UNAVAILABLE)
                    or attempt == 7
                ):
                    raise
                if self._closed.wait(0.25 * (attempt + 1)):
                    raise

    def bind_productive(self, source):
        from mesh.runtime.fleet_native_productive_dispatch import NativeProductiveTraining
        with self._operations, self._lock:
            require(not self._closed.is_set() and type(source) is NativeProductiveTraining and source.journal is self._numerical
                    and source.journal.backend is self._backend and self._lt is None and self._productive is None,
                    D.REFUSED_BINDING)
            self._productive = source

    def mount_lt(self, *, asynchronous, **bindings):
        from mesh.participant.backends.base import NativeLT
        from mesh.runtime.fleet_async import FleetAsync
        from mesh.runtime.fleet_verify import VerificationPolicy
        policy = bindings.get('policy')
        require(type(policy) is VerificationPolicy and type(asynchronous) is FleetAsync
                and S.RUN_OBJECTS.encode(self.inputs.run_object) == policy.run_bytes
                and S.RUN_OBJECTS.encode(self.window.policy.reader.cut._run) == policy.run_bytes
                and S.RUN_OBJECTS.encode(asynchronous.ro) == policy.run_bytes,
                D.REFUSED_POLICY)
        with self._operations, self._lock:
            self._check()
            require(self._lt is None and self._productive is None and self.window.progress.tokens == self._backend.progress().tokens,
                    D.REFUSED_STATE)
            require((bindings.get('participant_id'), bindings.get('incarnation')) ==
                    (self.inputs.participant_id, self.inputs.incarnation), D.WRONG_INCARNATION)
            mounted = NativeLT(self._backend, lock=self._lock, **bindings)
            require(mounted.session.backend.class_id == self.window.binding.capacity_class,
                    D.REFUSED_POLICY)
            require(mounted.session._load()['total'] == self._backend.progress().tokens,
                    D.REFUSED_PREDECESSOR, 'nonzero restored LT totals require authoritative reconciliation')
            mounted.operations = self._operations
            self._lt, self._asynchronous = mounted, asynchronous

    def dispatch(self, work_class, *, task=None, training=None):
        require(work_class in ('training', 'verification'), D.REFUSED_BINDING)
        if work_class == 'verification':
            require(training is None and task is not None, D.REFUSED_BINDING)
            from mesh.runtime.fleet_native_verifier_inbox import NativeVerificationTurn
            if type(task) is NativeVerificationTurn:
                return task.execute(self)
            return self.verify(task)
        require(task is None, D.REFUSED_BINDING)
        return self.step(training=training)

    def verify(self, task):
        with self._operations:
            require(self._lt is not None, D.RETRY_UNAVAILABLE, 'LT source/backend mount unavailable')
            with self._lock:
                self._check()
                before, steps = self._sample().tokens, self._steps()
                self._health()
            # LT takes the journal before the execution/native locks. Every
            # positive wrapper call holds _operations; cancellation bypasses it.
            receipt = self._lt.verify(task)
            with self._lock:
                require(self._sample().tokens == before and self._steps() == steps,
                        D.REFUSED_PREDECESSOR, 'verification changed productive state')
                self._health()
                self._check()
            return receipt

    def _verification_window(self):
        health = self._health()
        require((health['accumulation'], health['microsteps_in_window'], self._backend.progress().tokens) ==
                (self.window.accumulation, self.window.microsteps, self.window.progress.tokens),
                D.REFUSED_PREDECESSOR, 'resident verifier differs from its signed accumulation window')

    def defer_verification(self, budget, work):
        """Only a healthy, physically matching partial window can defer an unsigned job."""
        with budget.locked(self._operations), budget.locked(self._lock):
            if self.window.at_boundary:
                return False
            self._check(boundary=False, verifying=work, budget=budget)
            self._verification_window()
            budget.check()
            return True

    @contextmanager
    def verification_safe_point(self, budget, *, verifying=None):
        """Keep the resident learner stable through independent numerical verification."""
        from mesh.runtime.fleet_native_numerical import capture
        with budget.locked(self._operations), budget.locked(self._lock):
            self._check(verifying=verifying, budget=budget)
            self._verification_window()
            before = capture(self._backend, boundary=budget.check)
            try:
                yield
            finally:
                # A failed child also has to leave the original learner intact.
                # If readback is impossible, close the LR window before any
                # observation can be signed or another productive step started.
                try:
                    require(capture(self._backend, boundary=budget.check) == before,
                            D.REFUSED_DIGEST, 'isolated replay changed resident numerical state')
                    self._verification_window()
                    self._check(verifying=verifying, budget=budget)
                    budget.check()
                except BaseException:
                    self.window.abort()
                    raise

    @contextmanager
    def _training_scope(self, training):
        if self._numerical is None:
            with self._operations, self._lock:
                yield None
            return
        from mesh.participant.backends.base import LTTrainingDispatch
        from mesh.runtime.committed_reads import ReadBudget
        from mesh.runtime.fleet_verify import _deadline
        end = time.monotonic() + self.inputs.run_object['limits']['active_workflow_budget_ms'] / 1000
        if training is not None:
            require(type(training) is LTTrainingDispatch, D.MISSING_FIELD)
            _deadline(training.deadline)
            end = min(end, training.deadline)
        client = self._numerical.client
        end = self._numerical.dispatch_deadline(end)
        with client.operation_deadline(end) as end:
            budget = ReadBudget(end, client.endpoint.cancel)
            with budget.locked(self._operations), budget.locked(self._lock):
                yield budget

    def step(self, *, training=None):
        from mesh.participant.backends.base import LTTraining, LTTrainingDispatch
        phase_timer = getattr(self._backend.backend, '_phase_timer', None) if self.spark else None
        if phase_timer is not None:
            phase_timer.begin_step()
        t_pre = phase_timer.start() if phase_timer is not None else 0
        with self._training_scope(training) as budget:
            entered = False
            committed = 0
            try:
                self._check(boundary=False)
                if 'verification_policy' in self.inputs.run_object:
                    if self._productive is None:
                        require(self._lt is not None and self._asynchronous is not None,
                                D.RETRY_UNAVAILABLE, 'mandatory LT caller/source unavailable')
                    else:
                        require(type(training) is LTTrainingDispatch and training.source is self._productive
                                and self._lt is None and budget is not None, D.REFUSED_BINDING)
                    require(type(training) is LTTrainingDispatch and all(callable(getattr(training.source, k, None))
                        for k in ('prepare', 'observe')), D.MISSING_FIELD,
                        'authenticated productive source and original deadline required')
                    from mesh.runtime.fleet_verify import _deadline
                    _deadline(training.deadline)
                else:
                    require(training is None, D.REFUSED_POLICY)
                self._health()  # Validate telemetry grammar before numerical/accounting mutation.
                before, steps = self.window.progress, self._steps()
                if self._lt is not None:
                    identity = training.source.prepare(before_tokens=before.tokens, deadline=training.deadline)
                    original = self._lt.begin_training(identity, before_tokens=before.tokens, deadline=training.deadline)
                numerical = None
                if self._productive is not None:
                    numerical = self._productive.prepare(before_tokens=before.tokens, deadline=budget.deadline)
                    budget.check()
                elif self._numerical is not None:
                    numerical = self._numerical.begin(deadline=budget.deadline)
                    budget.check()
                if phase_timer is not None:
                    phase_timer.stop('exec_pre_guards', t_pre)
                if self._trunk_adapter is not None and hasattr(self._trunk_adapter, 'check_fold_health'):
                    self._trunk_adapter.check_fold_health(join_pending=True)
                entered = True
                result = self._backend.step()
                t_post = phase_timer.start() if phase_timer is not None else 0
                after = self._sample()
                committed = self._steps() - steps
                require(committed in (0, 1), D.REFUSED_STATE)
                self._health()
                if self.spark:
                    require(type(result.optimizer_applied) is bool
                            and result.optimizer_applied == bool(committed), D.REFUSED_STATE)
                else:
                    require(type(result.optimizer_committed) is bool
                            and result.optimizer_committed == bool(committed), D.REFUSED_STATE)
                dedup_post_guard = os.environ.get('MESH_POST_GUARD_DEDUP', '1').strip().lower() not in ('0', 'false', 'no', 'off')
                self._check(
                    boundary=False,
                    training_active=True,
                    check_window=(not dedup_post_guard) or (self._productive is not None or self._numerical is not None),
                )
                if self._productive is not None:
                    self._productive.observe(numerical, result, before_tokens=before.tokens,
                                             after_tokens=after.tokens, deadline=budget.deadline)
                    if result.actual_tokens == 0 and after == before:
                        require(committed == 0, D.REFUSED_STATE)
                        self.window.check_progress()
                        if phase_timer is not None:
                            phase_timer.stop('exec_post_guards', t_post)
                        self._publish()
                        budget.check()
                        return result
                elif self._numerical is not None:
                    self._numerical.finish(numerical, result)
                if self._lt is not None and result.actual_tokens == 0:
                    require(after.tokens == before.tokens and committed == 0, D.REFUSED_STATE)
                    # No productive microstep occurred. In particular an idle
                    # backend may return the identical Progress sample. A
                    # masked batch can settle input parts without LR/FAA credit.
                    self.window.check_progress()
                    retryable = result.batch_id is None and result.status in ('waiting', 'idle')
                    self._lt.finish_training(original, after_tokens=after.tokens,
                        deadline=training.deadline, retryable=retryable)
                    if phase_timer is not None:
                        phase_timer.stop('exec_post_guards', t_post)
                    self._publish()
                    if budget is not None:
                        budget.check()
                    return result
                self.window.record(result.actual_tokens, before=before, after=after,
                                   optimizer_committed=bool(committed))
                if phase_timer is not None:
                    phase_timer.stop('exec_post_guards', t_post)
                if committed and self._trunk_adapter is not None:
                    window_tokens = int(after.tokens - before.tokens) or int(result.actual_tokens)
                    self._trunk_adapter.after_optimizer_step(
                        self._steps(), window_tokens, phase_timer=phase_timer,
                    )
                if committed and self._expert_adapter is not None:
                    t_exp = phase_timer.start(cuda=True) if phase_timer is not None else 0
                    try:
                        self._expert_adapter.after_optimizer_step(self._steps())
                    except Exception as exp_exc:
                        import json as _json
                        print(
                            f'LEGACY_EXPERT_RELAY_DEGRADED {_json.dumps({"step": int(self._steps()), "error": f"{type(exp_exc).__name__}: {exp_exc}"}, sort_keys=True)}',
                            flush=True,
                        )
                    finally:
                        if phase_timer is not None:
                            phase_timer.stop('expert_sync', t_exp, cuda=True)
                # R1 observes the resident optimizer through the rank MAC.
                # Independent G verification can outlive a projection interval.
                # Publish the measured safe point before waiting for its signed
                # observation. LT still owns the original accounting operation.
                t_pub = phase_timer.start() if phase_timer is not None else 0
                self._publish()
                if self._lt is not None:
                    if after.tokens != before.tokens:
                        observation = training.source.observe(identity, result, before_tokens=before.tokens,
                            after_tokens=after.tokens, deadline=training.deadline)
                        require(type(observation) is LTTraining and observation.deadline == training.deadline,
                                D.PAYLOAD_FORK, 'productive stamp changed original budget')
                        self._lt.record_training(observation, asynchronous=self._asynchronous,
                            before_tokens=before.tokens, after_tokens=after.tokens)
                    self._lt.finish_training(original, after_tokens=after.tokens, deadline=training.deadline)
                if budget is not None:
                    budget.check()
                if phase_timer is not None:
                    phase_timer.stop('exec_publish', t_pub)
                if committed and self._checkpoint_hook is not None:
                    t_ckpt = phase_timer.start() if phase_timer is not None else 0
                    try:
                        self._checkpoint_hook(self._steps(), int(after.tokens))
                    except Exception as ckpt_exc:
                        import json as _json
                        print(
                            f'LEGACY_TRUNK_CHECKPOINT_ALERT {_json.dumps({"reason": "hook_error", "step": int(self._steps()), "error": f"{type(ckpt_exc).__name__}: {ckpt_exc}"}, sort_keys=True)}',
                            flush=True,
                        )
                        if getattr(ckpt_exc, 'fatal_protocol', False):
                            raise
                    finally:
                        if phase_timer is not None:
                            phase_timer.stop('checkpoint', t_ckpt)
                if committed and self._trunk_adapter is not None:
                    # Sealed trunk-outage policy only (a no-op otherwise): the step is accounted and
                    # its deadline checked; a learner with no trunk home left waits here.
                    _trunk_pause = getattr(self._trunk_adapter, 'pause_while_trunk_is_gone', None)
                    if callable(_trunk_pause):
                        _trunk_pause(self._steps())
                if committed and self.spark and hasattr(self._backend.backend, 'flush_step_log'):
                    self._backend.backend.flush_step_log()
                return result
            except BaseException as exc:
                if committed and self.spark and hasattr(self._backend.backend, 'flush_step_log'):
                    try:
                        self._backend.backend.flush_step_log()
                    except Exception:
                        pass
                if not entered and isinstance(exc, DynError) and exc.status in (
                        D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER, D.HEAD_BELOW_FLOOR, D.HEAD_STALE):
                    raise  # Read-only mount outage; original operation remains unstarted.
                import traceback as _tb
                print(
                    f'NativeExecution.step failed ({type(exc).__name__}: {exc}):\n{_tb.format_exc()}',
                    flush=True,
                )
                self.window.abort()
                try:
                    self._publish(healthy=False)
                except Exception:
                    pass  # Original fault wins; EOF cannot manufacture a stop fence.
                raise

    def _at_boundary(self, method, *args, budget=None, **kwargs):
        with (self._operations if budget is None else budget.locked(self._operations),
              self._lock if budget is None else budget.locked(self._lock)):
            try:
                self._check(budget=budget)
                steps = self._steps()
                result = getattr(self._backend, method)(*args, **kwargs)
                require(self._backend.progress().tokens == self.window.progress.tokens and self._steps() == steps,
                        D.REFUSED_PREDECESSOR, 'operation changed productive recovery counters')
                self._check(budget=budget)
                return result  # Original bytes/receipts, including BF16 and all warm state.
            except BaseException:
                self.window.abort()
                raise

    def capture(self, *args, **kwargs):
        method = 'capture' if self.spark else ('capture_owner_contribution'
            if S.is_native_owner_layout(self.inputs.run_object)
            else 'capture_contribution')
        return self._at_boundary(method, *args, **kwargs)

    def capture_state(self, *args, **kwargs):
        """Full warm-state readback uses the SAME lock and current LR checks."""
        return self._at_boundary('capture_state', *args, **kwargs)

    def capture_block(self, block, *, head_bytes, budget=None):
        return self._at_boundary('capture_block', block, head_bytes=head_bytes, budget=budget)

    def owner_transfer(self, control, operation, state=None):
        """An original HANDOFF/SEALED cut authorizes only its owner safe point.

        The training permission may be held during an exact transfer. The
        independently checked transfer source, local class, current fence, LR
        boundary and both backend locks remain mandatory for this narrower
        operation. No step, grant or completion executes in this scope.
        """
        from mesh.runtime.fleet_native_transfer import NativeTransferControl
        require(type(control) is NativeTransferControl and control.inputs is self.inputs and
                operation in ('capture', 'install', 'stop'), D.REFUSED_BINDING)
        with ExitStack() as locks:
            locks.enter_context(control.fleet.client.operation_deadline(control.budget.deadline))
            locks.enter_context(control.budget.locked(self._operations))
            locks.enter_context(control.budget.locked(self._lock))
            if self.spark:
                invoke = locks.enter_context(self._backend.owner_safe_point())
            else:
                locks.enter_context(control.budget.locked(self._backend._lock))
                def invoke(method, *args, **kwargs):
                    return getattr(self._backend, method)(*args, **kwargs)
            control.budget.check()
            try:
                require(not self._closed.is_set() and self.inputs.fence_source() is None, D.REVOKED)
                if self._numerical is not None:
                    self._numerical.require_settled(budget=control.budget)
                self.window.check_boundary()
                self._health()
                require(self.window.policy.reader.assess(self.window.binding.capacity_class).owner_eligible is True,
                        D.REFUSED_CAPACITY)
                before, steps = self._sample().tokens, self._steps()
                with control.scope(operation):
                    if operation == 'capture':
                        require(state is None, D.REFUSED_BINDING)
                        first = invoke('capture_block', control.block, head_bytes=control.head)
                    elif operation == 'stop':
                        require(state is None, D.REFUSED_BINDING)
                        first = invoke('stop_after_handoff', control.block, own_bytes=control.own,
                            head_bytes=control.head, participant_id=self.inputs.participant_id,
                            incarnation=self.inputs.incarnation)
                    else:
                        require(state is not None and state.block == control.block, D.REFUSED_BINDING)
                        first = invoke('install_block', state, head_bytes=control.head,
                                                           expected_digest=control.state_digest)
                    second = invoke('capture_block', control.block, head_bytes=control.head)
                    require(first.to_bytes() == second.to_bytes(), D.REFUSED_DIGEST)
                    control.check()
                require(self._sample().tokens == before == self.window.progress.tokens and self._steps() == steps,
                        D.REFUSED_PREDECESSOR)
                self.window.check_boundary()
                self._health()
                control.budget.check()
                return first
            except BaseException:
                self.window.abort()
                if operation in ('install', 'stop'):
                    if self.spark:self._backend.backend._tainted = True
                    else:self._backend._fault = 'native-owner-transfer'
                raise

    def install_committed(self, control, state):
        """Exact accepted E owner state under the full training safe point.

        The original supervisor proves the current complete E payload. This
        path cannot use I's narrower transfer permission or a proof digest as
        a numerical source, and it retains every ordinary mount/LR/LT check.
        """
        from mesh.runtime.fleet_native_committed_install import NativeCommittedControl
        from mesh.runtime.promotion_adoption import BlockInstallState
        require(type(control) is NativeCommittedControl and control.inputs is self.inputs and
            type(state) is BlockInstallState and state.block == control.block and
            control.state_digest is not None and state.state_digest == control.state_digest,
            D.REFUSED_BINDING)
        with ExitStack() as locks:
            entered = False
            try:
                locks.enter_context(control.fleet.client.operation_deadline(control.budget.deadline))
                locks.enter_context(control.budget.locked(self._operations))
                locks.enter_context(control.budget.locked(self._lock))
                if self.spark:
                    # Spark's public install acquires its non-reentrant safe
                    # point again at mutation time. Reject an already busy
                    # device before spending the install budget on rank RPCs.
                    require(not self._backend.backend._lock.locked(), D.REFUSED_STATE)
                else:
                    # MLX's public block operation reacquires this same RLock.
                    # Obtain it under the ORIGINAL install allocation before
                    # any permission/readback hook can wait behind device work.
                    locks.enter_context(control.budget.locked(self._backend._lock))
                self._check(budget=control.budget)
                control.check()
                entered = True
                with control.scope(self):
                    actual = self._at_boundary('install_block', state, head_bytes=control.head,
                        expected_digest=control.state_digest, budget=control.budget)
                control.check()
                require(actual.to_bytes() == state.to_bytes(), D.REFUSED_DIGEST)
                self._check(budget=control.budget)
                return actual
            except BaseException:
                self.window.abort()
                if entered:
                    if self.spark:self._backend.backend._tainted = True
                    else:self._backend._fault = 'native-committed-install'
                raise

    def install_block(self, state, *, head_bytes, expected_digest):
        require('verification_policy' not in self.inputs.run_object, D.RETRY_UNAVAILABLE,
                'LT block installation requires independently committed owner I authorization')
        return self._at_boundary('install_block', state, head_bytes=head_bytes, expected_digest=expected_digest)

    def install_synced(self, prepared, **kwargs):
        """Install the original main expert artifact at this host's safe point.

        The trusted source supplies the independently accepted expectation.
        Backend preflight/readback, current permission and LR checks remain
        mandatory. This grants no E/I publication or LT install authority.
        """
        require(self.spark, D.RETRY_UNAVAILABLE, 'MLX expert installation requires a complete accepted export')
        require('verification_policy' not in self.inputs.run_object, D.RETRY_UNAVAILABLE,
                'LT installation requires independently committed owner I authorization')
        return self._at_boundary('install_synced', prepared, **kwargs)

    def install(self, *args, **kwargs):
        require('verification_policy' not in self.inputs.run_object, D.RETRY_UNAVAILABLE,
                'LT installation requires independently committed owner I authorization')
        # MLX swaps a staged session and its counters atomically. Refuse an
        # incompatible accepted export BEFORE that swap, rather than discovering
        # the mismatch with the old LR window after installation succeeded.
        if not self.spark:
            with self._operations, self._lock:
                export = kwargs.get('export')
                require(export is not None and export.counters == self._backend._counters
                        and export.counters['productive_tokens'] == self.window.progress.tokens,
                        D.REFUSED_PREDECESSOR, 'replacement counters differ from LR recovery boundary')
                return self._at_boundary('install_state', *args, **kwargs)
        return self._at_boundary('install_state', *args, **kwargs)

    def checkpoint(self, *args, **kwargs):
        return self._at_boundary('checkpoint', *args, **kwargs)

    def fold(self, **kwargs):
        return self._at_boundary('fold', **kwargs)

    def upgrade(self, *, role, learner_arm=None, owner_arm=None):
        from mesh.runtime.fleet_lr import upgrade_safe_point
        with self._operations, self._lock:
            entered = False
            try:
                self._check()
                entered = True
                return upgrade_safe_point(self.window, role=role, learner_arm=learner_arm, owner_arm=owner_arm)
            except BaseException as exc:
                if not entered and isinstance(exc, DynError) and exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    raise
                self.window.abort()
                raise

    def shadow(self, shadow, *, resolve_inputs, resolve_evidence, seed):
        from mesh.runtime.fleet_lr import shadow_safe_point
        with self._operations, self._lock:
            entered = False
            try:
                self._check()
                entered = True
                return shadow_safe_point(self.window, shadow, resolve_inputs=resolve_inputs,
                                         resolve_evidence=resolve_evidence, seed=seed)
            except BaseException as exc:
                if not entered and isinstance(exc, DynError) and exc.status in (D.RETRY_UNAVAILABLE, D.RETRY_NOT_LEADER):
                    raise
                self.window.abort()
                raise

    def cancel(self, *, fence=None):
        """Only a real committed fence may settle native grant tails."""
        current = self.inputs.fence_source()
        require(current is not None, D.REFUSED_AUTH, 'committed cancellation fence unavailable')
        require(fence is None or fence == current, D.REFUSED_AUTH, 'observed cancellation fence changed')
        fence = current
        with self._stop_lock:
            require(self._stop_fence in (None, fence), D.REFUSED_AUTH, 'latched cancellation fence changed')
            self._stop_fence = fence
        # Native cancellation is thread-safe and must reach an in-flight step;
        # acquiring the participant's step lock here could wait on a stuck kernel.
        method = self._backend.cancel if self.spark else self._backend.request_cancel
        try:
            try:
                if self._lt is not None:
                    self._lt.cancel_subject(self.inputs.participant_id, self.inputs.incarnation,
                                            deadline=time.monotonic())
            finally:
                method(fence)
        finally:
            self.window.abort()

    def settle_stop(self, *, fence):
        """Retry the backend's original fence settlement at its safe point.

        Cancellation deliberately invalidates LR. Do not reopen a training
        window just to let the original Abandon settle. No new pull or math
        occurs: both backend stop methods check their already latched fence.
        """
        with self._operations, self._lock:
            require(self.window.failed and self._stop_fence is not None and fence == self._stop_fence,
                    D.REFUSED_STATE)
            if self.spark:
                require(self._backend.backend._fence == fence, D.REFUSED_AUTH)
                return self._backend.poll_stop()
            backend = self._backend
            require(backend._cancel.is_set() or backend._drain.is_set(), D.REFUSED_STATE)
            require(backend._stop_request is not None and backend._stop_request[0] == fence, D.REFUSED_AUTH)
            with backend._lock:
                backend._settle_stop()
                return backend._result(backend._phase)

    def close(self):
        """Reap only this rank generation's LT processes; retain every journal."""
        self._closed.set()
        try:
            if self._expert_adapter is not None:
                try:
                    self._expert_adapter.stop()
                finally:
                    if self._trunk_adapter is not None:
                        self._trunk_adapter.stop()
            elif self._trunk_adapter is not None:
                self._trunk_adapter.stop()
        finally:
            if self._lt is not None:
                self._lt.close()

    def verified_install_preflight(self, task, result, acceptance, **kwargs):
        """Conjoin LT/T5 in the owner's transaction; this grants no install."""
        with self._operations:
            require(self._lt is not None, D.RETRY_UNAVAILABLE)
            self._check()
            return self._lt.install_preflight(task, result, acceptance,
                asynchronous=self._asynchronous, **kwargs)

    def recovery_checkpoint(self, sink):
        """MLX accounting-fault archive; never READY or permission to retrain."""
        with self._operations, self._lock:
            require(not self.spark and self.window.failed, D.REFUSED_STATE)
            return self._backend.recovery_checkpoint(sink)

    def eval_validation(self, val_bin_path, *, seq_len: int = 4096, max_windows: int = 32, window_offset: int = 0):
        """Run forward-only hold-out validation gate under the execution lock (P1-5)."""
        with self._lock:
            target = self._backend.backend if self.spark else self._backend
            fn = getattr(target, 'eval_validation', None)
            if not callable(fn):
                return None
            return fn(val_bin_path, seq_len=seq_len, max_windows=max_windows, window_offset=window_offset)
