import os
import time

"""B-owned Join handler allocated to R0 for Stage 1 integration."""
from mesh.wire.status import DynError
from mesh.wire.status import DynStatus as D


def install_admission_ingress(runtime, *, policy_copy, policy_record, signed_asn_snapshot,
                              operator_certificate, alarm_sink, committed_head_digest,
                              verify_seal=None, trust_store=None):
    """Services construction seam; runtime.plan is its authenticated plan.

    No extra policy signer/encoder: the signed RunObject and accepted copy both
    commit the canonical R4 policy CID. The ASN record is separately signed by
    the operator whose exact certificate is pinned inside that source CID.
    """
    from mesh.identity.admission_policy import AdmissionSettings, policy_for
    from mesh.identity.asn_source import ASNSource
    from mesh.identity.join import JoinVerifier
    from mesh.identity.puzzle import Puzzle
    from mesh.wire import ids
    from .ratelimit import RateLimiter
    settings = AdmissionSettings.from_policy(runtime.ro, policy_copy, policy_record)
    if runtime.ro.get('execution_profile') == 'production':
        from mesh.wire import cbor
        if not callable(verify_seal) or verify_seal(policy_bytes=cbor.encode(policy_record),
                sybil_bytes=cbor.encode(runtime.ro['sybil_policy']),
                signed_asn_snapshot=signed_asn_snapshot) is not True:
            raise DynError(D.REFUSED_POLICY, 'coordinator admission seal required')
    trust = runtime.trust if trust_store is None else trust_store
    source = ASNSource(signed_asn_snapshot, settings=settings,
        operator_certificate=operator_certificate, trust_store=trust)
    verifier = JoinVerifier(trust, binding=settings.binding,
                            capacity_classes=set(settings.allowed_capacity_classes))
    def read_revocation(binding, node_pubkey):
        from mesh.identity.admission_policy import revocation_suffix
        key = revocation_suffix(binding, node_pubkey)
        row, _ = runtime.store.get(runtime.members_partition.key(key))
        return None if row is None else row.value
    puzzle = (Puzzle(trust, run_object=runtime.ro,
        run_object_cid=ids.cid(runtime.plan.run_object_env), policy_cid=settings.record_cid)
        if settings.policy_name in {'open-ish', 'vouch-only'} else None)
    policy = policy_for(runtime.ro, verifier=verifier, settings=settings,
        read_revocation=read_revocation, puzzle=puzzle)
    limiter = RateLimiter(settings, clock=runtime.clock, asn_lookup=source,
        alert=alarm_sink, committed_head_digest=committed_head_digest)
    runtime.admission_settings, runtime.admission_policy = settings, policy
    runtime.admission_rate_limiter = limiter


def bind_admission_members(runtime, members, *, proven_source=None):
    from mesh.control.services.admission_queue import CurrentAdmissionReader, DurableAdmissionQueue
    settings = runtime.admission_settings
    selection = None
    if settings.proven_required:
        from mesh.control.liveness import RenewalSelection
        from mesh.control import schema as S
        selection = RenewalSelection(runtime.plan)
        if (S.binding_of(selection.ro) != S.binding_of(members.binding)
                or selection.ro['timing'] != members.timing
                or selection.ro['rate_limits'] != settings.record_cid
                or selection.ro['admission_policy'] != settings.policy_name):
            raise DynError(D.REFUSED_BINDING, 'admission constructor plan/timing differs')
    members.admission_settings = settings
    members.admission_selection = selection
    queue = DurableAdmissionQueue(members, settings, alerts=runtime.admission_rate_limiter.alerts)
    members.admission_queue = queue
    queue.recover()
    bootstrap = (dict(bootstrap_policy=runtime.composition.owner_policy, fetch_blob=runtime.sink.required_get)
        if 'bootstrap_contributors_cid' in runtime.ro else {})
    if 'native_member_history' in runtime.ro:
        from mesh.control.native_member_history import NativeMemberHistory
        if proven_source is not None:
            raise DynError(D.REFUSED_POLICY, 'conflicting members probation sources')
        proven_source = NativeMemberHistory(runtime, members)
    members.admission_reader = CurrentAdmissionReader(members, proven_source=proven_source, **bootstrap)
    runtime.admission_queue = queue
    runtime.admission_reader = members.admission_reader
    return queue


class AdmissionJoin:
    """R4 handler using services-owned construction and the members authority.

    Services supplies runtime.admission_settings/policy/queue. The queue belongs
    to the current Members instance, recovered before this handler serves it.
    Clients retry PENDING with the original launch identity; no request crypto
    or T-01 allocation is replaced by a relay-local advisory decision.
    """
    def __init__(self, runtime):
        self.runtime = runtime

    def __call__(self, ctx, body):
        from mesh.control import members as M
        from mesh.identity.certificates import DAY
        from mesh.wire import cbor, envelope, ids
        from ..dyn_service import HandlerResult
        runtime = self.runtime
        service = runtime.members_service
        if service is None:
            from ..dyn_relay.forward import forward_members
            return forward_members(runtime, ctx, 'Join', body)
        settings = getattr(runtime, 'admission_settings', None)
        policy = getattr(runtime, 'admission_policy', None)
        queue = getattr(runtime, 'admission_queue', None)
        if (settings is None or policy is None or queue is None
                or queue.members is not service.members
                or service.members.admission_settings != settings
                or service.members.admission_queue is not queue):
            raise DynError(D.RETRY_UNAVAILABLE, 'R4 policy/FIFO not mounted on elected members')
        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        parts = cbor.decode(body)
        auth = getattr(ctx.auth, 'auth', ctx.auth)
        from mesh.control import open_admission as OA
        oa_enabled = OA.is_enabled(runtime.ro)
        oa_hwm = getattr(runtime, 'open_admission_hwm_path', None)
        oa_head_prov = getattr(runtime, 'signed_head_open_admit_log_head', None)
        if not callable(oa_head_prov):
            oa_head_prov = None
        oa_reader = (
            OA.OpenAdmissionStoreReader(
                runtime.store,
                runtime.ro,
                partition=runtime.members_partition,
                hwm_path=oa_hwm,
                head_log_head_provider=oa_head_prov,
            )
            if oa_enabled
            else None
        )
        raw_join_token = parts.get('join_token', b'')
        use_open_admit = oa_enabled and OA.is_open_admit_token(raw_join_token)
        if use_open_admit:
            from types import SimpleNamespace
            from mesh.identity.join import JoinVerifier
            req_preview = envelope.open_envelope(parts['join_request'])['_body']
            node_pub_preview = req_preview.get('node_pubkey')
            if not (isinstance(node_pub_preview, bytes) and len(node_pub_preview) == 32):
                raise DynError(D.REFUSED_BINDING, 'invalid node_pubkey in JoinRequest')
            caller_pub = getattr(auth, 'signer_pubkey', None) or getattr(auth, 'node_pubkey', None)
            if caller_pub != node_pub_preview:
                raise DynError(D.REFUSED_BINDING, 'JoinRequest node_pubkey does not match RPC caller key')
            # Verify the JoinRequest Ed25519 signature BEFORE performing any control-store reads (L6).
            envelope.verify('join-request', parts['join_request'], node_pub_preview)
            pid_preview = ids.participant_id(node_pub_preview)
            cur_part = service.members.participant(pid_preview)
            req_gen = req_preview.get('launch_generation', 1)
            if cur_part is None:
                expected_inc = 1
            elif type(req_gen) is int and req_gen <= int(cur_part['launch_generation']):
                expected_inc = int(cur_part['incarnation'])
            else:
                expected_inc = int(cur_part['incarnation']) + 1
            require_att = bool(runtime.ro['open_admission'].get('require_attestation', False))
            oa_record, _oa_raw = oa_reader.verify_participant(
                pid_preview,
                expected_inc,
                node_pubkey=node_pub_preview,
                now_ms=runtime.clock(),
                check_attestation=require_att,
            )
            oa_token_id = OA.open_admission_token_id(
                oa_record['record_id'],
                pid_preview,
                launch_generation=int(req_gen) if type(req_gen) is int and req_gen >= 1 else 1,
                run_id=runtime.ro['run_id'],
            )

            class _OpenAdmitCreds:
                binding = dict(settings.binding)

                def verify_token(self, signed_join_token, *, node_pubkey, capacity_classes):
                    if node_pubkey != oa_record['node_pubkey']:
                        raise DynError(D.REFUSED_BINDING, 'open admission pubkey mismatch')
                    if oa_record['capacity_class'] not in capacity_classes:
                        raise DynError(D.REFUSED_CAPACITY, 'open admission capacity_class not allowed')
                    return SimpleNamespace(body=dict(
                        token_id=oa_token_id,
                        capacity_class=oa_record['capacity_class'],
                    ))

            verifier = JoinVerifier(
                _OpenAdmitCreds(),
                binding=settings.binding,
                capacity_classes=set(settings.allowed_capacity_classes),
            )
            admission = verifier.verify(parts['join_request'], raw_join_token, rpc_auth=auth)
        else:
            admission = policy.verify(parts['join_request'], raw_join_token, rpc_auth=auth)
            if oa_reader is not None and oa_reader.is_revoked(admission.participant_id):
                raise DynError(D.REVOKED, 'participant revoked by validator quorum')
        # Even retained authentication replies must encounter today's ledger.
        if service.members.read_admission_revocation(settings.binding, admission.node_pubkey) is not None:
            raise DynError(D.REVOKED)
        request = envelope.open_envelope(parts['join_request'])['_body']
        runtime._assert_signer()
        if use_open_admit:
            from mesh.control import schema as _S
            signer = runtime.trust.verify_control_service(
                runtime.trust.controls[ids.kid(runtime.plan.control_service_pubkey)])
            issuer = ids.kid(signer.body['subject_pubkey'])
            expiry = min(
                int(oa_record['expires_at_ms']),
                signer.body['not_after_unix_ms'],
                runtime.clock() + _S.join_cert_max_lifetime_ms(runtime.ro),
            )
        elif settings.policy_name in {'token-v1', 'key-bound'}:
            token = runtime.trust.verify_token(raw_join_token, node_pubkey=admission.node_pubkey,
                capacity_classes=set(settings.allowed_capacity_classes))
            issuer, expiry = token.signer_key_id, token.body['expiry_unix_ms']
        else:
            # No synthetic JoinToken expiry: open admission certificates are
            # bounded by the CURRENT certified control signer and B's one day.
            signer = runtime.trust.verify_control_service(
                runtime.trust.controls[ids.kid(runtime.plan.control_service_pubkey)])
            issuer = ids.kid(signer.body['subject_pubkey'])
            expiry = min(signer.body['not_after_unix_ms'], runtime.clock() + DAY)
        adapted = M.Admission(request, admission.token_id, issuer, admission.capacity_class, expiry)
        accepted = runtime.current_head()
        if time.monotonic() >= ctx.deadline:
            raise DynError(D.REFUSED_DEADLINE)
        # Terminal departures may have released their queue reservation, but
        # B's retained launch outcome remains authoritative. Never turn that
        # exact retry into an endless PENDING or enqueue an older generation.
        current = service.members.participant(admission.participant_id)
        retained = current is not None and admission.launch_generation <= current['launch_generation']
        ticket = None
        if not retained:
            preflight = service.members.preflight_join(adapted)
            if not preflight.ok:
                # The earlier participant read was only a scheduling hint.
                # A concurrent identical launch may have committed meanwhile.
                latest = service.members.participant(admission.participant_id)
                retained = latest is not None and admission.launch_generation <= latest['launch_generation']
                if not retained:
                    return HandlerResult(preflight.status)
        if not retained:
            submitted = queue.submit(admission, deadline=ctx.deadline, expires_unix_ms=expiry)
            if submitted.status != D.PENDING:
                return HandlerResult(submitted.status, retry_after_ms=submitted.retry_after_ms)
            queue.take(deadline=ctx.deadline, ticket=submitted.ticket)
            if not queue.reserved(submitted.ticket, deadline=ctx.deadline):
                return HandlerResult(D.PENDING, retry_after_ms=settings.service_time_ms)
            ticket = submitted.ticket
        out = service.members.join(adapted, reply_signer=runtime._join_signer(admission, expiry),
            head_cid=accepted.head_cid, deadline=ctx.deadline)
        reply = b''
        if out.ok:
            reply = service.members.join_artifacts(admission.participant_id, admission.launch_generation)[0]
            try:
                runtime.authenticator.remember_reply(ctx.auth, reply)
            except DynError:
                pass  # Optional cache cannot suppress a receipt-proven reply.
            try:
                if ticket is None:
                    from dataclasses import asdict
                    retained_ticket = ids.sha256(cbor.encode(asdict(admission)))
                    if queue.reserved(retained_ticket, deadline=ctx.deadline):
                        ticket = retained_ticket
                if ticket is not None:
                    queue.complete(ticket, deadline=ctx.deadline)
            except Exception:
                # Membership is proved committed. Keep the reservation for
                # authoritative recovery and return the ORIGINAL artifact.
                pass
        elif ticket is not None and out.status in queue.terminal_refusals:
            try:
                queue.refuse(ticket, out.status, deadline=ctx.deadline)
            except DynError:
                # Lost authority/ambiguous cancellation retains capacity until
                # the exact operation is recovered; never claim a free slot.
                pass
        return HandlerResult(out.status, reply)


def register(dispatcher, context):
    if (
        not os.environ.get("MESH_DYN_RUN_DIR")
        and getattr(context, "relay_runtime", None) is None
    ):
        return

    def replay_guard(node_pubkey):
        from mesh.identity.admission_policy import revocation_suffix
        runtime = getattr(context, 'relay_runtime', None)
        if runtime is None:
            raise DynError(D.RETRY_UNAVAILABLE)
        key = revocation_suffix(runtime.binding, node_pubkey)
        row, _ = runtime.store.get(runtime.members_partition.key(key))
        if row is not None:
            raise DynError(D.REVOKED)

    context.admission_replay_guard = replay_guard

    def join(ctx, body):
        runtime = getattr(ctx.context, "relay_runtime", None)
        if runtime is None:
            raise DynError(D.RETRY_UNAVAILABLE)
        if getattr(runtime, 'admission_settings', None) is not None:
            # Runtime owns bounded ingress and the post-commit lifecycle of
            # the real elected membership service. Its v2 request path calls
            # this same AdmissionJoin authority, without a second allocation.
            return runtime.join(ctx, body)
        if runtime.ro.get('admission_policy') in {'open-ish', 'vouch-only'} or runtime.ro.get('v') == 2:
            raise DynError(D.RETRY_UNAVAILABLE, 'R4 inputs missing')
        return runtime.join(ctx, body)

    dispatcher.register_handler(
        "DynJoin", "Join", join, allow_incarnation_zero=True, max_body=64 * 1024
    )
