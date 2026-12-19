"""Schedule new CPU preparations from a recent original signed head.

This is pacing, never permission. Every actual mutation still checks its own
current source and retains its original signature, handle and deadline. An
existing pending operation must never enter this wait or receive a new budget.
"""
import time

from mesh.control import schema as S
from mesh.runtime import cpu_lifecycle as L
from mesh.runtime.join_control_pack import require
from mesh.runtime.join_provider import READ_TRANSIENTS
from mesh.wire import envelope,ids
from mesh.wire.status import DynError,DynStatus as D


def opening_phase(fleet,run):
    end=preparation_lifetime(fleet,run)
    while True:
        remaining=(end-time.time_ns()//1_000_000)/1000
        require(remaining > 0,D.REFUSED_DEADLINE)
        budget=min(remaining,run['limits']['rpc_query_deadline_ms']/1000)
        deadline=time.monotonic()+budget
        try:
            # One complete MAC query owns this budget. Its supervisor already
            # reserves time to return a transient source refusal. Resampling
            # another full source in that query's tiny leftover interval can
            # overrun the MAC deadline and close an otherwise healthy channel.
            # The outer loop starts a NEW read within the original signed CPU
            # lifetime; no prepared mutation is changed or resubmitted here.
            phase=fleet.opening_snapshot(deadline=deadline)
            break
        except DynError as exc:
            if fleet.client.endpoint.cancel.is_set() or exc.status not in (*READ_TRANSIENTS,D.REFUSED_DEADLINE):
                raise
            # This observation has no mutation or ambiguous outcome. A fresh
            # query must still obtain the real closed-phase source, inside the
            # original signed CPU lifetime. No pending action is rebudgeted.
            require(time.time_ns()//1_000_000 < end,D.REFUSED_DEADLINE)
            time.sleep(.05)
    require(phase['run_status'] in ('OPENING','GENESIS'),D.REFUSED_STATE,
        'CPU genesis preparation requires the original closed training barrier')
    return phase


def preparation_lifetime(fleet,run):
    L.check(run)
    pid=fleet.client.context['participant_id']
    subject=next((s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid),None)
    require(subject is not None,D.REFUSED_AUTH)
    measured=S.CPU_EXECUTION_MEASUREMENT.decode(envelope.verify('cpu-execution-measurement',
        subject['measurement'],subject['node_pubkey']).body_bytes)
    # The original signed CPU lifetime bounds this read-only wait, including
    # restart. Elapsed time creates no work credit or mutation entitlement.
    end=measured['expiry_unix_ms']
    require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
    require(time.time_ns()//1_000_000 < end,D.REFUSED_DEADLINE)
    return end


def await_genesis(fleet,run):
    """A NEW seed workflow starts after the real opening policy transition.

    FAA seeds gate GENESIS -> TRAINING, not OPENING -> GENESIS. Waiting for
    that authenticated phase before preparing avoids spending an immutable
    mutation budget on the opening policy's in-flight fanout/adoption.
    """
    while True:
        phase = opening_phase(fleet,run)
        if phase['run_status'] == 'GENESIS':
            return phase
        # opening_phase repeats cancellation, original signed lifetime and
        # actual closed-phase source checks. Elapsed time is no authority.
        time.sleep(.05)


def validate_preparation(fleet,run):
    """Fresh original inputs for each NEW action; this schedules no wait."""
    end=preparation_lifetime(fleet,run)
    phase=opening_phase(fleet,run)
    require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
    require(time.time_ns()//1_000_000 < end,D.REFUSED_DEADLINE)
    return phase


def relay_source(fleet, run, body, *, paired_opening=False):
    """Fresh actual target/set queries before creating any mutation budget."""
    end = preparation_lifetime(fleet, run)
    while True:
        require(time.time_ns()//1_000_000 < end, D.REFUSED_DEADLINE)
        if not paired_opening:
            opening_phase(fleet, run)
        remaining = (end-time.time_ns()//1_000_000)/1000
        require(remaining > 0, D.REFUSED_DEADLINE)
        deadline = time.monotonic() + min(remaining, run['limits']['rpc_query_deadline_ms']/1000)
        try:
            result = fleet.client.request('OwnerRelays',
                dict(body,opening=True) if paired_opening else body, deadline=deadline)
            if paired_opening:
                require(type(result) is dict and 'opening' in result,D.REFUSED_BINDING)
                phase = result['opening']
                require(phase['run_status'] in ('OPENING','GENESIS'),D.REFUSED_STATE,
                    'CPU genesis preparation requires the original closed training barrier')
                result = {key:value for key,value in result.items() if key != 'opening'}
            return result
        except DynError as exc:
            if fleet.client.endpoint.cancel.is_set() or exc.status not in (
                    D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE, D.REFUSED_DEADLINE):
                raise
            require(time.time_ns()//1_000_000 < end, D.REFUSED_DEADLINE)
            time.sleep(.05)


def current_target(fleet, run, peer, *, paired_opening=False):
    require(type(peer) is bytes, D.NOT_IN_RELAY_SET)
    result = relay_source(fleet, run, dict(peer_id=peer),paired_opening=paired_opening)
    require(set(result) == {'relay', 'source_head_cid'} and result['relay']['peer_id'] == peer
        and ids.is_cid(result['source_head_cid']), D.REFUSED_BINDING)
    return result


def current_physical_target(fleet,run,peer,*,all_current=False):
    """The recipient itself must have adopted this new frame's current cut."""
    require(type(peer) is bytes,D.NOT_IN_RELAY_SET)
    require(type(all_current) is bool,D.REFUSED_BINDING)
    end=preparation_lifetime(fleet,run)
    while True:
        result=relay_source(fleet,run,dict(peer_ids=[peer],exact=True,
            **(dict(all_current=True) if all_current else {})),paired_opening=True)
        require(set(result)=={'relays','source_head_cid'} and type(result['relays']) is list
            and len(result['relays'])==1 and result['relays'][0]['peer_id']==peer
            and ids.is_cid(result['source_head_cid']),D.REFUSED_BINDING)
        remaining=(end-time.time_ns()//1_000_000)/1000
        require(remaining>0,D.REFUSED_DEADLINE)
        try:
            observed=fleet.client.request('OwnerHead',{},deadline=time.monotonic()+min(
                remaining,run['limits']['rpc_query_deadline_ms']/1000))
        except DynError as exc:
            if fleet.client.endpoint.cancel.is_set() or exc.status not in (*READ_TRANSIENTS,D.REFUSED_DEADLINE):raise
        else:
            require(set(observed)=={'head'},D.REFUSED_BINDING)
            head=S.CONTROL_HEAD.decode(envelope.verify('control-head',observed['head'],
                fleet.client.control_key).body_bytes)
            require(S.binding_of(head)==S.binding_of(run),D.WRONG_RUN)
            # The physical proof's closing checks precede its MAC delivery.
            # If adoption moved meanwhile, obtain ALL original input again
            # before the caller funds any first mutation deadline/auth.
            # This head observation supplies no physical/source permission.
            if ids.cid(observed['head'])==result['source_head_cid']:
                return dict(relay=result['relays'][0],source_head_cid=result['source_head_cid'])
        require(time.time_ns()//1_000_000<end,D.REFUSED_DEADLINE)
        time.sleep(.05)


def await_preparation_head(fleet,run,*,require_transition=False,baseline_head=None):
    return _await_head(fleet,run,lambda:opening_phase(fleet,run),
        require_transition=require_transition,baseline_head=baseline_head)


def await_source_successor(fleet,run,observed,*,end):
    """Wait for an authenticated new head within the observation and caller lifetimes."""
    from mesh.runtime.cpu_trained_source import _TargetBudget
    baseline,expiry = observed['source_head_cid'],observed['source_expiry_unix_ms']
    require(type(expiry) is int,D.REFUSED_BINDING)
    end = min(end,time.monotonic()+(expiry-time.time_ns()//1_000_000)/1000)
    await_accepted_successor(fleet,run,baseline,_TargetBudget(end,fleet.client.endpoint.cancel,expiry))


def await_accepted_successor(fleet,run,baseline,budget):
    """Observe an authenticated successor within the original caller's budget."""
    from mesh.runtime.fleet_cpu_faa_packet import checked_preflight_head
    from mesh.runtime.join_provider import _retry_read
    require(ids.is_cid(baseline),D.REFUSED_BINDING)
    while True:
        budget.check()
        query_end = min(budget.deadline,time.monotonic()+run['limits']['rpc_query_deadline_ms']/1000)
        try:
            reply = _retry_read(lambda:fleet.client.request('OwnerHead',dict(after=baseline),deadline=query_end),
                max(0,query_end-time.monotonic()),deadline=query_end,cancel=budget.cancel)
        except DynError as exc:
            if exc.status not in READ_TRANSIENTS:
                raise
            # No successor was observed. Query afresh within the same signed
            # source and workflow lifetimes, even if this MAC window is spent.
            budget.check()
            continue
        require(type(reply) is dict and set(reply)=={'head'},D.REFUSED_BINDING)
        checked_preflight_head(fleet,run,reply['head'])
        budget.check()
        if ids.cid(reply['head']) != baseline:
            return  # The caller repeats every live E, member, measurement and target check.


def await_training_head(fleet,run,*,observe_phase=None,baseline_head=None,current_ready=False):
    from mesh.runtime.fleet_cpu_faa_packet import training_observation
    if observe_phase is None:observe_phase=lambda:training_observation(fleet,run)
    return _await_head(fleet,run,observe_phase,baseline_head=baseline_head,current_ready=current_ready)


def _await_head(fleet,run,observe_phase,*,require_transition=False,baseline_head=None,current_ready=False):
    """Pace only NEW work; the observer supplies the original phase proof."""
    from mesh.runtime.fleet_cpu_faa_packet import check_training_abort
    end=preparation_lifetime(fleet,run)
    baseline=None
    initial=None
    if baseline_head is not None:
        initial=S.CONTROL_HEAD.decode(envelope.verify('control-head',baseline_head,
            fleet.client.control_key).body_bytes)
        require(S.binding_of(initial)==S.binding_of(run),D.WRONG_RUN)
        baseline=ids.cid(baseline_head)
    phase_due=0
    phase_cid=None
    observed_cid=None
    wait_after=None
    while True:
        check_training_abort()
        require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
        require(time.time_ns()//1_000_000 < end,D.REFUSED_DEADLINE)
        # A full phase source cannot change inside the same immutable head.
        # Keep only its CID as a pacing hint. OwnerHead still repeats its
        # original live learner/floor checks, and every eventual physical
        # proof and send independently repeats the complete phase/source.
        # Observers without a paired source retain the original timer.
        if time.monotonic() >= phase_due and (
                phase_cid is None or observed_cid is None or observed_cid!=phase_cid):
            try:
                phase=observe_phase()
                if type(phase) is dict and (
                        'source_head_cid' in phase or 'source_head' in phase):
                    require(ids.is_cid(phase.get('source_head_cid'))
                        and type(phase.get('source_head')) is bytes,D.REFUSED_BINDING)
                    source=S.CONTROL_HEAD.decode(envelope.verify('control-head',phase['source_head'],
                        fleet.client.control_key).body_bytes)
                    require(S.binding_of(source)==S.binding_of(run),D.WRONG_RUN)
                    require(ids.cid(phase['source_head'])==phase['source_head_cid'],D.REFUSED_DIGEST)
                    # The complete phase read observes its own current cut
                    # AFTER the sibling/turn wait. A genuine successor can
                    # arrive while that read is delivered; retain that real
                    # transition instead of starting the baseline afterward.
                    phase_cid=phase['source_head_cid']
                    if baseline is None:baseline=phase_cid
            except DynError as exc:
                if exc.status not in READ_TRANSIENTS:raise
                time.sleep(.05)
                continue
            phase_due=time.monotonic()+1
        # The full phase and its signature verification may consume the
        # remaining measurement lifetime before this independent MAC read.
        remaining=(end*1_000_000-time.time_ns())/1_000_000_000
        require(not fleet.client.endpoint.cancel.is_set(),D.RETRY_UNAVAILABLE)
        require(remaining>0,D.REFUSED_DEADLINE)
        query_end=time.monotonic()+min(remaining,run['limits']['rpc_query_deadline_ms']/1000)
        try:
            observed=fleet.client.request('OwnerHead',{} if wait_after is None else dict(after=wait_after),
                deadline=query_end)
        except DynError as exc:
            if exc.status not in READ_TRANSIENTS:raise
        else:
            require(set(observed) == {'head'},D.REFUSED_BINDING)
            head=S.CONTROL_HEAD.decode(envelope.verify('control-head',observed['head'],
                fleet.client.control_key).body_bytes)
            require(S.binding_of(head) == S.binding_of(run),D.WRONG_RUN)
            now=time.time_ns()//1_000_000
            require(now < end,D.REFUSED_DEADLINE)
            age=now-head['time_unix_ms']
            cid=ids.cid(observed['head'])
            observed_cid=cid
            if initial is not None:
                require(head['seq']>=initial['seq'] and
                    (head['seq']>initial['seq'] or cid==baseline),D.HEAD_BELOW_FLOOR,
                    'pacing requires the original preflight head or its actual successor')
            if baseline is None:baseline=cid
            # Grouped packets still need all exact physical proofs AFTER
            # this observation. A head older than their NEW-frame gate can
            # never pass that gate again. Wait here on cheap signed-head
            # observations rather than rebuilding the same expensive source
            # proofs. The full phase repeats above, and every eventual proof
            # and send retains its original authorization and deadline.
            if (current_ready and 0 <= age <= run['limits']['rpc_submit_deadline_ms']
                    or not current_ready and (cid != baseline or (not require_transition and
                        0 <= age <= run['limits']['rpc_submit_deadline_ms']//2))):
                return observed['head']
            # A paired phase and floor name the same immutable head. Once it
            # is too old, or a transition is required, another immediate MAC
            # query for it cannot advance this preparation. Ask the original
            # supervisor to wait for adoption under its existing read budget.
            if current_ready or phase_cid == cid and (
                    require_transition or age > run['limits']['rpc_submit_deadline_ms']//2):
                wait_after=cid
        time.sleep(.05)


def await_preparation_target(fleet,run,peer,*,exact=False,all_current=False):
    # A proof/view pair at the tail of a publication interval can become
    # obsolete immediately after return. Schedule NEW physical actions from
    # an actual signed successor, then obtain their real paired native input.
    # This wait creates no permission and never receives a pending operation.
    require(not all_current or exact,D.REFUSED_BINDING)
    await_preparation_head(fleet,run,require_transition=True)
    if exact:return current_physical_target(fleet,run,peer,all_current=all_current)
    return current_target(fleet,run,peer,paired_opening=True)
