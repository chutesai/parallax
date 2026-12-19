"""Authorize the public CPU baseline inside the original live observer."""
import re

from mesh.node_supervisor.status_codes import SupervisorExit
from mesh.runtime.committed_reads import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal_completion import CompletedCausal, probe_follows_exit
from ops.qual.dyn_fin.causal_grant_probe import ObservedDepartureDenial
from ops.qual.dyn_fin.causal_process_exit import ObservedDepartureExit
from ops.qual.dyn_fin.causal_progress import ProgressObservation


def progress_commitment(progress):
    """Pin the native cut, signed inputs and tensors of the original live replay."""
    require(type(progress) is ProgressObservation, D.REFUSED_AUTH)
    return dict(native_source=progress.checked.native_source_digest.hex(),
        request=ids.sha256(progress.request).hex(), reply=ids.sha256(progress.reply).hex(),
        heartbeat=ids.sha256(progress.heartbeat).hex(), before=ids.sha256(progress.before_parameters).hex(),
        after=ids.sha256(progress.after_parameters).hex())


def faa_commitment(install):
    """Pin the native cut and the installer's journaled signature."""
    from ops.qual.dyn_fin.causal_faa_journal import ObservedFaaInstall

    require(type(install) is ObservedFaaInstall, D.REFUSED_AUTH)
    return dict(native_source=install.checked.native_source_digest.hex(),
        signed_readback=ids.sha256(install.signed).hex())


def verify_stopped_receipt(row):
    """Validate the watchdog interval and both wire observations in the controller's receipt."""
    require(type(row) is dict and row.get('control') == 'stopped-trainer'
        and row.get('refusal') == D.REFUSED_DEADLINE.name
        and type(row.get('supervisor_returncode')) is int
        and row['supervisor_returncode'] == int(SupervisorExit.RANK_FAILED)
        and type(row.get('watchdog_timeout_ms')) is int and row['watchdog_timeout_ms'] == 60_000,
        D.REFUSED_RECEIPT, 'stopped trainer requires the original supervisor watchdog failure')
    mark, expired = row.get('progress_mark_ns'), row.get('watchdog_ns')
    require(type(mark) is int and type(expired) is int and mark >= 0
        and expired-mark > 60_000_000_000, D.REFUSED_RECEIPT, 'stopped trainer numerical interval')
    stopped = row.get('rank_stopped_ns')
    require(type(stopped) is int and 0 <= stopped < mark + 60_000_000_000, D.REFUSED_RECEIPT,
        'stopped trainer requires a kernel stop before the original numerical deadline')
    from ops.qual.dyn_fin.causal_stopped_wire import WIRE_LIMITS
    for field in ('run_object_sha256', 'participant_id', *(name+'_sha256' for name in WIRE_LIMITS)):
        require(type(row.get(field)) is str and re.fullmatch('[0-9a-f]{64}', row[field]),
            D.REFUSED_RECEIPT, 'stopped trainer lacks '+field)


def baseline(completed, package_sha256):
    """Consume the collector's linked, live-verified facts and real denial.

    The collector verifies signatures, exact work and native committed cuts at
    observation time. Its completion binder joins the original process exit and
    the retired donor's Issue on the still-serving relay to that same history.
    """
    require(type(completed) is CompletedCausal, D.REFUSED_AUTH,
        'independent live committed-cut completion required')
    facts = completed.collected.facts
    departure = facts['departure']
    donor, target = departure.donor_pid, departure.target_pid
    expected = {'upload', 'fold', 'install', 'handoff', 'departure'}
    for participant in (donor, target):
        expected.add('progress/'+participant)
        expected.update('faa/'+participant+'/'+name for name in ('router', 'indexer'))
    require(donor != target and facts.keys() == expected, D.REFUSED_RECEIPT)
    run = departure.checked.run
    require(run['execution_profile'] == 'cpu' and run['rank_count'] == 1
        and run['timing']['T_rank'] == 60_000, D.REFUSED_POLICY)
    package_digest = bytes.fromhex(package_sha256)
    progress_bytes = {}
    for participant in (donor, target):
        progress = facts['progress/'+participant]
        request = envelope.open_envelope(progress.request)['_body']
        require(progress.checked.run_env == departure.checked.run_env
            and request['package_digest'] == package_digest, D.REFUSED_BINDING,
            'original signed Join must bind the installed package')
        progress_bytes[participant] = progress_commitment(progress)
    denial, exited = completed.denied, completed.exited
    require(type(denial) is ObservedDepartureDenial and type(exited) is ObservedDepartureExit
        and exited.departure is denial.departure is departure
        and denial.probe.status in (D.INCARNATION_STALE, D.REFUSED_AUTH)
        and probe_follows_exit(exited.observed_ns, denial.probe.issue_started_ns, denial.probe.observed_ns),
        D.REFUSED_AUTH)
    faa_installs = {key: faa_commitment(fact) for key, fact in facts.items()
        if key.startswith('faa/')}
    handoff = facts['handoff']
    probe = denial.probe
    retained = {name: ids.sha256(raw).hex() for name, raw in (
        ('manifest', handoff.manifest), ('ready', handoff.ready), ('proof', departure.proof),
        ('final', departure.final), ('operator_intent', departure.operator_intent), ('original_rpc_auth', probe.auth),
        ('issue_response', probe.issue_response), ('relay_health_request', probe.native_request),
        ('relay_health_auth', probe.native_auth))}
    retained.update(native_source=departure.checked.native_source_digest.hex(),
        handoff_native_source=handoff.checked.native_source_digest.hex(),
        denial_native_source=probe.checked.native_source_digest.hex())
    return dict(facts=sorted(expected), faa_install_sha256=faa_installs, progress_sha256=progress_bytes,
        run_object_sha256=ids.sha256(departure.checked.run_env).hex(),
        package_sha256=package_sha256, drain_authorization=dict(
            retired_participant=donor, original_issue_sha256=ids.sha256(denial.probe.request).hex(),
            refusal=denial.probe.status.name, relay_peer=denial.probe.peer_id.hex(),
            relay_health_sha256=ids.sha256(denial.probe.native_result).hex(),
            retained_sha256=retained, natural_exit_pid=exited.processes.root_pid,
            exit_observed_ns=exited.observed_ns, issue_started_ns=probe.issue_started_ns,
            health_verified_ns=probe.observed_ns,
            registered_descendants=[pid for pid, _ in exited.processes.descendants]))
