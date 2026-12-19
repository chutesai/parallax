"""Fresh original peer native exports before the stopped control reaches FAA.

The ordinary rank's later FAA/E2 checkpoints cannot run while its cohort
contains a stopped subject. This observer uses only that healthy peer's
ORIGINAL admitted supervisor service. It grants no progress or control fact.
"""
import argparse
import json
import sys
from pathlib import Path
import threading
import time

from mesh.control import schema as S
from mesh.node_supervisor import supervisor as N
from mesh.node_supervisor.rank_bridge import RankBridge
from mesh.runtime.committed_reads import require
from mesh.wire import cbor
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle


class PeerNativeSource:
    def __init__(self, *, run_dir):
        self.oracle = external_oracle(run_dir)
        run = self.oracle.run
        require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
            and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2,
            D.REFUSED_POLICY)
        peers = [s['participant_id'] for s in run['cpu_execution']['subjects']
            if s['participant_id'] != run['cpu_ownership']['initial_holder']]
        require(len(peers) == 1, D.REFUSED_POLICY)
        self.pid, self.bridge, self.native_exports = peers[0], None, 0

    def bind_bridge(self, bridge):
        require(self.bridge is None and type(bridge) is RankBridge, D.REFUSED_AUTH)
        learner = getattr(bridge.service, 'learner', None)
        require(learner is not None and (bridge.pid, bridge.inc) == (self.pid, 1)
            and (learner.pid, learner.inc) == (self.pid, 1)
            and S.RUN_OBJECTS.encode(learner.run_object) == S.RUN_OBJECTS.encode(self.oracle.run)
            and S.binding_of(bridge.binding) == S.binding_of(self.oracle.run), D.WRONG_RUN)
        learner._check()
        self.bridge = bridge

    def capture_native(self, *, deadline=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(self.bridge is not None and not self.bridge.cancel.is_set(), D.REFUSED_STATE)
        # The original service repeats its complete current cut, source,
        # signature, native, lease, fence and closing deadline validators.
        with cbor.decoding_scope():
            result = self.bridge.service.request('CpuCausalNativeExport', {},
                deadline=end, cancel=self.bridge.cancel)
        require(time.monotonic() < end and not self.bridge.cancel.is_set(), D.REFUSED_DEADLINE)
        self.native_exports += 1  # IO diagnostic only.
        return result

    def retain_native(self, stop):
        keeper = self.bridge.service.fleet.reads.keeper
        interval = self.oracle.run['timing']['T_hb']/1000
        while not stop.is_set() and not self.bridge.cancel.is_set():
            head = getattr(keeper.accepted, 'head_cid', None)
            started = time.monotonic()
            retry_at = None
            try:
                head = self.capture_native()['head_cid']
            except DynError as exc:
                if stop.is_set() or self.bridge.cancel.is_set(): return
                if exc.status not in (D.RETRY_UNAVAILABLE, D.HEAD_BELOW_FLOOR,
                        D.HEAD_STALE, D.REFUSED_DEADLINE): raise
                # Bound attempt frequency by the heartbeat cadence. A full
                # native query may already have spent this entire interval.
                retry_at = started + interval
                print(f'peer native export refused {exc.status.name} after '
                    f'{time.monotonic()-started:.3f}s', file=sys.stderr, flush=True)
            # Each successful native transcript occupies a bounded journal
            # slot. Only a successor's signed time can cross the cutoff.
            # Retry incomplete exports, and open a fresh fully authenticated
            # export as soon as a different head is adopted.
            while not stop.is_set() and not self.bridge.cancel.is_set():
                current = keeper.accepted
                if current is not None and current.head_cid != head:
                    break
                wait = .05 if retry_at is None else min(.05, retry_at - time.monotonic())
                if wait <= 0 or stop.wait(wait):
                    break


def run(*, prefix, run_dir, supervisor_args):
    import mesh
    from mesh.node_supervisor.__main__ import _rejected_argv, parse_args
    from ops.fleet.test_environment import _installed_cpu_package
    from ops.qual.dyn_fin.control_stopped_trainer import production_dependencies, join_readers
    prefix, _ = _installed_cpu_package(prefix)
    require(Path(mesh.__file__).resolve() == (prefix/'src/mesh/__init__.py').resolve()
        and cbor._native_container_encode is not None, D.REFUSED_AUTH)
    require(_rejected_argv(supervisor_args) is None, D.REFUSED_AUTH)
    config = parse_args(supervisor_args)
    require(config.cpu is True and config.policy_version == 2 and config.rank_count == 1, D.REFUSED_POLICY)
    source = PeerNativeSource(run_dir=run_dir)
    deps = production_dependencies()
    original_open = deps.open_rank_bridge
    stop, errors, workers = threading.Event(), [], []
    def watch():
        try: source.retain_native(stop)
        except BaseException as exc: errors.append(exc)
    def open_bridge(ctx, result):
        bridge = original_open(ctx, result)
        try:
            source.bind_bridge(bridge)
            worker = threading.Thread(target=watch, name='m1-peer-native')
            workers.append(worker)
            worker.start()
        except BaseException:
            bridge.close()
            raise
        return bridge
    deps.open_rank_bridge = open_bridge
    try:
        code = N.run_supervisor(config, dependencies=deps)
    finally:
        stop.set()
        join_readers(workers, timeout_s=source.oracle.run['limits']['rpc_query_deadline_ms']/1000)
    if errors: raise errors[0]
    # Preserve the ORIGINAL supervisor return code. Its exit and this local
    # count cannot substitute for the independent new network health read.
    return code, source.native_exports


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--prefix', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('supervisor_args', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    tail = args.supervisor_args
    if tail[:1] == ['--']: tail = tail[1:]
    try: code, count = run(prefix=args.prefix, run_dir=args.run_dir, supervisor_args=tail)
    except Exception as exc:
        print(json.dumps(dict(component_verified=False, acceptance_pass=False,
            whole_process_control_qualified=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=False, acceptance_pass=False,
        whole_process_control_qualified=False, native_exports=count, supervisor_returncode=code)))
    return code


if __name__ == '__main__': raise SystemExit(main())
