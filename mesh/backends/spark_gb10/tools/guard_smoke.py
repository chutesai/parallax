"""External physical-UMA watchdog for the granted, owned smoke process group."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


def memory():
    m = {k: int(v.split()[0])*1024 for k, v in
         (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
         if k in ('MemAvailable', 'SwapTotal', 'SwapFree')}
    m['swap'] = m['SwapTotal']-m['SwapFree']
    return m


def process_start_ticks(pid):
    return int((Path('/proc')/str(pid)/'stat').read_text().rsplit(') ', 1)[1].split()[19])


def swap_growth_limit_mib():
    """R-SPARK0PERF addendum; all other smoke/qualification runs retain 64."""
    root = Path.cwd().resolve()
    probe = (socket.gethostname() == 'host-0'
             and root.parent == Path.home()/'fleet_smoke'
             and root.name.startswith('sparkperf5-')
             and os.environ.get('SPARK_SLOT_GRANTED') == '1')
    return 512 if probe else 64


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout-seconds', type=int, default=2400)
    parser.add_argument('--admission-gib', type=int, choices=(100, 105, 110), default=110)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.timeout_seconds < 1: parser.error('positive timeout required')
    if os.environ.get('SPARK_SLOT_GRANTED') != '1': raise RuntimeError('granted slot required')
    if args.admission_gib != 110:
        root = Path.cwd().resolve()
        if not (socket.gethostname() == 'host-0' and root.parent == Path.home()/'fleet_smoke'
                and root.name.startswith('sparkperf5-')):
            raise RuntimeError('reduced admission is restricted to granted sparkperf5 probes on spark-0')
    reserve_gib = 10 if socket.gethostname() == 'host-0' else 8
    swap_limit_mib = swap_growth_limit_mib()
    initial = memory()
    if initial['MemAvailable'] < args.admission_gib*2**30: raise RuntimeError(f'{args.admission_gib} GiB admission reserve required')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True)
    if apps.strip(): raise RuntimeError('GPU compute client already present: '+apps)
    utilization = subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu',
                                           '--format=csv,noheader,nounits'], text=True)
    if utilization.strip() != '0': raise RuntimeError('idle GPU required: '+utilization)
    started = time.monotonic()
    child = subprocess.Popen(args.command, start_new_session=True)
    reason, last = None, 0
    minimum_available, maximum_swap_growth = initial['MemAvailable'], 0
    def interrupted(signum, _frame):
        raise SystemExit(128+signum)
    try:
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        print(json.dumps(dict(event='external_guard_start', pid=child.pid, cwd=str(Path.cwd()),
                              child_start_ticks=process_start_ticks(child.pid),
                              swap_growth_limit_mib=swap_limit_mib,
                              physical_reserve_gib=reserve_gib, **initial)), flush=True)
        while child.poll() is None:
            m = memory()
            elapsed = time.monotonic()-started
            growth = m['swap']-initial['swap']
            minimum_available = min(minimum_available, m['MemAvailable'])
            maximum_swap_growth = max(maximum_swap_growth, growth)
            if elapsed-last >= 5:
                print(json.dumps(dict(event='external_memory', elapsed=elapsed, swap_growth=growth, **m)), flush=True)
                last = elapsed
            if m['MemAvailable'] <= reserve_gib*2**30: reason = f'{reserve_gib} GiB physical reserve reached'
            if growth > swap_limit_mib*2**20: reason = f'swap growth exceeded {swap_limit_mib} MiB'
            if elapsed >= args.timeout_seconds: reason = 'run deadline'
            if reason: break
            time.sleep(.01)
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        print(json.dumps(dict(event='external_guard_end', reason=reason, exit_code=child.returncode,
                              elapsed=time.monotonic()-started, minimum_available=minimum_available,
                              maximum_swap_growth=maximum_swap_growth,
                              swap_growth_limit_mib=swap_limit_mib,
                              physical_reserve_gib=reserve_gib, **memory())), flush=True)
    raise SystemExit(child.returncode if not reason else 125)


if __name__ == '__main__': main()
