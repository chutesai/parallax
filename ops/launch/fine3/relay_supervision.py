"""Each relay of a host supervised on its own (RELAY_DEATH.md).

The relay launcher used to end every relay of the host when one of them exited. With ``relays
--supervise`` the launcher hands its children to ``RelaySupervisor``: a relay that exits is started
again, alone, after a backoff; the other relays are never signalled; a relay that is up but does not
serve yet prints one progress line every few seconds until its ports are open.

When no relay of the host is running and the committed head has gone stale meanwhile (every relay away
for longer than the run's staleness bound), no relay can publish the next head by itself. The launcher
then asks ``before_start`` to issue the root-signed, single-use re-entry record the operator procedure
issues (``mesh/control/blackout_resume.py``) before it starts the first relay; see ``resume_if_stale``.

The class starts and watches processes and nothing else. It holds no key and plays no relay.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable


def process_table() -> dict[int, tuple[int, int]]:
    """pid -> (parent pid, start time in clock ticks), from Linux ``/proc``; empty elsewhere."""
    out: dict[int, tuple[int, int]] = {}
    proc = Path('/proc')
    if not proc.is_dir():
        return out
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        # pid (comm) state ppid ... starttime is field 22; comm may hold spaces and parentheses.
        fields = stat.rsplit(')', 1)[-1].split()
        if len(fields) > 19 and fields[1].isdigit() and fields[19].isdigit():
            out[int(entry.name)] = (int(fields[1]), int(fields[19]))
    return out


def descendants(root: int, table: dict[int, tuple[int, int]] | None = None) -> list[tuple[int, int]]:
    """(pid, start time) of every living descendant of ``root``.

    A relay starts its sidecar in a session of its own, and the sidecar its schema worker. When the
    relay itself is killed they survive and keep its discovery port, which would stop the next start
    of this relay. The supervisor notes them while the relay lives and ends exactly those afterwards
    (same pid AND same start time: a reused pid is never signalled).
    """
    table = process_table() if table is None else table
    kids: dict[int, list[int]] = {}
    for pid, (ppid, _start) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out, stack = [], [int(root)]
    while stack:
        for pid in kids.get(stack.pop(), ()):
            out.append((pid, table[pid][1]))
            stack.append(pid)
    return sorted(out)


def tree_pids(root: int) -> set[int]:
    """``root`` and every living descendant of it (Linux ``/proc``; elsewhere ``ps``)."""
    table = process_table()
    if table:
        return {int(root)} | {pid for pid, _start in descendants(int(root), table)}
    try:
        text = subprocess.run(['ps', '-axo', 'pid=,ppid='], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return {int(root)}
    kids: dict[int, list[int]] = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) == 2 and f[0].isdigit() and f[1].isdigit():
            kids.setdefault(int(f[1]), []).append(int(f[0]))
    out, stack = {int(root)}, [int(root)]
    while stack:
        for pid in kids.get(stack.pop(), ()):
            if pid not in out:
                out.add(pid)
                stack.append(pid)
    return out


def _command_of(pid: int) -> str:
    try:
        raw = Path(f'/proc/{int(pid)}/cmdline').read_bytes()
        return raw.replace(b'\0', b' ').decode('utf-8', 'replace').strip()[:160]
    except OSError:
        pass
    try:
        return subprocess.run(['ps', '-o', 'command=', '-p', str(int(pid))], capture_output=True, text=True,
                              timeout=5).stdout.strip()[:160]
    except (OSError, subprocess.SubprocessError):
        return ''


def listeners(port: int) -> list[dict] | None:
    """The processes that hold a LISTENING TCP socket on ``port`` of this host, as the operating system
    says: ``[{'pid': int | None, 'command': str}]`` (``pid`` None: a socket whose process this user cannot
    see, a process of another user). ``[]``: no listening socket. ``None``: this host cannot tell (no
    ``/proc/net/tcp`` and no ``lsof``): the caller then knows only what a connection says."""
    port = int(port)
    if Path('/proc/net/tcp').is_file():
        inodes: dict[str, str] = {}
        for table in ('/proc/net/tcp', '/proc/net/tcp6'):
            try:
                lines = Path(table).read_text(encoding='ascii', errors='replace').splitlines()[1:]
            except OSError:
                continue
            for line in lines:
                f = line.split()
                # sl local_address rem_address st ... uid(7) timeout inode(9); st 0A is LISTEN
                if len(f) > 9 and f[3] == '0A' and int(f[1].rsplit(':', 1)[-1], 16) == port:
                    inodes[f[9]] = f[7]
        if not inodes:
            return []
        want = {f'socket:[{ino}]': ino for ino in inodes}
        out, seen = [], set()
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():
                continue
            try:
                fds = list((entry / 'fd').iterdir())
            except OSError:
                continue
            for fd in fds:
                try:
                    target = os.readlink(fd)
                except OSError:
                    continue
                if target in want:
                    seen.add(want[target])
                    out.append({'pid': int(entry.name), 'command': _command_of(int(entry.name))})
                    break
        for ino, uid in inodes.items():
            if ino not in seen:
                out.append({'pid': None, 'command': f'a process of uid {uid} that this user cannot see'})
        return out
    try:
        res = subprocess.run(['lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN', '-Fpc'], capture_output=True,
                             text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode not in (0, 1):      # 1: nothing matched
        return None
    out, pid = [], None
    for line in res.stdout.splitlines():
        if line.startswith('p') and line[1:].isdigit():
            pid = int(line[1:])
            out.append({'pid': pid, 'command': ''})
        elif line.startswith('c') and out and pid is not None and not out[-1]['command']:
            out[-1]['command'] = _command_of(pid) or line[1:]
    return out


def port_holder(host: str, port: int, tree: set[int] | None) -> tuple[str, str]:
    """Who answers on ``host:port``, for a relay whose processes are ``tree`` (the relay process and its
    descendants; None: no such relay is known).

    ``('closed', why)``: nothing accepts a connection. ``('own', '')``: every listening socket on the port
    belongs to the relay's own processes. ``('other', why)``: something accepts connections there and it is
    NOT this relay; ``why`` names the process. ``('unknown', '')``: a connection is accepted and this host
    cannot say whose socket it is (``listeners`` returned None): the caller knows what it knew before."""
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            pass
    except OSError as exc:
        return 'closed', f'{host}:{port} does not accept connections ({type(exc).__name__})'
    found = listeners(int(port))
    if found is None:
        return 'unknown', ''
    if found and tree and all(row['pid'] in tree for row in found):
        return 'own', ''
    if tree and any(row['pid'] is None for row in found) and Path('/proc').is_dir():
        # A socket whose process cannot be seen: if this user cannot read the descriptors of the relay's
        # own processes either (a hardened host), it may be the relay's: this host cannot tell.
        for pid in tree:
            try:
                os.listdir(f'/proc/{int(pid)}/fd')
            except FileNotFoundError:
                continue
            except OSError:
                return 'unknown', ''
    foreign = [row for row in found if not tree or row['pid'] not in tree]
    if not foreign:
        # A connection was accepted and no listening socket shows: a listener that ended just now, or one in
        # a network namespace this process does not see. Not this relay's answer either way.
        return 'other', f'{host}:{port} accepts connections and no listening socket of this relay holds it'
    names = '; '.join(f'pid={row["pid"]} command={row["command"]!r}' for row in foreign[:3])
    return 'other', f'{host}:{port} is held by another process, not by this relay: {names}'


def process_birth(pid: int) -> str:
    """The kernel start identity of ``pid``, exactly as the relay writes it beside its sidecar's pid
    (``mesh.runtime.backbone.dyn_relay.sidecar._process_birth``; kept equal by a test)."""
    if sys.platform.startswith('linux'):
        return Path(f'/proc/{int(pid)}/stat').read_text().rsplit(') ', 1)[1].split()[19]
    if sys.platform == 'darwin':
        import ctypes
        buf = ctypes.create_string_buffer(136)
        if ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True).proc_pidinfo(int(pid), 3, 0, buf, len(buf)) != len(buf):
            raise OSError('process start identity unavailable')
        return buf.raw[120:136].hex()
    raise OSError('process start identity unavailable on this platform')


def relay_ports_holder(host: str, ports, tree: set[int] | None) -> tuple[str, str]:
    """``port_holder`` over all of a relay's ports: ``'own'`` only when every port is the relay's own;
    ``'closed'`` when one does not answer; ``'other'`` (with the first such port named) when one is answered
    by another process; ``'unknown'`` when this host cannot tell for a port and no port is another's."""
    states = [port_holder(host, int(p), tree) for p in ports]
    for want in ('other', 'closed', 'unknown'):
        for state, why in states:
            if state == want:
                return state, why
    return 'own', ''


def relay_tree_from_volume(volume: Path) -> set[int] | None:
    """The processes of the relay that serves from ``volume`` now, found through the relay's own record of
    its sidecar (``sidecar.pid`` under the volume: the pid and the kernel start identity the relay wrote when
    it started it). The relay is that sidecar's parent. None: no such record, the recorded process is gone,
    or its start identity differs (a reused pid)."""
    for path in sorted(Path(volume).rglob('sidecar.pid')):
        try:
            saved = json.loads(path.read_text(encoding='utf-8'))
            pid, birth = int(saved['pid']), saved.get('birth')
            os.kill(pid, 0)
            if birth is None or process_birth(pid) != birth:
                continue
            ppid = int(subprocess.run(['ps', '-o', 'ppid=', '-p', str(pid)], capture_output=True, text=True,
                                      timeout=5).stdout.strip() or 0)
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError):
            continue
        if ppid > 1:
            return tree_pids(ppid)
        # The relay process itself is gone and its sidecar lives on (a killed relay): that is not a
        # serving relay; its sidecar alone holds the discovery port.
        return {pid}
    return None


def end_leftovers(noted: list[tuple[int, int]], *, grace_s: float = 5.0, table=process_table,
                  kill=os.kill, sleep=time.sleep, clock=time.monotonic) -> list[int]:
    """SIGTERM, then SIGKILL after ``grace_s``, those noted children of a dead relay that still live."""
    def living() -> list[int]:
        now = table()
        return [pid for pid, start in noted if pid in now and now[pid][1] == start and pid != os.getpid()]
    left = living()
    for pid in left:
        try:
            kill(pid, signal.SIGTERM)
        except OSError:
            pass
    end = clock() + grace_s
    while left and clock() < end and living():
        sleep(0.1)
    for pid in living():
        try:
            kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return left


class RelaySupervisor:
    """One entry per relay index; ``poll()`` is called from the launcher's loop.

    ``spawn(index)`` starts that relay and returns its ``Popen``. ``probe(index)`` is true when the
    relay's ports accept a connection. ``holder(index, pid)`` (optional) says WHO answers there: READY and
    ALREADY_SERVING then come only from the relay's own processes, and another process on a relay's port is
    named in a PORT_TAKEN line, never taken for the relay. ``before_start(index, none_running)`` runs before every start
    made by the supervisor (never for a process handed over by ``adopt``); ``none_running`` is true
    when no relay of this supervisor is alive at that moment. ``status(index)`` is a short text for
    the progress line (the last line of the relay's log). ``children(pid)`` lists a relay's living
    descendants (noted every ``children_every_s``); ``end_leftovers(noted)`` ends them after its exit.
    ``none_serving(for_s)`` is called every ``none_serving_every_s`` while every relay is up, none
    serves, and the youngest has been up for ``none_serving_after_s``: relays that came back together
    after the head went stale wait for each other for ever unless someone issues the re-entry record.
    ``stale_while_serving()`` is called every ``stale_every_s`` while EVERY relay is up and its ports
    answer: the committed head can go stale under relays that never stopped (the control store without
    a quorum for longer than the staleness bound), and their open ports say nothing about it.

    A relay whose ports already answer when the supervisor is about to start it for the first time is
    one that an earlier launcher left running (the launcher itself was killed; its relays are sessions
    of their own and live on). It is not started a second time: the supervisor watches its ports and
    starts a relay of its own only when they have stopped answering for ``adopted_gone_s``.
    """

    def __init__(self, *, spawn: Callable, probe: Callable, holder: Callable | None = None,
                 before_start: Callable | None = None,
                 children: Callable | None = None, end_leftovers: Callable | None = None,
                 status: Callable | None = None, children_every_s: float = 3.0,
                 read_bytes: Callable | None = None,
                 none_serving: Callable | None = None, none_serving_after_s: float = 45.0,
                 none_serving_every_s: float = 30.0, adopted_gone_s: float = 5.0,
                 stale_while_serving: Callable | None = None, stale_every_s: float = 30.0,
                 clock: Callable = time.monotonic, log: Callable = print,
                 backoff_s: float = 1.0, backoff_max_s: float = 30.0, stable_s: float = 120.0,
                 progress_every_s: float = 10.0, slow_s: float = 60.0):
        self._spawn, self._probe, self._before_start = spawn, probe, before_start
        # ``holder(index, pid)`` -> ``(state, why)``: who answers on the relay's ports. ``pid``: the relay
        # process this supervisor started, or None for a relay it did not start. ``'own'``: that relay
        # itself; ``'closed'``: a port does not answer; ``'other'``: something that is NOT the relay answers
        # (``why`` names it). Without ``holder`` an open port is all that is known (``probe``), as before.
        self._holder = holder
        self.taken_every_s = 10.0
        self._children, self._end_leftovers, self._status = children, end_leftovers, status
        self.children_every_s = float(children_every_s)
        self._none_serving = none_serving
        self._read_bytes = read_bytes
        self.none_serving_after_s, self.none_serving_every_s = float(none_serving_after_s), float(none_serving_every_s)
        self._none_serving_at = None
        self._stale_while_serving, self.stale_every_s, self._stale_at = stale_while_serving, float(stale_every_s), None
        self.adopted_gone_s = float(adopted_gone_s)
        self._clock, self._log = clock, log
        self.backoff_s, self.backoff_max_s, self.stable_s = float(backoff_s), float(backoff_max_s), float(stable_s)
        self.progress_every_s, self.slow_s = float(progress_every_s), float(slow_s)
        self.relays: dict[int, dict] = {}
        self.all_ready_announced = False

    def _serving(self, index: int, pid, word: str) -> bool:
        """Whether relay ``index`` answers on its own ports. An answer of another process is never the
        relay's: it is named in a PORT_TAKEN line (once every ``taken_every_s``), and this returns False."""
        if self._holder is None:
            return bool(self._probe(index))
        state, why = self._holder(index, pid)
        if state == 'own':
            return True
        if state == 'unknown':          # this host cannot say whose socket it is: what was known before
            return bool(self._probe(index))
        if state == 'other':
            ent, now = self.relays[index], self._clock()
            if ent.get('taken_at') is None or now - ent['taken_at'] >= self.taken_every_s:
                ent['taken_at'] = now
                self._log(f'[relays] relay-{index} PORT_TAKEN {why}; {word}')
        return False

    def _entry(self, index: int) -> dict:
        return self.relays.setdefault(int(index), dict(
            proc=None, pid=None, started_at=None, ready=False, ready_at=None, restarts=0,
            backoff=self.backoff_s, next_start_at=None, last_progress=None, noted=[], noted_at=None,
            foreign=False, foreign_gone_since=None))

    def adopt(self, index: int, proc) -> None:
        """A relay the launcher has just started itself."""
        ent = self._entry(index)
        now = self._clock()
        ent.update(proc=proc, pid=proc.pid, started_at=now, ready=False, last_progress=now, noted=[], noted_at=None)

    def schedule(self, index: int, delay_s: float = 0.0) -> None:
        """A relay the supervisor is to start itself (with ``before_start``)."""
        ent = self._entry(index)
        ent.update(proc=None, next_start_at=self._clock() + float(delay_s))

    def procs(self) -> list:
        return [ent['proc'] for ent in self.relays.values() if ent['proc'] is not None]

    def restart_all(self, reason: str, *, kill: bool = False) -> list[int]:
        """End every relay this supervisor started (SIGTERM, the relay's own clean stop; SIGKILL with
        ``kill``): their exits are then handled as any exit, so each is started again through
        ``before_start``, the first of them with ``none_running`` true. A relay left running by an
        earlier launcher is not this supervisor's to end. Returns the indexes that were signalled."""
        ended = []
        for index in sorted(self.relays):
            ent = self.relays[index]
            proc = ent['proc']
            if ent['foreign'] or proc is None or proc.poll() is not None:
                continue
            try:
                proc.kill() if kill else proc.terminate()
                ended.append(index)
            except OSError:
                pass
        self._log(f'[relays] RESTART_ALL {"SIGKILL" if kill else "SIGTERM"} relays={ended} reason={reason}')
        return ended

    def youngest_start_s(self) -> float | None:
        """Seconds since the most recent start of a relay by this supervisor; ``None`` when it started none."""
        now = self._clock()
        ages = [now - e['started_at'] for e in self.relays.values() if e['started_at'] is not None and not e['foreign']]
        return min(ages) if ages else None

    def none_running(self) -> bool:
        return not any(ent['foreign'] or (ent['proc'] is not None and ent['proc'].poll() is None)
                       for ent in self.relays.values())

    def all_ready(self) -> bool:
        return bool(self.relays) and all(ent['ready'] for ent in self.relays.values())

    def poll(self) -> None:
        now = self._clock()
        # First every exit, so that a start below sees whether any relay is still running.
        for index in sorted(self.relays):
            ent = self.relays[index]
            proc = ent['proc']
            if proc is None:
                continue
            if proc.poll() is None:
                if self._children is not None and (ent['noted_at'] is None
                                                   or now - ent['noted_at'] >= self.children_every_s):
                    ent['noted_at'] = now
                    try:
                        ent['noted'] = list(self._children(ent['pid']))
                    except Exception:
                        pass
                continue
            ran = now - (ent['started_at'] if ent['started_at'] is not None else now)
            if ran >= self.stable_s:
                ent['backoff'] = self.backoff_s
            delay = ent['backoff']
            ent['backoff'] = min(self.backoff_max_s, ent['backoff'] * 2.0)
            others = [i for i in sorted(self.relays) if i != index and self.relays[i]['proc'] is not None
                      and self.relays[i]['proc'].poll() is None]
            self._log(f'[relays] relay-{index} EXITED code={proc.returncode} pid={ent["pid"]} ran_s={ran:.0f} '
                      f'restart_in_s={delay:.0f} others_running={others} (not touched)')
            if self._end_leftovers is not None and ent['noted']:
                try:
                    left = self._end_leftovers(ent['noted'])
                    if left:
                        self._log(f'[relays] relay-{index} ended {len(left)} leftover children of pid {ent["pid"]}')
                except Exception as exc:  # the restart goes on; a held port shows in the progress line
                    self._log(f'[relays] relay-{index} leftover cleanup failed: {type(exc).__name__}: {exc}')
            ent.update(proc=None, ready=False, ready_at=None, next_start_at=now + delay)
        for index in sorted(self.relays):
            ent = self.relays[index]
            if ent['foreign']:
                # Left running by an earlier launcher: only its ports can be watched.
                if self._serving(index, None, 'the relay left running by an earlier launcher no longer '
                                              'holds its port'):
                    ent['foreign_gone_since'] = None
                elif ent['foreign_gone_since'] is None:
                    ent['foreign_gone_since'] = now
                elif now - ent['foreign_gone_since'] >= self.adopted_gone_s:
                    self._log(f'[relays] relay-{index} LEFT_RUNNING_RELAY_GONE ports closed for_s='
                              f'{now - ent["foreign_gone_since"]:.0f}; starting it')
                    ent.update(foreign=False, foreign_gone_since=None, ready=False, ready_at=None, next_start_at=now)
                continue
            if ent['proc'] is None:
                if ent['next_start_at'] is None or now < ent['next_start_at']:
                    continue
                if ent['restarts'] == 0 and self._serving(
                        index, None, 'that is NOT this relay left running by an earlier launcher: the relay is '
                                     'started, and it cannot serve until the port is free'):
                    ent.update(foreign=True, foreign_gone_since=None, ready=True, ready_at=now, next_start_at=None)
                    self._log(f'[relays] relay-{index} ALREADY_SERVING left running by an earlier launcher; '
                              f'not started again, its ports are watched')
                    continue
                try:
                    if self._before_start is not None:
                        self._before_start(index, self.none_running())
                    proc = self._spawn(index)
                except Exception as exc:
                    delay = ent['backoff']
                    ent['backoff'] = min(self.backoff_max_s, ent['backoff'] * 2.0)
                    ent['next_start_at'] = now + delay
                    self._log(f'[relays] relay-{index} START_FAILED {type(exc).__name__}: {exc} retry_in_s={delay:.0f}')
                    continue
                ent['restarts'] += 1
                ent.update(proc=proc, pid=proc.pid, started_at=now, ready=False, ready_at=None,
                           next_start_at=None, last_progress=now, noted=[], noted_at=None)
                self._log(f'[relays] relay-{index} STARTED pid={proc.pid} starts_by_supervisor={ent["restarts"]}')
                continue
            if ent['ready']:
                continue
            waited = now - ent['started_at']
            if self._serving(index, ent['pid'], f'relay-{index} pid={ent["pid"]} is NOT ready: free the port '
                                                 f'(the relay is started again until it can bind it)'):
                ent.update(ready=True, ready_at=now)
                self._log(f'[relays] relay-{index} READY after_s={waited:.1f} pid={ent["pid"]} '
                          f'starts_by_supervisor={ent["restarts"]}')
                continue
            if now - ent['last_progress'] >= self.progress_every_s:
                ent['last_progress'] = now
                text = ''
                if self._status is not None:
                    try:
                        text = str(self._status(index) or '')[:200]
                    except Exception:
                        text = ''
                word = 'CATCHING_UP'
                if waited >= self.slow_s:
                    word = 'CATCHING_UP_SLOW'
                read = ''
                if self._read_bytes is not None:
                    # A starting relay is silent while it reads its blobs; the bytes show it works.
                    try:
                        read = f' read_gb={self._read_bytes(ent["pid"]) / 1e9:.1f}'
                    except Exception:
                        read = ''
                self._log(f'[relays] relay-{index} {word} for_s={waited:.0f} pid={ent["pid"]}{read} last_log={text!r}')
        if not self.all_ready_announced and self.all_ready():
            self.all_ready_announced = True
        if self._none_serving is not None and self.relays:
            ents = list(self.relays.values())
            if (all(e['proc'] is not None and e['proc'].poll() is None and not e['foreign'] for e in ents)
                    and not any(e['ready'] for e in ents)):
                youngest = min(now - e['started_at'] for e in ents)
                if youngest >= self.none_serving_after_s and (
                        self._none_serving_at is None or now - self._none_serving_at >= self.none_serving_every_s):
                    self._none_serving_at = now
                    try:
                        self._none_serving(youngest)
                    except Exception as exc:
                        self._log(f'[relays] none-serving hook failed: {type(exc).__name__}: {exc}')
        if self._stale_while_serving is not None and self.relays:
            if all(e['ready'] and (e['foreign'] or (e['proc'] is not None and e['proc'].poll() is None))
                   for e in self.relays.values()):
                if self._stale_at is None:
                    self._stale_at = now  # the first look comes one period after every relay serves
                elif now - self._stale_at >= self.stale_every_s:
                    self._stale_at = now
                    try:
                        self._stale_while_serving()
                    except Exception as exc:
                        self._log(f'[relays] stale-head hook failed: {type(exc).__name__}: {exc}')
            else:
                self._stale_at = None


class StaleHeadWatch:
    """What ``relays --supervise --auto-resume`` does about a head that has gone stale under relays
    that are up and whose ports answer (the control store without a quorum for longer than the
    staleness bound; seen on real hardware: every relay then refuses with HEAD_STALE for ever).

    ``look()`` is the supervisor's ``stale_while_serving`` hook. ``resume()`` is the re-entry step: it
    returns a record when the committed head is stale and ``None`` when it is fresh. Relays that are
    already running were seen NOT to use such a record, so it is only the test of staleness here:
    when the head is still stale ``restart_after_s`` after it was first seen stale, every relay is ended
    (``restart(kill)``) and starts again through the path that re-enters.

    At most one such restart per ``restart_gap_s``: relays that are restarted a second time before
    their sidecars have accepted a head that carries the peer records of the first restart were seen
    to exit at every start afterwards (an unpublished measurement). Inside
    the gap the watch goes on asking the step (a record is issued while the head is stale, and
    running relays sometimes do use it) and logs; it restarts nothing. A relay that is still there
    after a restart of this watch is killed by the next one.
    """

    def __init__(self, *, resume: Callable, restart: Callable, restart_after_s: float = 60.0,
                 restart_gap_s: float = 600.0, youngest_start_s: Callable | None = None,
                 clock: Callable = time.monotonic, log: Callable = print):
        self._resume, self._restart = resume, restart
        self._youngest_start_s = youngest_start_s
        self.restart_after_s, self.restart_gap_s = float(restart_after_s), float(restart_gap_s)
        self._clock, self._log = clock, log
        self.stale_since = None
        self.restarts = 0
        self.last_restart = None
        self._held_logged = False

    def look(self) -> None:
        now = self._clock()
        out = self._resume()
        if out is None:
            if self.stale_since is not None:
                self._log('[relays] STALE_HEAD_CLEARED the head is fresh again')
            self.stale_since, self._held_logged = None, False
            return
        if self.stale_since is None:
            self.stale_since = now
            self._log(f'[relays] STALE_HEAD_UNDER_SERVING_RELAYS seen; relays are ended if it is still '
                      f'stale in {self.restart_after_s:.0f} s')
            return
        if now - self.stale_since < self.restart_after_s:
            return
        # The gap counts from the watch's own restart and from ANY start of a relay (the launcher's
        # first start, a relay the supervisor started again after a crash): the second restart that
        # must not come soon is a second one of any kind.
        since = None if self.last_restart is None else now - self.last_restart
        young = self._youngest_start_s() if self._youngest_start_s is not None else None
        if young is not None and (since is None or young < since):
            since = young
        if since is not None and since < self.restart_gap_s:
            if not self._held_logged:
                self._held_logged = True
                self._log(f'[relays] STALE_HEAD_STILL_THERE a relay was started {since:.0f} s ago; '
                          f'no restart before {self.restart_gap_s:.0f} s (an operator is needed if this stays)')
            return
        self._restart(self.restarts > 0)
        self.restarts += 1
        self.last_restart = now
        self.stale_since, self._held_logged = now, False


def process_read_bytes(pid: int) -> int:
    """Bytes the process has read so far (``rchar`` of Linux ``/proc/<pid>/io``)."""
    for line in Path(f'/proc/{int(pid)}/io').read_text(encoding='utf-8').splitlines():
        if line.startswith('rchar:'):
            return int(line.split()[1])
    raise OSError('no rchar')


def log_tail_line(path: Path, *, max_bytes: int = 4096) -> str:
    """The last non-empty line of a log file, for the progress line."""
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes))
            lines = [ln for ln in fh.read().decode('utf-8', 'replace').splitlines() if ln.strip()]
    except OSError:
        return ''
    return lines[-1].strip() if lines else ''


def resume_if_stale(*, work: Path, run_dir: Path, endpoints: list[str], log: Callable = print,
                    now_ms: int | None = None, ttl_ms: int = 600_000, refresh_volumes: bool = True) -> dict | None:
    """Issue the re-entry record when the committed head is stale; ``None`` when it is fresh.

    Called when no relay of this host is running (``refresh_volumes``: the relays' expired peer
    records are re-signed in their volumes, as the operator procedure does with the relays stopped),
    or when every relay is up and none serves (``refresh_volumes=False``: the volumes belong to the
    running relays and are not touched). It is the operator's
    ``authorize-blackout-resume`` done by the launcher that holds the run's root seed on the control
    host: the record names the exact committed head, is single-use and expires (``ttl_ms``); a relay
    still checks everything ``verify_blackout_reentry`` checks. Nothing is issued while the head is
    within the staleness bound (the library refuses, and that refusal is the answer ``None``).
    """
    from mesh.control import blackout_resume as br
    from mesh.control.client import EtcdControlStore
    from mesh.wire.status import DynError, DynStatus as D

    seed_path = Path(work) / 'keys' / 'root.seed'
    if not seed_path.is_file():
        log(f'[relays] RESUME_SKIPPED no root seed at {seed_path}')
        return None
    store = EtcdControlStore(list(endpoints))
    try:
        try:
            out = br.authorize_blackout_reentry(
                store, run_dir=Path(run_dir), root_seed=seed_path.read_bytes(), now_ms=now_ms,
                ttl_ms=int(ttl_ms), volumes_dir=(Path(work) / 'volumes') if refresh_volumes else None)
        except DynError as exc:
            if exc.status == D.REFUSED_STATE:
                # Nothing to re-enter: the head is fresh, or the run has no head yet (its first start).
                if 'not stale' not in str(exc):
                    log(f'[relays] RESUME_NOT_NEEDED {exc}')
                return None
            log(f'[relays] RESUME_REFUSED {exc.status.name}: {exc}')
            raise
    finally:
        store.close()
    log(f'[relays] RESUME_AUTHORIZED head_seq={out["durable_head_seq"]} head_age_s={out["head_age_s"]} '
        f'ttl_s={out["granted_ttl_s"]} refreshed_peers={len(out["refreshed_peers"])} '
        f'bootstrap_refreshed={out["bootstrap_refreshed"]}')
    return out
