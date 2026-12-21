"""Raft timing of the three-voter control store the kit and the simulator start on one host.

The members were always started with a 50 ms heartbeat and a 500 ms election timeout. On a shared
host one late scheduling of the leader for half a second starts an election, and every commit,
lease renewal and linearizable read waits for it. The two values are now parameters of
`start_local_etcd` and of the kit's `etcd` command; the defaults are the old values.
"""
import inspect

from ops.launch.fine3 import local_env as TE


def test_defaults_are_the_old_values():
    sig = inspect.signature(TE.start_local_etcd)
    assert sig.parameters["heartbeat_interval_ms"].default == 50
    assert sig.parameters["election_timeout_ms"].default == 500


def test_member_command_line_carries_the_given_values(tmp_path, monkeypatch):
    seen = []

    class Stop(Exception):
        pass

    class Table:
        cancelled = False

        def add(self, *a, **k):
            pass

        def close(self, *a, **k):
            pass

    def capture(argv, **kw):
        seen.append(list(argv))
        raise Stop()

    (tmp_path / "etcd").write_text("")
    monkeypatch.setattr(TE, "_etcd_binary", lambda: tmp_path / "etcd")
    monkeypatch.setattr(TE, "spawn_logged", capture)
    for kw, want in (({}, ("50", "500")), ({"heartbeat_interval_ms": 100, "election_timeout_ms": 2500}, ("100", "2500"))):
        seen.clear()
        try:
            TE.start_local_etcd(tmp_path / f"etcd-{want[1]}", Table(), deadline_s=1.0, **kw)
        except Stop:
            pass
        argv = seen[0]
        assert argv[argv.index("--heartbeat-interval") + 1] == want[0]
        assert argv[argv.index("--election-timeout") + 1] == want[1]


def test_kit_etcd_command_has_the_two_flags_with_the_old_defaults():
    from ops.launch.fine3 import launch_common as LC

    src = inspect.getsource(LC)
    assert "p_etcd.add_argument('--heartbeat-interval', type=int, default=50" in src
    assert "p_etcd.add_argument('--election-timeout', type=int, default=500" in src
    assert "election_timeout_ms=int(args.election_timeout)" in inspect.getsource(LC._cmd_etcd)
