"""Simulator fixture: which trusted process sits in which region, and the delay on every link between sites.

Nothing here is a sealed run parameter and nothing here is read by a trusted process of a real run. The
simulator launcher (mesh/sim/cluster.py) builds a ``WanPlan`` only when asked with ``--wan-regions``;
without it no object exists and every path is as before.

Sites. Four trusted hosts ``h0..h3``, each in one region; one site per simulated learner worker process
(``w000``...: the learners of one worker process share one access link); one site ``edge`` for the
learners' shared sidecar. Processes on the same site talk directly, as on one machine. A process on site
A reaches an endpoint on site B through a delay proxy listener that belongs to the pair (A, that endpoint):
its connect() is sent there by the preloaded library (wan_connect.c) and the proxy (delay_proxy.py) carries
the bytes with the one-way delay of the pair in each direction. Control store voters are a Go program that
does not call the C library's connect: each voter runs in its own mount namespace (no root: a user
namespace) with its own hosts file, its peers are named ``v<i>.wan``, and the name of a peer on another
site resolves to that voter's site address, where the proxy listens on the peer's port.

ASSUMPTIONS (not measured here):
  * round trip times between regions, ms: Relay_a-Relay_d 90, Relay_a-Hong Kong 50, Relay_a-Relay_c 230,
    Relay_d-Relay_c 160, Relay_d-Hong Kong 140, Relay_c-Hong Kong 190; symmetric, half each way;
    jitter 2 ms per chunk on trusted links;
  * a learner worker's round trip to EVERY trusted endpoint is one value drawn once per worker process,
    uniform in 30 to 150 ms (seeded), jitter 10 ms: the distance of a learner to a relay in another
    region than its own is therefore understated;
  * no loss, no bandwidth limit, no reordering.

Spec (``--wan-regions``), items separated by ``;``:
    voters=relay_a,hongkong,relay_d      one region per control store voter (3 or 5 voters); default: the
                                      regions of h0, h1, h2
    hosts=relay_a,hongkong,relay_d,relay_c   region of h0..h3 (default as shown)
    learner_rtt_ms=30-150   edge_rtt_ms=90   jitter_ms=2   learner_jitter_ms=10
    scale=1.0               multiplies every delay (0 = proxies in the path, no delay: the control run)
    relay_hosts=stripe      stripe: relay i (with its home) on host i mod 4; block: the first quarter of the relays
                            on h0, the next on h1, ...: the relays that carry the control services (the first 3,
                            or 5 with five voters) are then together on h0 (and h1); control0: relays 0, 1, 2 on
                            h0 and the others spread so that every host has the same number of relays and of homes
    home_load=10            busy processes per host standing in for a home's merge and publish at launch shape
    owner_load=5            (and an owner slot's fold): host_load.py, scaled by the host's share of 32 cpus when
                            host core sets are given (0, the default: none)
    leader=0                after the voters are ready, hand the control store's leadership to this voter once
                            (absent: whichever voter won the first election keeps it)
    rtt=relay_a-relay_d:90,... overrides single pairs
    learner_loss_pct=0      loss on every learner worker's links, modelled as stalls (delay_proxy.py has the model)
    capped_share=0          this share of the learner workers (drawn per worker, seeded) has a home uplink:
    capped_up_kbps=20000    one rate limit per direction shared by ALL the worker's links (its 16 or 32 simulated
    capped_down_kbps=100000 learners share it: harsher than one limit per learner), and
    capped_loss_pct=2       this loss
    trace=w000,w001         the proxies of these sites write every opened connection and every big request-response
                            turn to wan/trace_<site>.jsonl ("all": every learner worker site)
    learner_places=0        1: every learner worker is put in a place (drawn per worker, seeded): one of the four
                            host regions or sao paulo, johannesburg, mumbai, sydney; its round trip to a trusted
                            host is the place's round trip to that host's region (ASSUMED table LEARNER_PLACES;
                            the region table for the four) plus an access round trip drawn from learner_rtt_ms.
                            A learner is then NEAR some relays and FAR from others. 0: one round trip to every
                            trusted endpoint, as before.
``default`` or an empty item list means all defaults.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
REGIONS = ("relay_a", "hongkong", "relay_d", "relay_c")
DEFAULT_RTT_MS = {
    frozenset(("relay_a", "relay_d")): 90.0, frozenset(("relay_a", "hongkong")): 50.0,
    frozenset(("relay_a", "relay_c")): 230.0, frozenset(("relay_d", "relay_c")): 160.0,
    frozenset(("relay_d", "hongkong")): 140.0, frozenset(("relay_c", "hongkong")): 190.0,
}
# ASSUMED round trips (ms) from places without a trusted host to the four regions; not measured.
LEARNER_PLACES: dict[str, dict[str, float]] = {
    "saopaulo": {"relay_d": 180.0, "relay_c": 230.0, "relay_a": 270.0, "hongkong": 310.0},
    "johannesburg": {"relay_c": 180.0, "hongkong": 280.0, "relay_d": 290.0, "relay_a": 350.0},
    "mumbai": {"hongkong": 90.0, "relay_a": 120.0, "relay_c": 150.0, "relay_d": 220.0},
    "sydney": {"relay_a": 110.0, "hongkong": 130.0, "relay_d": 140.0, "relay_c": 300.0},
}
LISTEN_PORT_BASE = 61000      # above the kernel's ephemeral range and the simulator's own port range
REAL_HOST = "127.0.0.1"


def parse_spec(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {"hosts": list(REGIONS), "voters": None, "learner_rtt_ms": (30.0, 150.0), "edge_rtt_ms": 90.0,
                           "jitter_ms": 2.0, "learner_jitter_ms": 10.0, "scale": 1.0, "rtt": dict(DEFAULT_RTT_MS),
                           "relay_hosts": "stripe", "leader": None, "home_load": 0, "owner_load": 0,
                           "learner_loss_pct": 0.0, "capped_share": 0.0, "capped_up_kbps": 20000.0,
                           "capped_down_kbps": 100000.0, "capped_loss_pct": 2.0, "learner_places": 0, "trace": []}
    for item in [x.strip() for x in str(text or "").split(";") if x.strip()]:
        if item == "default":
            continue
        key, sep, val = item.partition("=")
        if not sep:
            raise ValueError(f"wan regions: bad item {item!r}")
        key = key.strip()
        if key in ("hosts", "voters"):
            names = [v.strip() for v in val.split(",") if v.strip()]
            for n in names:
                if n not in REGIONS:
                    raise ValueError(f"wan regions: unknown region {n!r} (known: {REGIONS})")
            out[key] = names
        elif key == "learner_rtt_ms":
            lo, _, hi = val.partition("-")
            out[key] = (float(lo), float(hi or lo))
        elif key in ("edge_rtt_ms", "jitter_ms", "learner_jitter_ms", "scale", "learner_loss_pct", "capped_share",
                     "capped_up_kbps", "capped_down_kbps", "capped_loss_pct"):
            out[key] = float(val)
        elif key == "learner_places":
            out[key] = int(val)
        elif key == "trace":
            out[key] = [v.strip() for v in val.split(",") if v.strip()]
        elif key == "relay_hosts":
            if val.strip() not in ("stripe", "block", "control0"):
                raise ValueError("wan regions: relay_hosts is stripe, block or control0")
            out[key] = val.strip()
        elif key in ("leader", "home_load", "owner_load"):
            out[key] = int(val)
        elif key == "rtt":
            for pair in [p for p in val.split(",") if p.strip()]:
                ab, _, ms = pair.partition(":")
                a, _, b = ab.partition("-")
                if a not in REGIONS or b not in REGIONS or a == b:
                    raise ValueError(f"wan regions: bad pair {pair!r}")
                out["rtt"][frozenset((a, b))] = float(ms)
        else:
            raise ValueError(f"wan regions: unknown key {key!r}")
    if len(out["hosts"]) != 4 or len(set(out["hosts"])) != 4:
        raise ValueError("wan regions: hosts must name four different regions")
    if out["voters"] is None:
        out["voters"] = list(out["hosts"][:3])
    if len(out["voters"]) not in (3, 5):
        raise ValueError("wan regions: 3 or 5 voters")
    if out["leader"] is not None and not 0 <= out["leader"] < len(out["voters"]):
        raise ValueError("wan regions: leader names no voter")
    if out["learner_rtt_ms"][0] < 0 or out["learner_rtt_ms"][1] < out["learner_rtt_ms"][0] or out["scale"] < 0:
        raise ValueError("wan regions: bad learner round trip range or scale")
    if not (0.0 <= out["capped_share"] <= 1.0 and 0.0 <= out["learner_loss_pct"] <= 50.0
            and 0.0 <= out["capped_loss_pct"] <= 50.0 and out["capped_up_kbps"] > 0 and out["capped_down_kbps"] > 0
            and out["learner_places"] in (0, 1)):
        raise ValueError("wan regions: bad loss, share, rate or places value")
    return out


def parse_cores(spec: str) -> list[int]:
    out: list[int] = []
    for part in [x for x in str(spec or "").split(",") if x.strip()]:
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def _control0(n_relays: int, n_hosts: int = 4) -> list[int]:
    """Relays 0, 1, 2 (the ones that carry the control services) on host 0; every later relay on the host
    that has the fewest so far, the other hosts first: 12 relays give 3 a host, 20 give 5, and the first 12
    (the ones with a trunk home) are 3 a host."""
    out, count = [], [0] * n_hosts
    for i in range(n_relays):
        h = 0 if i < 3 else min(range(n_hosts), key=lambda x: (count[x], x == 0, x))
        out.append(h)
        count[h] += 1
    return out


def host_index_of(label: str, role: str, n_hosts: int = 4, relay_hosts: str = "stripe", n_relays: int = 0) -> int | None:
    """The trusted host a simulator process label stands on (None: not a trusted host process).

    Relay i and home i (it dials relay i) are on host i mod 4 (stripe) or on host i * 4 // relays (block), so
    each host carries a quarter of the relays with their homes; owner i is on the host of the relay it dials
    (relay i mod relays); validator i and its term signer on host i mod 4; the admission gateway on host 0;
    the corpus origin on host 0 and replica i on host (1 + i) mod 4 (a distribution mirror each).
    """
    def _n(s: str) -> int:
        return int(s.rsplit("-", 1)[1])

    if role in ("relay", "trunk_home", "expert_owner"):
        i = _n(label)
        if role == "expert_owner" and n_relays:
            i = i % n_relays
        if relay_hosts == "block" and n_relays:
            return min(n_hosts - 1, i * n_hosts // n_relays)
        if relay_hosts == "control0" and n_relays:
            return _control0(n_relays, n_hosts)[i]
        return i % n_hosts
    if role == "validator_signer":
        return _n(label) % n_hosts
    if role == "term_signer":
        return _n(label) % n_hosts
    if role == "admission_gateway":
        return 0
    if role in ("host_load_home", "host_load_owner"):
        return _n(label)
    if role == "corpus":
        return 0
    if role == "corpus_replica":
        return (1 + _n(label)) % n_hosts
    return None


class WanPlan:
    def __init__(self, spec: str, work_dir: Path, *, seed: int = 1337, python_bin: str = "python3",
                 proxy_cores: Sequence[int] | None = None, host_cores: Sequence[Sequence[int]] | None = None,
                 role_pins: bool = False, n_relays: int = 0) -> None:
        self.spec_text = str(spec or "default")
        self.spec = parse_spec(self.spec_text)
        self.work = Path(work_dir) / "wan"
        self.work.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.python_bin = str(python_bin)
        self.proxy_cores = list(proxy_cores or ())
        self.host_cores = [list(c) for c in (host_cores or ())]
        if self.host_cores and len(self.host_cores) != 4:
            raise ValueError("wan host cores: four core sets, one per host")
        self.role_pins = bool(role_pins)
        self.n_relays = int(n_relays)
        self._pin_next: dict[int, int] = {}
        self.pins: dict[str, list[int]] = {}
        # one address block per run: two runs on one machine never share a listener address
        self.octet = 64 + int(hashlib.sha256(str(self.work).encode()).hexdigest()[:6], 16) % 180
        self.sites: list[str] = ["h0", "h1", "h2", "h3", "edge"]
        self.worker_rtt: dict[str, float] = {}
        self.worker_place: dict[str, str] = {}     # learner_places=1: site -> place
        self.worker_capped: dict[str, bool] = {}   # capped_share > 0: site -> has the home uplink
        self.dests: list[dict[str, Any]] = []      # {"port", "site", "name", "same_port"}
        self.proxies: dict[str, Any] = {}          # site -> tracked process (the simulator's record)
        self.gen = 0
        self.config_path = self.work / "links.json"
        self.lib_path = self.work / "libwanconnect.so"
        self.voter_sites = [f"h{self.spec['hosts'].index(r)}" for r in self.spec["voters"]]
        self._rng = random.Random(f"wan:{self.seed}")
        self._rng_capped = random.Random(f"wan-capped:{self.seed}")
        self._rng_place = random.Random(f"wan-place:{self.seed}")
        self.assignments: dict[str, str] = {}
        self._build_lib()
        self._write()

    # ---- geometry -------------------------------------------------------------------------------
    def site_ip(self, site: str) -> str:
        if site.startswith("h"):
            return f"127.{self.octet}.0.{int(site[1:]) + 1}"
        if site == "edge":
            return f"127.{self.octet}.0.10"
        k = int(site[1:])
        return f"127.{self.octet}.{1 + k // 200}.{1 + k % 200}"

    def region_of(self, site: str) -> str | None:
        return self.spec["hosts"][int(site[1:])] if site.startswith("h") else None

    def rtt_ms(self, a: str, b: str) -> float:
        """Round trip between two sites, ms (0 on one site; the learners' sidecar and the workers are one place)."""
        if a == b:
            return 0.0
        ra, rb = self.region_of(a), self.region_of(b)
        scale = float(self.spec["scale"])
        if ra is not None and rb is not None:
            return scale * float(self.spec["rtt"][frozenset((ra, rb))])
        if ra is None and rb is None:
            return 0.0
        other = a if ra is None else b
        if other == "edge":
            return scale * float(self.spec["edge_rtt_ms"])
        place = self.worker_place.get(other)
        if place is not None:
            region = ra if ra is not None else rb
            if place == region:
                far = 0.0
            elif place in LEARNER_PLACES:
                far = LEARNER_PLACES[place][region]
            else:
                far = float(self.spec["rtt"][frozenset((place, region))])
            return scale * (far + float(self.worker_rtt[other]))
        return scale * float(self.worker_rtt[other])

    def jitter_ms(self, a: str, b: str) -> float:
        if float(self.spec["scale"]) == 0.0:
            return 0.0
        both_hosts = a.startswith("h") and b.startswith("h")
        return float(self.spec["jitter_ms"] if both_hosts else self.spec["learner_jitter_ms"])

    def host_of(self, label: str, role: str) -> int | None:
        return host_index_of(label, role, 4, str(self.spec["relay_hosts"]), self.n_relays)

    def site_of(self, label: str, role: str) -> str | None:
        if role == "learner_worker":
            site = "w%03d" % int(label.rsplit("-", 1)[1]) if label.startswith("worker-") else "w%03d" % (900 + int(label.rsplit("-", 1)[1]))
            return site
        if role == "sidecar":
            return "edge"
        h = self.host_of(label, role)
        return None if h is None else f"h{h}"

    # ---- files ----------------------------------------------------------------------------------
    def _build_lib(self) -> None:
        if not hasattr(os, "sched_setaffinity"):
            return      # not Linux: the plan can be built and inspected, nothing can be preloaded
        subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-o", str(self.lib_path), str(HERE / "wan_connect.c"),
                        "-ldl", "-lpthread"], check=True, timeout=120)

    def listen_addr(self, site: str, dest_index: int) -> tuple[str, int]:
        d = self.dests[dest_index]
        return (self.site_ip(site), int(d["port"]) if d["same_port"] else LISTEN_PORT_BASE + dest_index)

    def links(self) -> list[dict[str, Any]]:
        out = []
        for site in self.sites:
            for i, d in enumerate(self.dests):
                if d["site"] == site or (site == "edge" and d["site"].startswith("w")):
                    continue
                if d.get("only_from") is not None and site not in d["only_from"]:
                    continue
                rtt = self.rtt_ms(site, d["site"])
                link = {"proxy": site, "name": f"{site}>{d['name']}", "listen": list(self.listen_addr(site, i)),
                        "upstream": [REAL_HOST, int(d["port"])], "fwd_ms": rtt / 2.0, "rev_ms": rtt / 2.0,
                        "jitter_ms": self.jitter_ms(site, d["site"]), "rtt_ms": rtt, "dest_site": d["site"]}
                if site.startswith("w") and float(self.spec["scale"]) > 0.0:
                    loss = float(self.spec["learner_loss_pct"])
                    if self.worker_capped.get(site):
                        loss = max(loss, float(self.spec["capped_loss_pct"]))
                        link.update(up_kbps=float(self.spec["capped_up_kbps"]),
                                    down_kbps=float(self.spec["capped_down_kbps"]), bucket=site)
                    if loss > 0.0:
                        link["loss_pct"] = loss
                out.append(link)
        return out

    def _write(self) -> None:
        self.gen += 1
        links = self.links()
        doc = {"gen": self.gen, "links": links}
        tmp = self.config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        os.replace(tmp, self.config_path)
        for site in self.sites:
            lines = []
            for i, d in enumerate(self.dests):
                if d["site"] == site or d["same_port"] or (d.get("only_from") is not None and site not in d["only_from"]):
                    continue    # same_port destinations are reached by name (the voters' hosts files), not by the library
                ip, port = self.listen_addr(site, i)
                lines.append(f"{REAL_HOST} {int(d['port'])} {ip} {port}\n")
            mp = self.work / f"map_{site}.txt"
            tmp = mp.with_suffix(".tmp")
            tmp.write_text("".join(lines), encoding="utf-8")
            os.replace(tmp, mp)
        (self.work / "plan.json").write_text(json.dumps(self.describe(), indent=1, sort_keys=True), encoding="utf-8")

    def describe(self) -> dict[str, Any]:
        hosts = self.spec["hosts"]
        return {
            "spec": self.spec_text, "hosts": {f"h{i}": r for i, r in enumerate(hosts)},
            "voters": [{"voter": i, "region": r, "site": s} for i, (r, s) in enumerate(zip(self.spec["voters"], self.voter_sites))],
            "rtt_ms_between_regions": {"-".join(sorted(k)): v for k, v in self.spec["rtt"].items()},
            "scale": self.spec["scale"], "jitter_ms": self.spec["jitter_ms"], "relay_hosts": self.spec["relay_hosts"],
            "leader": self.spec["leader"], "relays": self.n_relays,
            "learner_rtt_ms_range": list(self.spec["learner_rtt_ms"]), "learner_jitter_ms": self.spec["learner_jitter_ms"],
            "edge_rtt_ms": self.spec["edge_rtt_ms"], "worker_rtt_ms": dict(self.worker_rtt),
            "site_address": {s: self.site_ip(s) for s in self.sites},
            "destinations": self.dests, "process_site": dict(self.assignments), "process_cores": dict(self.pins),
            "host_cores": self.host_cores, "role_pins": self.role_pins, "proxy_cores": self.proxy_cores,
            "learner_loss_pct": self.spec["learner_loss_pct"], "capped_share": self.spec["capped_share"],
            "capped": {"up_kbps": self.spec["capped_up_kbps"], "down_kbps": self.spec["capped_down_kbps"],
                       "loss_pct": self.spec["capped_loss_pct"]},
            "worker_capped": dict(self.worker_capped), "worker_place": dict(self.worker_place),
            "worker_rtt_ms_to_hosts": {w: {h: round(self.rtt_ms(w, h), 1) for h in ("h0", "h1", "h2", "h3")}
                                       for w in self.worker_rtt},
            "assumptions": "round trip times are assumed, not measured; half each way; loss is modelled as stalls of "
                           "the byte stream and only where the spec asks; one access link per learner worker "
                           "process (its learners share it), the same round trip to every trusted endpoint unless "
                           "learner_places=1",
        }

    # ---- what the launcher calls ----------------------------------------------------------------
    def register(self, cluster, port: int, site: str, name: str, *, same_port: bool = False,
                 only_from: Sequence[str] | None = None) -> None:
        """A trusted endpoint now exists (or will): from here on every other site reaches it through its proxy."""
        if any(int(d["port"]) == int(port) for d in self.dests):
            return
        self.dests.append({"port": int(port), "site": str(site), "name": str(name), "same_port": bool(same_port),
                           "only_from": None if only_from is None else list(only_from)})

    def commit(self, cluster) -> None:
        """Write the links and wait until every running proxy has them (and a new site's proxy is up)."""
        self._write()
        for site in self.sites:
            if site not in self.proxies:
                self.proxies[site] = cluster._spawn(
                    f"wan-proxy-{site}", "wan_proxy",
                    [self.python_bin, "-u", str(HERE / "delay_proxy.py"), "--config", str(self.config_path),
                     "--tag", site, "--stats", str(self.work / f"stats_{site}.json"), "--seed", str(self.seed),
                     *((["--trace", str(self.work / f"trace_{site}.jsonl")])
                       if site in self.spec["trace"] or ("all" in self.spec["trace"] and site.startswith("w")) else [])],
                    env={"OMP_NUM_THREADS": "1"})
        deadline = time.monotonic() + 60.0
        pending = set(self.sites)
        while pending and time.monotonic() < deadline:
            for site in sorted(pending):
                tp = self.proxies[site]
                if tp.proc.poll() is not None:
                    raise RuntimeError(f"delay proxy of site {site} exited with code {tp.proc.returncode}")
                try:
                    ack = json.loads((self.work / f"links.json.ack.{site}").read_text())
                except (OSError, ValueError):
                    continue
                if int(ack.get("gen", -1)) >= self.gen:
                    pending.discard(site)
            if pending:
                time.sleep(0.05)
        if pending:
            raise TimeoutError(f"delay proxies did not take generation {self.gen}: {sorted(pending)}")

    def wait_open(self, timeout_s: float = 20.0) -> None:
        """Until every listener whose destination accepts connections is open (a proxy opens a listener
        only once its destination listens; it looks every 0.15 s)."""
        import socket as _s
        deadline = time.monotonic() + timeout_s
        todo = [(l["listen"], l["upstream"]) for l in self.links()]
        while todo and time.monotonic() < deadline:
            left = []
            for listen, upstream in todo:
                try:
                    _s.create_connection(tuple(upstream), timeout=0.5).close()
                except OSError:
                    continue            # nothing listens there yet: its listeners stay closed, as they should
                try:
                    _s.create_connection(tuple(listen), timeout=0.5).close()
                except OSError:
                    left.append((listen, upstream))
            todo = left
            if todo:
                time.sleep(0.1)

    def add_worker_site(self, site: str) -> None:
        """A learner worker's site: its access round trip and, when the spec asks, its uplink and its place."""
        lo, hi = self.spec["learner_rtt_ms"]
        self.worker_rtt[site] = round(self._rng.uniform(lo, hi), 1)
        # the further draws have their own sources: the access round trips of a seed are the same with and without them
        if float(self.spec["capped_share"]) > 0.0:
            self.worker_capped[site] = self._rng_capped.random() < float(self.spec["capped_share"])
        if int(self.spec["learner_places"]):
            self.worker_place[site] = self._rng_place.choice([*self.spec["hosts"], *LEARNER_PLACES])
        self.sites.append(site)

    def adapt(self, cluster, label: str, role: str, argv: Sequence[str], env: dict[str, str] | None,
              etcd_endpoints: Sequence[str]) -> tuple[list[str], dict[str, str]]:
        """Called for every process the simulator starts: its site, the preloaded library, the voters nearest first."""
        argv, env = list(argv), dict(env or {})
        if role == "wan_proxy":
            return argv, env
        site = self.site_of(label, role)
        if site is None or role in ("host_load_home", "host_load_owner"):
            return argv, env
        if site not in self.sites:
            self.add_worker_site(site)
            self.commit(cluster)
            self.wait_open()
        self.assignments[label] = site
        env["LD_PRELOAD"] = str(self.lib_path)
        env["WANSHIM_MAP"] = str(self.work / f"map_{site}.txt")
        eps = list(etcd_endpoints)
        if len(eps) == len(self.voter_sites) and len(eps) > 1:
            joined = ",".join(eps)
            order = sorted(range(len(eps)), key=lambda i: (self.rtt_ms(site, self.voter_sites[i]), i))
            mine = ",".join(eps[i] for i in order)
            argv = [mine if a == joined else a for a in argv]
            env = {k: (mine if v == joined else v) for k, v in env.items()}
        (self.work / "plan.json").write_text(json.dumps(self.describe(), indent=1, sort_keys=True), encoding="utf-8")
        return argv, env

    # ---- cores (the co-location model) ------------------------------------------------------------
    def _host_layout(self, h: int) -> dict[str, Any]:
        """Role pins of one host. The host's core list is its first threads followed by their second threads,
        so cpu i and cpu i + n/2 are one physical core. Every voter and every relay of the host gets one
        physical core (both threads) of its own, voters first; everything else (homes, owner slots, validator,
        gateway, mirrors and the stand-in load) shares the cores that are left."""
        cores = self.host_cores[h]
        n = len(cores) // 2
        pairs = [[cores[i], cores[i + n]] for i in range(n)] if n else [list(cores)]
        own: dict[str, list[int]] = {}
        k = 0
        for v, site in enumerate(self.voter_sites):
            if site == f"h{h}" and k < len(pairs) - 1:
                own[f"voter-{v}"] = pairs[k]
                k += 1
        for i in range(self.n_relays):
            if self.host_of(f"relay-{i}", "relay") == h and k < len(pairs) - 1:
                own[f"relay-{i}"] = pairs[k]
                k += 1
        pool = sorted(c for p in pairs[k:] for c in p)
        return {"own": own, "pool": pool}

    def cpus_for(self, label: str, role: str) -> list[int] | None:
        """None: the launcher's own rule. With host core sets: the whole set of the process's host, or, with
        role pins, the process's own physical core (a voter, a relay) or the host's shared pool (the rest)."""
        if role == "wan_proxy":
            return list(self.proxy_cores) or None
        if not self.host_cores:
            return None
        h = self.host_of(label, role)
        if role == "etcd_voter":
            h = int(self.voter_sites[int(label.rsplit("-", 1)[1])][1:])
        if h is None:
            return None
        if not self.role_pins:
            self.pins[label] = list(self.host_cores[h])
            return list(self.host_cores[h])
        lay = self._host_layout(h)
        mine = list(lay["own"].get(label) or lay["pool"])
        self.pins[label] = mine
        return mine

    def start_host_load(self, cluster) -> None:
        """The stand-in load of a home and of an owner slot on every host (spec keys home_load, owner_load)."""
        for kind, role in (("home", "host_load_home"), ("owner", "host_load_owner")):
            base = int(self.spec[f"{kind}_load"])
            if base <= 0:
                continue
            for h in range(4):
                n = base if not self.host_cores else max(1, round(base * len(self.host_cores[h]) / 32.0))
                label = f"hostload-{kind}-{h}"
                self.assignments[label] = f"h{h}"
                cluster._spawn(label, role,
                               [self.python_bin, "-u", str(HERE / "host_load.py"), "--threads", str(n),
                                "--status", str(self.work / f"{label}.json")], env={"OMP_NUM_THREADS": "1"})

    # ---- the control store ------------------------------------------------------------------------
    def voter_plan(self, client_ports: Sequence[int], peer_ports: Sequence[int], metric_ports: Sequence[int]) -> dict[str, Any]:
        n = len(self.voter_sites)
        voters = []
        for i in range(n):
            hosts_lines = ["127.0.0.1 localhost\n"]
            for j in range(n):
                same = self.voter_sites[j] == self.voter_sites[i]
                hosts_lines.append(f"{REAL_HOST if same else self.site_ip(self.voter_sites[i])} v{j}.wan\n")
            hp = self.work / f"hosts_v{i}"
            hp.write_text("".join(hosts_lines), encoding="utf-8")
            voters.append({"index": i, "name": f"n{i}", "site": self.voter_sites[i], "hosts_file": str(hp),
                           "client": f"http://{REAL_HOST}:{int(client_ports[i])}",
                           "peer": f"http://v{i}.wan:{int(peer_ports[i])}",
                           "listen_peer": f"http://{REAL_HOST}:{int(peer_ports[i])}",
                           "metrics": f"http://{REAL_HOST}:{int(metric_ports[i])}",
                           "cores": self.cpus_for(f"voter-{i}", "etcd_voter")})
        return {"voters": voters, "leader": self.spec["leader"]}
