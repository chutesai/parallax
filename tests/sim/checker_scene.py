"""A real trunk home with the real update guards serving TWO fragments, driven round by round (label
an internal lane). Not a test file: the scene the an internal lane tests share.

The home is `TrunkSyncer`, configured from the sealed policy through the environment a home process gets,
on a transport that only stores; the guards are `TrunkUpdateGuard` built from a sealed block. The driver
submits offers, advances the home's clock and keeps what the home committed. It plays no part of the home.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import replace as dc_replace
from pathlib import Path

import numpy as np
from nacl.signing import SigningKey

from mesh.control import trunk_authority as TA
from mesh.control.update_guards import UpdateGuardsPolicy, public_v1_policy
from mesh.guards.engine import TrunkUpdateGuard
from mesh.participant.backends.synthetic.independent_oracle import verify_fleet_independent
from mesh.participant.backends.synthetic.layout import load_layouts_from_genesis, write_synthetic_genesis
from mesh.participant.backends.synthetic.payloads import build_trunk_offer
from mesh.runtime.backbone import trunk_home as th
from mesh.runtime.backbone.trunk_auth import HomeTrunkAuth
from mesh.runtime.canonical_root import Member
from mesh.runtime.trunk_syncer import successor
from mesh.runtime.trunk_syncer.admission import ThroughputClass
from mesh.runtime.trunk_syncer.merge import SyncerConfig
from mesh.runtime.trunk_syncer.syncer import FragmentSyncState, SyncerLoopConfig, TrunkSyncer, syncer_config_from_env
from ops.a1 import genesis_manifest as gm

ROOT = Path(__file__).resolve().parents[2]
TOKENS = 24 * 4096
PRIOR_RDA_PPM, PRIOR_AVG_PPM = 2000, 45000     # at this toy fleet's own norms, so the guards act from the first round


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DV = _load("det_vectors")
from scripts import trunk_independent_oracle as KIT  # noqa: E402

CHECKERS = {"simulator": verify_fleet_independent, "kit": KIT.verify_fleet_independent}


class Scene:
    def __init__(self, tmp_path: Path, nodes, *, owner: int, run_id: str, guard_overrides: dict | None = None, cheat=None,
                 signers: dict | None = None):
        """`signers`: node id -> the learner's own signer (`LearnerTrunkAuth`); an offer of such a node is
        retained with the node-auth header its learner made for it and the envelope as sent."""
        self.nodes, self.owner, self.run_id = tuple(nodes), int(owner), run_id
        self.signers = dict(signers or {})
        home_sk = SigningKey.generate()
        home_pub = bytes(home_sk.verify_key)
        self.signer = HomeTrunkAuth(run_id=run_id, holder_id=100, seed=bytes(home_sk), pubkey=home_pub)
        self.genesis_dir = tmp_path / "genesis"
        write_synthetic_genesis(self.genesis_dir, shape_id="fine3_p2_e8_k2_d128_cpu", run_id=run_id, run_epoch=0,
                                n_fragments=2, H=24, router_family=False, seed=42)
        self.layouts, _digests, _man = load_layouts_from_genesis(self.genesis_dir)
        manifest = gm.load_manifest(self.genesis_dir)
        digests_map = gm.manifest_digests(manifest)
        self.fids = (0, 1)
        self.lth = TA.lambda_profile_policy(run_id=run_id, relays=["127.0.0.1:9500"], profile="eight-bee-successor-v4",
                                            home_pubkeys={"100": home_pub.hex()}, router_family=False, run_epoch=0)
        self.lth["outer_arithmetic"] = 1               # what every new run seals
        env = {str(k): str(v) for k, v in successor.pins("home", profile=str(self.lth.get("successor_profile", "eight-bee-successor-v4"))).items()}
        env.update(TA.sealed_scale_env(self.lth))
        cfg = syncer_config_from_env(SyncerConfig, env)
        loop = dc_replace(SyncerLoopConfig.from_env(env), fragments=2)
        self.sealed_guards = public_v1_policy(**{"norm_floor_ppm": 1, "norm_prior_rda_ppm": PRIOR_RDA_PPM,
                                                 "norm_prior_avg_ppm": PRIOR_AVG_PPM, **(guard_overrides or {})})
        self.guard = TrunkUpdateGuard(UpdateGuardsPolicy.from_sealed(self.sealed_guards))
        if cheat is not None:
            cheat(self.guard)
        views = {f: gm.class_views_of(manifest, f) for f in self.fids}
        self.states = {f: FragmentSyncState.genesis(f, gm.load_pub(manifest, f, verify=True), classes=gm.layout_of(manifest, f).classes,
                                                    digest=digests_map[f], views=views[f]) for f in self.fids}
        self.hub, self.clk = DV.Hub(), DV.Clock()
        roster = {n: Member(incarnation=1, weight=1.0, owner=(n == self.owner)) for n in self.nodes}
        tp = {n: ThroughputClass(max_tokens_per_step=8192, nominal_tokens_per_step=4096, active_for_mass=True) for n in self.nodes}
        self.home = TrunkSyncer(transport=self.hub, states=self.states, views=views, update_guards=self.guard, roster=roster,
                                throughput=tp, bounds=gm.load_bounds(None), run_epoch=0, loop_cfg=loop, cfg=cfg, clock=self.clk,
                                code_version="check")
        self.home.start(self.clk())
        self.records: dict[int, list] = {0: [], 1: []}
        self.proofs: dict = {}
        self.retained: dict = {}
        self.acked: list = []

    def offer(self, fid: int, nid: int, r: int, gain: float = 1.0) -> str:
        st = self.states[fid]
        built = build_trunk_offer(
            seed=42, participant_id=f"pid-{nid}", node_id=nid, incarnation=1, step=r * 24, layout=self.layouts[fid],
            run_epoch=0, term=1, version=st.version, base_digest=st.digest, steps_in_window=24,
            tokens_in_window=TOKENS, density=0.125, debt_density_ratio=0.25, step_s=0.25, density_epoch=0,
            nominal_tokens_per_step=TOKENS // 24, nominal_sequence=1, is_owner=(nid == self.owner))
        envl = built.envelope
        if gain != 1.0:                                 # the honest packets, a larger signed rda norm
            envl = dc_replace(envl, lanes=tuple(
                dc_replace(lp, g_norm=float(lp.g_norm) * gain) if lp.cls == "rda" else lp for lp in envl.lanes))
        self.hub.submit(envl, dict(built.packets))
        self.acked.append({"offer_id": envl.offer_id, "fragment_id": fid, "version": int(envl.version), "node_id": nid})
        self.retained[envl.offer_id] = {
            "node_id": nid, "c_tokens": int(envl.c_tokens), "c_steps": int(envl.c_steps), "density": 0.125,
            "is_owner": nid == self.owner, "grant_ids": (),
            "lanes": {lp.cls: {"fresh": built.packets.get((lp.cls, "fresh"), b""), "debt": built.packets.get((lp.cls, "debt"), b""),
                               "g_norm": float(lp.g_norm), "e_norm": float(lp.e_norm),
                               "fresh_cid": lp.fresh_cid, "debt_cid": lp.debt_cid} for lp in envl.lanes},
        }
        if nid in self.signers:
            env_d = th.to_plain(envl)
            packets = [(c_, k_, bytes(b_)) for (c_, k_), b_ in built.packets.items()]
            header = dict(self.signers[nid].submit_metadata(env_d, packets))
            self.retained[envl.offer_id]["auth"] = json.loads(header["x-mesh-trunk-node-auth"])
            self.retained[envl.offer_id]["envelope"] = env_d
        return envl.offer_id

    def keep(self, recs) -> None:
        for rec in recs:
            f = int(rec.fragment_id)
            self.records[f].append(rec)
            # what a home's transport signs at publish: the checked record, both signatures
            self.proofs[f"{f}:{rec.version}"] = json.loads(self.signer.record_proof_metadata(th.check_record(rec))[0][1])

    def tick(self, seconds: float) -> None:
        self.keep(self.home.tick(self.clk.advance(seconds)))

    def until(self, fid: int, n: int) -> None:
        """Advance the home's clock until fragment `fid` has `n` records (a round missing a member closes at its deadline)."""
        for _ in range(400):
            if len(self.records[fid]) >= n:
                return
            self.tick(16.0)
        raise AssertionError(f"fragment {fid} never reached {n} records")

    def check(self, which: str, *, records: dict | None = None, proofs: dict | None = None, **more):
        state: dict = {}
        rep = CHECKERS[which](
            genesis_dir=self.genesis_dir, sealed_policy=self.lth, records_by_fragment=(records or self.records),
            record_proofs=(self.proofs if proofs is None else proofs), owner_node_ids=[self.owner], replay_fragments=[0, 1],
            require_home_proofs=True, seed=42, update_guards=self.sealed_guards, acknowledged_offers=self.acked,
            submissions=(), retained_offers=self.retained, state_out=state, **more)
        return rep, state

    def state_differences(self, state: dict) -> list[str]:
        """Where the checker's carried state is not the home's, bit for bit."""
        out = []
        for fid, st in self.states.items():
            mine = state[fid]
            for cls, u in st.u.items():
                if np.asarray(mine["u"][cls], dtype=np.float32).tobytes() != u.detach().cpu().numpy().astype(np.float32).tobytes():
                    out.append(f"fragment {fid}: momentum of class {cls}")
            res = st.publication_residual
            if res is not None and np.asarray(mine["residual"], dtype=np.float32).tobytes() != res.detach().cpu().numpy().astype(np.float32).tobytes():
                out.append(f"fragment {fid}: publication residual")
            if mine["digest"] != st.digest:
                out.append(f"fragment {fid}: digest")
        return out


def load_scene_module():
    return __import__(__name__)
