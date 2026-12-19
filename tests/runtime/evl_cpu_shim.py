"""CPU-only controller stand-in for the REAL backbone client (EVL soak gate).

EXPERT_VERSION_LOG.md, user requirement: the state lane must be proven on
CPUs before any GPU launch. ``CpuControllerShim`` exposes exactly what
``mesh.runtime.backbone.client.BackboneExpertMesh`` calls on a controller:

  * ``receive_state(artifact) -> bool``   stage into a REAL
    ``AsyncExpertStateReceiver`` (same chain/debt/root semantics as the
    trainer); ``tick(step)`` runs the receiver's poll so prepared installs
    land in the CPU bank (decode + checksum verification via the real FRS2
    codec, exactly like ``federated_relora_async`` prepare/commit).
  * ``state_receiver``                     the real receiver: ``root()``,
    ``sync_view()``, ``active_snapshot()``, ``clear_repair_debt()``,
    ``_repair_required``, ``_lock``, ``_known``.
  * ``bridge._locations``                  wire_key geometry: ExpertStateKey
    -> (runtime_index, expert_id) for ``layers x experts`` keys (default
    32 x 128 = 4096).
  * ``schedule_repair_keyframe(key)``      owner side: enqueue a keyframe
    publish for an OWNED key (append-only deque, drained by ``pump``).
  * ``receive_evidence(composer_id, artifact)``  accepted and counted.
  * ``_drain_intake_closed()``             False unless ``intake_closed``.

Owner-side helpers produce REAL artifacts through the real codecs
(``encode_federated_expert_state`` -> ternary patch / FRS2 keyframe) from
the CPU bank and self-stage them (as the trainer's owner does):
``fold(key)`` flips a few trits and bumps the version, ``keyframe(key)``
mints a versioned no-op keyframe (a repair root), ``publish(mesh, art)``
sends through the client's real publish path (``send_state`` ->
``PublishState`` under MESH_EVL=1), ``pump(mesh)`` drains scheduled repair
keyframes the same way.

Every composer's genesis bank is derived from (run_id, wire_key) only, so
all composers start byte-identical (wire-free genesis) and any divergence
after that is the transport's fault. ``bank_digest()`` is the cross-composer
comparison; ``bank_state(key)`` the per-key view.

A relay-side fleet harness (in-process relays, or external production
relays behind a flag) attaches shims to real ``BackboneExpertMesh`` clients
and drives ``tick()`` / ``fold()`` on a cadence.
"""

from __future__ import annotations

import collections
import hashlib
import random
import threading
import types
from dataclasses import dataclass

import torch

from mesh.runtime.active_assignment import physical_owner
from mesh.runtime.async_expert_state import (
    AsyncExpertStateReceiver,
    ExpertStateArtifact,
    ExpertStateKey,
    PreparedExpertState,
)
from mesh.runtime.federated_relora_state import (
    decode_federated_expert_state,
    encode_federated_expert_state,
    federated_expert_state_checksum,
)

CODEC = "federated-relora-state-v2"   # == federated_relora_async._CODEC


@dataclass
class BankSlot:
    codes: torch.Tensor      # int8 in {-1, 0, 1}
    alphas: torch.Tensor     # float32
    carry: torch.Tensor      # float32
    version: int
    scale_version: int
    checksum: str


def _genesis_slot(run_id: str, key: ExpertStateKey, *, codes_numel: int,
                  alpha_count: int, carry_count: int) -> BankSlot:
    seed = int.from_bytes(
        hashlib.blake2b(f"{run_id}:{key.wire_key}".encode(), digest_size=8).digest(),
        "little",
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    codes = (torch.randint(0, 3, (codes_numel,), generator=gen, dtype=torch.int64) - 1).to(torch.int8)
    alphas = (torch.rand(alpha_count, generator=gen) * 0.5 + 0.5).to(torch.float32)
    carry = torch.zeros(carry_count, dtype=torch.float32)
    checksum = federated_expert_state_checksum(codes, alphas, carry, scale_version=0)
    return BankSlot(codes=codes, alphas=alphas, carry=carry, version=0,
                    scale_version=0, checksum=checksum)


class CpuControllerShim:
    """See the module docstring. One instance per composer."""

    def __init__(
        self,
        *,
        composer_id: int,
        world_size: int,
        run_id: str = "evl-cpu",
        membership_epoch: int = 0,
        layers: int = 32,
        experts: int = 128,
        codes_numel: int = 4096,
        alpha_count: int = 2,
        carry_count: int = 2,
        seed: int | None = None,
        max_pending: int = 64,
        max_apply_per_poll: int = 512,
    ) -> None:
        self.composer_id = int(composer_id)
        self.world_size = int(world_size)
        self.run_id = str(run_id)
        self.membership_epoch = int(membership_epoch)
        self.geometry = (int(layers), int(experts))
        self._shape = (int(codes_numel), int(alpha_count), int(carry_count))
        self.rng = random.Random(
            seed if seed is not None else (hash((self.run_id, self.composer_id)) & 0xFFFFFFFF)
        )
        self.intake_closed = False
        self.evidence_received: collections.Counter = collections.Counter()
        self.repair_queue: collections.deque = collections.deque()
        self.published: list[ExpertStateArtifact] = []
        self._lock = threading.RLock()
        self.bank: dict[ExpertStateKey, BankSlot] = {}
        locations: dict[ExpertStateKey, tuple[int, int]] = {}
        for layer in range(int(layers)):
            for expert in range(int(experts)):
                key = ExpertStateKey(layer, expert)
                locations[key] = (layer, expert)
                self.bank[key] = _genesis_slot(
                    self.run_id, key, codes_numel=codes_numel,
                    alpha_count=alpha_count, carry_count=carry_count,
                )
        self.bridge = types.SimpleNamespace(_locations=locations, membership_epoch=self.membership_epoch)
        self.state_receiver = AsyncExpertStateReceiver(
            active_versions={k: s.version for k, s in self.bank.items()},
            active_checksums={k: s.checksum for k, s in self.bank.items()},
            prepare=self._prepare,
            apply=self._apply,
            max_pending=max_pending,
            max_apply_per_poll=max_apply_per_poll,
        )

    # ------------------------------------------------ what the client calls
    def receive_state(self, artifact: ExpertStateArtifact) -> bool:
        if self.intake_closed:
            return False
        return bool(self.state_receiver.stage(artifact))

    def receive_evidence(self, composer_id: int, artifact) -> str:
        self.evidence_received[int(composer_id)] += 1
        return "accepted"

    def schedule_repair_keyframe(self, key: ExpertStateKey) -> bool:
        if not self.owns(key):
            return False
        self.repair_queue.append(key)   # append-only, drained by pump()
        return True

    def _drain_intake_closed(self) -> bool:
        return bool(self.intake_closed)

    # ------------------------------------------------------ receiver hooks
    def _prepare(self, artifact: ExpertStateArtifact) -> object:
        """CPU analogue of the trainer's prepare: decode + verify against
        the bank's current codes. Raises on any mismatch (the receiver turns
        that into repair debt exactly as on a GPU rank)."""
        m = artifact.manifest
        with self._lock:
            slot = self.bank[m.key]
            old_codes = slot.codes
            if m.kind == "patch":
                if int(m.base_version) != int(slot.version) or str(m.base_checksum) != slot.checksum:
                    raise RuntimeError(
                        f"patch base moved for {m.key.wire_key}: prepared against "
                        f"v{m.base_version}/{m.base_checksum[:8]}, live v{slot.version}/{slot.checksum[:8]}"
                    )
        decoded = decode_federated_expert_state(
            artifact.payload, old_codes,
            expected_kind=m.kind,
            expected_base_version=int(m.base_version),
            expected_new_version=int(m.new_version),
            expected_state_checksum=str(m.new_checksum),
            expected_alpha_count=self._shape[1],
            expected_carry_count=self._shape[2],
            device=torch.device("cpu"),
        )
        return decoded

    def _apply(self, prepared: PreparedExpertState) -> None:
        m = prepared.artifact.manifest
        d = prepared.value
        with self._lock:
            self.bank[m.key] = BankSlot(
                codes=d.codes.to(torch.int8).clone(),
                alphas=d.alphas.to(torch.float32).clone(),
                carry=d.carry.to(torch.float32).clone(),
                version=int(m.new_version),
                scale_version=int(d.scale_version),
                checksum=str(m.new_checksum),
            )

    def tick(self, step: int, *, wait_s: float = 5.0) -> tuple:
        """Run the receiver's poll (the trainer's training-thread duty):
        prepares queued artifacts (background transport) and applies them
        to the CPU bank. Polls until nothing is queued, in flight or ready,
        or ``wait_s`` elapses; returns every activated manifest."""
        import time as _time

        activated: list = []
        deadline = _time.monotonic() + float(wait_s)
        rx = self.state_receiver
        while True:
            activated.extend(rx.poll(completed_step=int(step)))
            with rx._lock:
                pending = bool(rx._queued) or bool(rx._inflight) or any(rx._ready.values())
            if not pending or _time.monotonic() > deadline:
                break
            _time.sleep(0.002)
        return tuple(activated)

    # ------------------------------------------------------- owner helpers
    def owns(self, key: ExpertStateKey) -> bool:
        return physical_owner(int(key.expert_id), self.world_size) == self.composer_id

    def owned_keys(self) -> list[ExpertStateKey]:
        return [k for k in self.bridge._locations if self.owns(k)]

    def _artifact(self, key: ExpertStateKey, *, kind: str, new_codes, new_alphas,
                  new_carry, new_version: int, scale_version: int, update_id: str,
                  step: int) -> ExpertStateArtifact:
        with self._lock:
            slot = self.bank[key]
            encoded = encode_federated_expert_state(
                slot.codes, new_codes, new_alphas, new_carry,
                kind=kind,
                base_version=slot.version if kind == "patch" else -1,
                new_version=int(new_version),
                scale_version=int(scale_version),
                contribution_sequences=torch.full((self.world_size,), -1, dtype=torch.int64),
            )
            return ExpertStateArtifact.create(
                run_id=self.run_id,
                membership_epoch=self.membership_epoch,
                key=key,
                kind=kind,
                codec=CODEC,
                base_version=slot.version if kind == "patch" else -1,
                new_version=int(new_version),
                update_id=update_id,
                source_step=int(step),
                activation_step=int(step),
                base_checksum=slot.checksum if kind == "patch" else "",
                new_checksum=encoded.state_checksum,
                payload=encoded.payload,
            )

    def fold(self, key: ExpertStateKey, *, flips: int = 8, step: int = 0) -> ExpertStateArtifact:
        """Owner fold: flip ``flips`` random trits of an OWNED key, bump the
        version, encode a REAL patch, self-stage it (the owner's own
        receiver advances like every consumer's). Returns the artifact."""
        if not self.owns(key):
            raise ValueError(f"{key.wire_key} is not owned by composer {self.composer_id}")
        # The real owner commits at fold time, so its authoritative state is
        # never behind its own staged artifacts; mirror that by landing any
        # pending installs first (bank == receiver tail before minting).
        self.tick(step)
        with self._lock:
            slot = self.bank[key]
            new_codes = slot.codes.clone()
            n = new_codes.numel()
            for _ in range(max(1, int(flips))):
                i = self.rng.randrange(n)
                new_codes[i] = int((int(new_codes[i]) + self.rng.choice((1, 2)) + 1) % 3 - 1)
            new_version = int(slot.version) + 1
            art = self._artifact(
                key, kind="patch", new_codes=new_codes, new_alphas=slot.alphas,
                new_carry=slot.carry, new_version=new_version,
                scale_version=slot.scale_version,
                update_id=f"fold-{self.composer_id}-{key.wire_key}-v{new_version}",
                step=step,
            )
        assert self.state_receiver.stage(art), "owner self-stage refused its own fold"
        return art

    def keyframe(self, key: ExpertStateKey, *, step: int = 0) -> ExpertStateArtifact:
        """Owner repair keyframe: a versioned no-op at version+1 (the real
        repair path mints a NEW version so consumers re-root)."""
        if not self.owns(key):
            raise ValueError(f"{key.wire_key} is not owned by composer {self.composer_id}")
        self.tick(step)   # see fold(): bank == tail before minting
        with self._lock:
            slot = self.bank[key]
            new_version = int(slot.version) + 1
            art = self._artifact(
                key, kind="keyframe", new_codes=slot.codes, new_alphas=slot.alphas,
                new_carry=slot.carry, new_version=new_version,
                scale_version=slot.scale_version,
                update_id=f"repair-{self.composer_id}-{key.wire_key}-v{new_version}",
                step=step,
            )
        assert self.state_receiver.stage(art), "owner self-stage refused its own keyframe"
        return art

    def publish(self, mesh, artifact: ExpertStateArtifact):
        """Through the client's REAL publish path (PublishState under
        MESH_EVL=1, legacy fan-out otherwise)."""
        receipt = mesh.send_state(artifact)
        self.published.append(artifact)
        return receipt

    def pump(self, mesh, *, step: int = 0, budget: int = 8) -> int:
        """Drain scheduled repair keyframes (schedule_repair_keyframe) at a
        bounded pace: mint + publish up to ``budget`` per call."""
        sent = 0
        seen: set = set()
        while self.repair_queue and sent < budget:
            key = self.repair_queue.popleft()
            if key in seen:
                continue
            seen.add(key)
            self.publish(mesh, self.keyframe(key, step=step))
            sent += 1
        return sent

    # --------------------------------------------------------- inspection
    def bank_state(self, key: ExpertStateKey) -> tuple[int, int, str]:
        with self._lock:
            s = self.bank[key]
            return int(s.version), int(s.scale_version), str(s.checksum)

    def bank_digest(self) -> str:
        """Cross-composer comparison: sha256 over (wire_key, version,
        checksum) in wire_key order."""
        h = hashlib.sha256()
        with self._lock:
            for key in sorted(self.bank, key=lambda k: k.wire_key):
                s = self.bank[key]
                h.update(f"{key.wire_key}:{s.version}:{s.checksum}\n".encode())
        return h.hexdigest()

    def stale_keys(self, other: "CpuControllerShim") -> list[str]:
        """Keys whose (version, checksum) differ from ``other``'s bank."""
        out = []
        for key in self.bank:
            if self.bank_state(key)[::2] != other.bank_state(key)[::2]:
                out.append(key.wire_key)
        return sorted(out)

    def metrics(self) -> dict:
        return dict(self.state_receiver.metrics())


def selftest(*, layers: int = 2, experts: int = 8, world_size: int = 4) -> dict:
    """Owner folds + keyframe travel as real artifacts into a consumer shim
    and both banks agree; a missed patch breaks the chain and a keyframe
    re-roots it. Returns a small report (raises on failure)."""
    run = "evl-cpu-selftest"
    owner = CpuControllerShim(composer_id=0, world_size=world_size, run_id=run,
                              layers=layers, experts=experts, codes_numel=512)
    consumer = CpuControllerShim(composer_id=1, world_size=world_size, run_id=run,
                                 layers=layers, experts=experts, codes_numel=512)
    assert owner.bank_digest() == consumer.bank_digest(), "genesis banks differ"
    key = owner.owned_keys()[0]
    p1 = owner.fold(key, step=1)
    owner.tick(1)
    assert consumer.receive_state(p1) is True
    consumer.tick(1)
    assert consumer.bank_state(key) == owner.bank_state(key)
    # Missed patch: v2 is never delivered; v3 breaks the chain -> repair debt.
    owner.fold(key, step=2); owner.tick(2)
    p3 = owner.fold(key, step=3); owner.tick(3)
    assert consumer.receive_state(p3) is False
    assert key in consumer.state_receiver._repair_required
    # Owner keyframe re-roots the consumer.
    assert owner.schedule_repair_keyframe(key) is True
    kf = owner.keyframe(key, step=4); owner.tick(4)
    assert consumer.receive_state(kf) is True
    consumer.tick(4)
    assert key not in consumer.state_receiver._repair_required
    assert consumer.bank_state(key) == owner.bank_state(key)
    assert owner.bank_digest() == consumer.bank_digest()
    assert consumer.state_receiver.root() == owner.state_receiver.root()
    return {
        "key": key.wire_key,
        "owner_version": owner.bank_state(key)[0],
        "patch_bytes": len(p1.payload),
        "keyframe_bytes": len(kf.payload),
        "consumer_metrics": {k: v for k, v in consumer.metrics().items() if v},
    }


if __name__ == "__main__":  # pragma: no cover
    print(selftest())
