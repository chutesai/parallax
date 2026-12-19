"""Complete native owner numerical preparation at the existing safe point.

Only the E producer may supply an authenticated, positively weighted cohort.
This module stages the unchanged native per-expert fold implementations; it
cannot screen packets, publish a head, settle intake, or authorize an install.
Every original slot is preflighted before the first staging allocation.
"""
from dataclasses import dataclass
import math
import time

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as A
from mesh.runtime.join_control_pack import require
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class PreparedBlockFold:
    source: object
    folds: tuple

    def _combined(self):
        from mesh.participant.backends.mlx_native.owner_fold import PreparedOwnerFold
        require(type(self.source) is BlockInstallState and type(self.folds) is tuple and
            len(self.folds) in (16,17),D.REFUSED_BINDING)
        expected = {(l,e) for b,l,e in self.source.geometry.slots if b == self.source.block}
        rows = {}
        policy = None
        for fold in self.folds:
            require(type(fold) is PreparedOwnerFold and len(fold.rows) == 1 and fold.round is not None and
                fold.artifact is not None and fold.source.geometry == self.source.geometry and
                fold.source.block == self.source.block and fold.source.components == self.source.components,
                D.REFUSED_DIGEST)
            key, = fold.rows
            require(key in expected and key not in rows and
                (fold.round.key.layer_index,fold.round.key.expert_id) == key and
                fold.artifact.manifest.key == fold.round.key and
                (policy is None or policy == fold.policy_digest),D.REFUSED_BINDING)
            rows.update(fold.rows);policy = fold.policy_digest
        require(set(rows) == expected,D.REFUSED_BINDING)
        first = self.folds[0]
        return PreparedOwnerFold(self.source,rows,policy,round=first.round,artifact=first.artifact)

    @property
    def artifacts(self):
        self._combined()
        return tuple(fold.artifact for fold in self.folds)

    def numerical_state(self):return self._combined().numerical_state()

    def publication_state(self, *, stream_ids, original_vectors):
        # The existing original bridge checker walks EVERY slot in the
        # combined state and requires both independently observed vectors.
        return self._combined().publication_state(stream_ids=stream_ids,original_vectors=original_vectors)


def preflight(source, assignment, block_evidence, *, source_step, activation_step,
              update_id, membership_epoch, min_participants=None, required_participants=None, boundary):
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.fleet_native_contribution import _integer,_tensor
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum
    from mesh.runtime.owner_assignment import BlockAssignment
    from mesh.participant.backends.mlx_native.owner_fold import preflight_absolute
    from mesh.participant.backends.mlx_native.owner_round import preflight as round_preflight
    import torch
    from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
    require(type(membership_epoch) is int and membership_epoch >= 0,D.REFUSED_BINDING)
    require(type(source) is BlockInstallState and type(assignment) is BlockAssignment and
        source.geometry == assignment.geometry and source.geometry.record_version == 2 and
        source.geometry.rank_count == 1 and len(source.geometry.slots) == 2112,D.REFUSED_BINDING)
    require(type(block_evidence) is dict and set(block_evidence) ==
        {(l,e) for b,l,e in source.geometry.slots if b == source.block} and
        len(block_evidence) in (16,17) and callable(boundary),D.REFUSED_BINDING)
    minimum = 128 if min_participants is None else min_participants
    required = set() if required_participants is None else required_participants
    require(type(minimum) is int and 1 <= minimum <= 128 and type(required) in (set,frozenset) and
        all(type(c) is int and 0 <= c < 128 for c in required),D.REFUSED_BINDING)
    result = []
    for (layer,expert),evidence in sorted(block_evidence.items()):
        boundary()
        require(type(evidence) is tuple and len(evidence) == 128,D.REFUSED_BINDING)
        present = {i for i,a in enumerate(evidence) if a is not None}
        composer = assignment.physical_owner(expert,layer_index=layer)
        require(len(present) >= minimum and required <= present and composer in present,D.REFUSED_CAPACITY)
        row = A.slot_values(source,layer,expert)
        config,bank = row['optimizer_moments']['config'],row['publication_lineage']['bank']
        checksum = federated_expert_state_checksum(
            torch.cat([_tensor(bank[n]).reshape(-1) for n in ('t_up','t_dn')]),
            torch.cat([_tensor(bank[n]).reshape(-1) for n in ('a_up','a_dn')]),None,
            scale_version=_integer(row['fold_cadence']['scale_versions']))
        key = ExpertStateKey(layer,expert)
        for slot in sorted(present):
            require(type(evidence[slot]) is FederatedHeadEvidence,D.REFUSED_BINDING)
            # Resolve the epoch from the independently mounted owner policy;
            # no received FHE can supply its own expected epoch.
            checked = preflight_absolute(evidence[slot],run_id=assignment.binding['run_id'],key=key,
                membership_epoch=membership_epoch,base_version=_integer(row['fold_cadence']['base_versions']),
                checksum=checksum,adapter_scaling=config['adapter_scaling'],rank=config['rank'],
                width=bank['t_up'].shape[1],hidden=bank['t_up'].shape[0])
            require(checked.composer_id == slot,D.REFUSED_BINDING)
            decoded = evidence[slot].decode_factor_row(device='cpu')
            require(torch.isfinite(decoded).all().item(),D.REFUSED_DIGEST)
        round_preflight(row,evidence,key=key,source_step=source_step,activation_step=activation_step,update_id=update_id)
        result.append((key,evidence,composer))
    boundary()
    return tuple(result)



def bounded(boundary, deadline):
    require(callable(boundary) and type(deadline) in (int,float) and math.isfinite(deadline),D.REFUSED_DEADLINE)
    def check():
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
        boundary()
        require(time.monotonic() < deadline,D.REFUSED_DEADLINE)
    check()
    return check

def prepare_spark(owner, source, assignment, *, block_evidence, source_step, activation_step,
                  update_id, min_participants=None, required_participants=None, boundary, deadline):
    boundary = bounded(boundary,deadline)
    from mesh.runtime.fleet_native_owner import SparkBlockOwner
    from mesh.runtime.fleet_native_spark_fold import prepare
    require(type(owner) is SparkBlockOwner and type(source) is BlockInstallState and
        owner.fold_policy is not None and owner.geometry == source.geometry and
        assignment.binding == S.binding_of(owner.run),D.REFUSED_BINDING)
    rows = preflight(source,assignment,block_evidence,source_step=source_step,activation_step=activation_step,
        update_id=update_id,membership_epoch=owner.fold_policy['membership_epoch'],
        min_participants=min_participants,required_participants=required_participants,boundary=boundary)
    require(type(deadline) in (int,float) and math.isfinite(deadline) and time.monotonic() < deadline,
        D.REFUSED_DEADLINE)
    folds = []
    for key,evidence,_ in rows:
        boundary()
        folds.append(prepare(owner,source,assignment,key=key,evidence=evidence,source_step=source_step,
            activation_step=activation_step,update_id=update_id,min_participants=min_participants,
            required_participants=required_participants,boundary=boundary,deadline=deadline))
    boundary()
    result = PreparedBlockFold(source,tuple(folds))
    result._combined()
    boundary()
    return result


def prepare_mlx(owner, source, assignment, *, block_evidence, source_step, activation_step,
                update_id, min_participants=None, required_participants=None, boundary, deadline):
    boundary = bounded(boundary,deadline)
    from mesh.participant.backends.mlx_native.owner_state import MLXBlockOwner
    require(type(owner) is MLXBlockOwner and type(source) is BlockInstallState and
        owner.execution is not None and owner.execution['fold']['v'] in (3, 4) and owner.geometry == source.geometry and
        assignment.binding == S.binding_of(owner.run),D.REFUSED_BINDING)
    if owner.execution['fold']['v'] == 4:
        from mesh.participant.backends.mlx_native.owner_cold import preflight as cold_preflight
        for layer, expert in sorted((l,e) for b,l,e in source.geometry.slots if b == source.block):
            boundary()
            cold_preflight(A.slot_values(source,layer,expert), config=owner.execution['config'],
                policy=owner.execution['fold'])
        boundary()
    rows = preflight(source,assignment,block_evidence,source_step=source_step,activation_step=activation_step,
        update_id=update_id,membership_epoch=owner.execution['fold']['membership_epoch'],
        min_participants=min_participants,required_participants=required_participants,boundary=boundary)
    folds = []
    for key,evidence,composer in rows:
        boundary()
        folds.append(owner.prepare_evidence_fold(key=key,evidence=evidence,owner_composer=composer,
            source_step=source_step,activation_step=activation_step,update_id=update_id,assignment=assignment,
            min_participants=min_participants,required_participants=required_participants,boundary=lambda _:boundary()))
    boundary()
    result = PreparedBlockFold(source,tuple(folds))
    result._combined()
    boundary()
    return result
