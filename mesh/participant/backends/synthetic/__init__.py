"""Synthetic participant backend for 1k-node fleet simulation and correctness testing."""
from mesh.participant.backends.synthetic.layout import (
    SHAPE_OVERRIDES,
    SyntheticFragmentLayout,
    analytical_trunk_params,
    build_synthetic_layouts,
    load_layouts_from_genesis,
    shape_dict,
    shape_geometry,
    write_synthetic_genesis,
)
from mesh.participant.backends.synthetic.learner import (
    ClusterEndpoints,
    LearnerBehavior,
    LearnerTelemetry,
    SyntheticLearner,
    SyntheticLearnerPool,
)
from mesh.participant.backends.synthetic.oracle import (
    OracleDivergence,
    OracleReport,
    verify_fleet_correctness,
)
from mesh.participant.backends.synthetic.payloads import (
    BuiltTrunkOffer,
    build_expert_fold_payload,
    build_trunk_offer,
    verify_expert_fold_payload,
)

__all__ = [
    "SHAPE_OVERRIDES",
    "SyntheticFragmentLayout",
    "analytical_trunk_params",
    "build_synthetic_layouts",
    "load_layouts_from_genesis",
    "shape_dict",
    "shape_geometry",
    "write_synthetic_genesis",
    "ClusterEndpoints",
    "LearnerBehavior",
    "LearnerTelemetry",
    "SyntheticLearner",
    "SyntheticLearnerPool",
    "OracleDivergence",
    "OracleReport",
    "verify_fleet_correctness",
    "BuiltTrunkOffer",
    "build_expert_fold_payload",
    "build_trunk_offer",
    "verify_expert_fold_payload",
]
