"""M5 learner preparation. Importing this package never imports MLX or probes hardware."""

from .backend import MLXM5Backend, StepResult, TrainingBackend
from .batches import DocumentBatch
from .state import BackendSchema, ExpertLayout, LearnerState

__all__ = ['MLXM5Backend', 'TrainingBackend', 'StepResult', 'DocumentBatch',
           'BackendSchema', 'ExpertLayout', 'LearnerState']
