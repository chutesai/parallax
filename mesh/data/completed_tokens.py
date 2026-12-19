"""Consumption telemetry, separate from the served/allocation clock."""
from dataclasses import dataclass


@dataclass
class CompletedTokens:
    input: int = 0
    unmasked: int = 0
    abandoned: int = 0

    def add(self, inputs, unmasked, *, accepted=True):
        inputs, unmasked = int(inputs), int(unmasked)
        if not 0 <= unmasked <= inputs:
            raise ValueError('unmasked tokens must be within input tokens')
        if accepted:
            self.input += inputs
            self.unmasked += unmasked
        else:
            self.abandoned += inputs

    def payload(self):
        return dict(input=self.input, unmasked=self.unmasked, abandoned=self.abandoned)

    def metrics(self):
        return {'completed_tokens_' + k + '_rank': v for k, v in self.payload().items()}
