"""Signed storage/operand policy for native numerical replay inputs.

This selects retention of actual checkpoint bytes and original scheduler
operands. It grants no numerical-work, G productive, probation, E/F/FAA or
installation authority. An independent numerical verifier remains necessary.
"""
from mesh.control.native_input_policy import validate as input_policy
from mesh.wire.status import DynError, DynStatus as D


MODE = 'original-native-replay-inputs-v1'
RELAY_MODE = 'relay-certified-native-replay-inputs-v2'
MAX_QUOTA = 80 << 30
MAX_CLOCK_SAMPLES = 256


def validate(run):
    input_policy(run)
    p = run.get('native_replay_inputs')
    if (type(p) is not dict or set(p) != {'v', 'mode', 'checkpoint_quota_bytes',
            'max_checkpoint_bytes', 'max_clock_samples'} or
            type(p.get('v')) is not int or
            (p['v'], p['mode']) not in ((1, MODE), (2, RELAY_MODE)) or
            any(type(p[k]) is not int for k in ('checkpoint_quota_bytes',
                'max_checkpoint_bytes', 'max_clock_samples')) or
            not 0 < p['max_checkpoint_bytes'] <= p['checkpoint_quota_bytes'] <= MAX_QUOTA or
            p['max_clock_samples'] != MAX_CLOCK_SAMPLES):
        raise DynError(D.REFUSED_POLICY, 'native replay inputs require their exact signed storage policy')
    return p


def optional(run):
    if 'native_replay_inputs' in run:
        validate(run)
