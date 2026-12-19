"""Shared exact-state structural constants and refusals; no device imports."""
from mesh.wire.status import DynError, DynStatus as D


def require(ok, detail, status=D.RECORD_REJECTED):
    if not ok:
        raise DynError(status, detail)


OPT_ROWS = ('steps', 'rewarm_lengths', 'rewarm_token_starts', 'rewarm_token_lengths',
            '_adapter_master_generations', '_window_pending_credit')
