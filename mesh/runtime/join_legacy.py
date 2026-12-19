"""Static production defaults; explicit dynamic mode excludes the roster path."""
import os

from mesh.wire.status import DynError, DynStatus as D


def require_legacy(env=None):
    env = os.environ if env is None else env
    dynamic = str(env.get('MESH_DYN_ENABLE', '')).lower() in ('1', 'true', 'yes', 'on')
    if dynamic:
        raise DynError(D.REFUSED_STATE, 'SSH/roster Join is unavailable with MESH_DYN_ENABLE')
