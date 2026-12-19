"""RunObject opt-in for bounded transport of the original canonical N state bytes."""
from mesh.wire.status import DynError, DynStatus as D


PAGE_BYTES = 512 << 10
MAX_STATE_BYTES = 257 << 20
MODE = 'canonical-faa-pages-v1'
SAMPLE_MODE = 'canonical-faa-pages-with-g-samples-v2'
WORK_MODE = 'canonical-faa-pages-with-accepted-work-v3'
ROUND_MODE = 'canonical-faa-pages-with-round-history-v4'
ANCHOR_MODE = 'canonical-faa-pages-with-checkpoint-anchors-v5'
MOUNT_MODE = 'assign-next-verifier-before-work-v1'


def assigned_before_work(run):
    if 'native_faa_mount' not in run:
        return False
    mount = run['native_faa_mount']
    paging, initialization = run.get('native_faa_paging'), run.get('native_initialization')
    if (type(mount) is not dict or type(mount.get('v')) is not int or
            mount != {'v': 1, 'mode': MOUNT_MODE} or type(paging) is not dict or not checkpoint_anchors(run) or
            type(initialization) is not dict or initialization.get('v') != 3):
        raise DynError(D.REFUSED_POLICY, 'early FAA assignment requires signed initialization and checkpoint anchors')
    return True


def round_history(run):
    return run.get('native_faa_paging', {}).get('v') in (4, 5)


def checkpoint_anchors(run):
    return run.get('native_faa_paging', {}).get('v') == 5


def checkpoint_samples(run):
    value = run.get('native_faa_paging') if type(run) is dict else None
    return type(value) is dict and type(value.get('v')) is int and value['v'] in (2, 3, 4, 5)


def accepted_work(run):
    return checkpoint_samples(run) and run['native_faa_paging']['v'] in (3, 4, 5)


def productive_version(run, version):
    """Version one belongs to v3 and v4. Signed round history is required for later rounds."""
    if (not accepted_work(run) or type(version) is not int or not 1 <= version < (1 << 64) - 1
            or (version != 1 and not round_history(run))):
        raise DynError(D.REFUSED_POLICY, 'FAA round outside the signed paging policy')
    return version


def work_certificate_schema(run):
    from mesh.control import schema as S
    return S.NATIVE_FAA_WORK_CERT_V2 if accepted_work(run) else S.NATIVE_FAA_WORK_CERT


def validate(run):
    if type(run) is not dict or type(run.get('state_paging')) is not dict:
        raise DynError(D.REFUSED_POLICY, 'native FAA pages require signed owner state paging')
    from mesh.control.native_state_policy import validate as state_policy
    from mesh.control import schema as S
    state_policy(run['state_paging'], run)
    value = run.get('native_faa_paging')
    if (run.get('execution_profile') != 'production' or not S.is_native_owner_layout(run)
            or type(value) is not dict or set(value) != {'v', 'mode', 'page_bytes', 'max_state_bytes'}
            or type(value['v']) is not int or (value['v'], value['mode']) not in ((1, MODE), (2, SAMPLE_MODE), (3, WORK_MODE), (4, ROUND_MODE), (5, ANCHOR_MODE))
            or type(value['page_bytes']) is not int or value['page_bytes'] != PAGE_BYTES
            or type(value['max_state_bytes']) is not int or not 0 < value['max_state_bytes'] <= MAX_STATE_BYTES):
        raise DynError(D.REFUSED_POLICY, 'invalid signed native FAA paging policy')
    if value['v'] in (2, 3, 4, 5):
        from mesh.control.native_checkpoint_policy import SOURCE_POLICY
        if (run.get('native_checkpoints') != SOURCE_POLICY or
                run.get('native_faa_backward') != {'v': 3, 'mode': 'native-faa-document-sums-v3'}):
            raise DynError(D.REFUSED_POLICY, 'replicated FAA samples require G checkpoint sources and document sums')
    return value


def basis_required(run):
    return run.get('native_faa_backward', {}).get('v') in (2, 3, 4)


def basis_records(records):
    from mesh.control.native_faa_seed import NAMES
    from mesh.wire import ids
    if type(records) is not dict or set(records) != set(NAMES) or not all(ids.is_cid(cid) for cid in records.values()):
        raise DynError(D.REFUSED_BINDING, 'both original canonical FAA record IDs are required')
    return records


def optional(run):
    assigned_before_work(run)
    if 'native_faa_paging' in run:
        validate(run)
    if 'native_faa_seed' in run:
        from mesh.control.native_faa_seed import validate as seed
        seed(run)
    if 'native_faa_backward' in run:
        from mesh.control.native_replay_policy import validate as replay
        capture = run['native_faa_backward']
        if (type(capture) is not dict or type(capture.get('v')) is not int
                or capture not in ({'v': 1, 'mode': 'native-faa-optimizer-input-v1'},
                                   {'v': 2, 'mode': 'native-faa-installed-basis-v2'},
                                   {'v': 3, 'mode': 'native-faa-document-sums-v3'})
                or (capture['v'] in (2, 3, 4) and run.get('native_faa_seed', {}).get('v') != 2)
                or not S.is_native_owner_layout(run) or replay(run)['v'] != 2):
            raise DynError(D.REFUSED_POLICY, 'native FAA backward requires the signed owner layout and certified replay archive')
