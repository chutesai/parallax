"""Launch kit side of the sealed scale profile (prepare, finalize, relay start).

Everything the profile selects is computed in mesh/control/scale_profile.py. This file only
carries the kit's three flags to that module and writes the result where the kit already keeps
prepared and sealed values. With no --profile flag every function here returns None or an empty
map and the kit behaves as before.
"""
from __future__ import annotations

from typing import Any

from mesh.control import scale_profile as SP


def add_arguments(parser) -> None:
    parser.add_argument('--profile', default=None, choices=(SP.PROFILE_SCALE_1K_V1, SP.PROFILE_SCALE_1K_V2),
                        help='Sealed scale profile; selects every sealed and sized value from --expected-learners')
    parser.add_argument('--expected-learners', type=int, default=0,
                        help='Expected fleet size used by the profile formulas')
    parser.add_argument('--placement', default=SP.PLACEMENT_SPEC_HOSTS, choices=SP.PLACEMENTS,
                        help='Sealed with the profile: host counts of the specification, or all trusted processes on one host')
    parser.add_argument('--native-kernels', default='',
                        help='With --profile: native kernels to seal (wire_auth, trunk_merge, head_export), pinned to '
                             'the hash of the installed in-tree library; empty seals none')
    parser.add_argument('--proof-run', action='store_true', default=False,
                        help='Required with --profile. A proof run may seal the profile; refused with --production')


def _requested(args) -> dict[str, Any] | None:
    name = getattr(args, 'profile', None)
    proof = bool(getattr(args, 'proof_run', False))
    n = int(getattr(args, 'expected_learners', 0) or 0)
    if name is None:
        if proof or n:
            raise SystemExit('REFUSED_PROOF_RUN_FLAGS: --proof-run and --expected-learners are only valid with --profile')
        return None
    if bool(getattr(args, 'production', False)):
        from mesh.control import production_policy as _PP
        row = _PP.classify_key('run.scale_profile')
        raise SystemExit(
            f'REFUSED_PROOF_RUN_PROFILE: --profile cannot be combined with --production ({row.reason})'
        )
    if not proof:
        raise SystemExit('REFUSED_PROOF_RUN_PROFILE: --profile requires --proof-run')
    try:
        return SP.derive(str(name), n, str(getattr(args, 'placement', SP.PLACEMENT_SPEC_HOSTS)))
    except SP.ScaleProfileError as exc:
        raise SystemExit(f'REFUSED_SCALE_PROFILE: {exc}') from None


def prepare_hook(args) -> dict[str, Any] | None:
    """Fix the prepare inputs the profile owns. Returns the block, or None without --profile."""
    block = _requested(args)
    args._scale_profile_block = block
    if block is None:
        return None
    sel = SP.selected_blocks(block)
    given_rc = getattr(args, 'relay_count', None)
    if given_rc is not None and int(given_rc) != int(block['relays']):
        raise SystemExit(f"REFUSED_SCALE_PROFILE: --relay-count {given_rc} differs from the profile's {block['relays']}; omit it")
    args.relay_count = int(block['relays'])
    given_mn = int(getattr(args, 'open_admission_max_nodes', 0) or 0)
    if given_mn and given_mn != int(sel['max_nodes']):
        raise SystemExit(f"REFUSED_SCALE_PROFILE: --open-admission-max-nodes {given_mn} differs from the profile's {sel['max_nodes']}; omit it")
    args.open_admission_max_nodes = int(sel['max_nodes'])
    if not (int(getattr(args, 'open_admission_validators', 0) or 0) or list(getattr(args, 'validator_pubkey_json', []) or [])):
        raise SystemExit(
            'REFUSED_SCALE_PROFILE: the profile seals open admission; give the validator keys '
            '(--validator-pubkey-json per validator host)'
        )
    if getattr(args, 'participants', None) or getattr(args, 'reserve_participants', ''):
        raise SystemExit('REFUSED_SCALE_PROFILE: the profile starts with zero learners; omit --participants and --reserve-participants')
    return block


def canon_policy_kwargs(args) -> dict[str, Any]:
    block = getattr(args, '_scale_profile_block', None)
    if block is None or int(block['grant_shards']) <= 1:
        return {}
    return {'grant_shards': int(block['grant_shards'])}


def canon_policy_extra(args) -> dict[str, Any]:
    block = getattr(args, '_scale_profile_block', None)
    if block is None:
        return {}
    return {'grant_runtime': dict(SP.GRANT_RUNTIME_SCALE_1K_V1)}


def prep_info_entry(args) -> dict[str, Any]:
    block = getattr(args, '_scale_profile_block', None)
    return {} if block is None else {SP.BLOCK_KEY: dict(block)}


def finalize_hook(args, template: dict, prep_info: dict) -> dict[str, Any] | None:
    """Write the blocks the profile selects into the finalize template. Returns the block or None."""
    prepared = prep_info.get(SP.BLOCK_KEY) if isinstance(prep_info, dict) else None
    requested = _requested(args)
    if prepared is None and requested is None:
        return None
    if prepared is None or requested is None or dict(prepared) != dict(requested):
        raise SystemExit(
            'REFUSED_SCALE_PROFILE: prepare and finalize must be given the same --profile, '
            f'--expected-learners and --proof-run (prepared={prepared!r}, finalize={requested!r})'
        )
    block = SP.validate(prepared)
    sel = SP.selected_blocks(block)
    for key in ('learner_tier', 'relay_tier_policy', 'update_guards'):
        if key in template and template[key] is not None and dict(template[key]) != sel[key]:
            raise SystemExit(f'REFUSED_SCALE_PROFILE: the template sets {key}; under a profile only the profile may')
        template[key] = dict(sel[key])
    template['max_nodes'] = int(sel['max_nodes'])
    given_homes = int(getattr(args, 'trunk_homes', 0) or 0)
    if given_homes and given_homes != int(block['trunk_homes']):
        raise SystemExit(f"REFUSED_SCALE_PROFILE: --trunk-homes {given_homes} differs from the profile's {block['trunk_homes']}; omit it")
    args.trunk_homes = int(block['trunk_homes'])
    args.experimental_learner_tier = True  # the proof-run flag is the explicit permission
    return block


def trunk_flags(block: dict[str, Any] | None) -> dict[str, Any]:
    return {} if block is None else dict(SP.TRUNK_SCALE_FLAGS_SCALE_1K_V1)


def relay_start(ro_body: dict | None, workers_str: str, relay_env: dict[str, str]) -> str:
    """Relay start: under a sealed profile the worker count and the relay's derived variables
    come from the run object; the caller's RELAY_WORKERS is not consulted."""
    sizes = SP.sealed_relay_sizes(ro_body)
    if sizes is None:
        return workers_str
    relay_env.update(SP.role_env(ro_body, 'relay'))
    return str(int(sizes[0]))


def native_kernels_hook(args, spec: dict) -> None:
    """Seal ``native_kernels`` into a profile run's ceremony spec when ``--native-kernels`` names any."""
    names = str(getattr(args, 'native_kernels', '') or '')
    if not names.strip():
        return
    from mesh.control import native_seal
    try:
        native_seal.apply_to_spec(spec, names)
    except native_seal.NativeSealError as exc:
        raise SystemExit(f'REFUSED_NATIVE_KERNELS: {exc}') from None
