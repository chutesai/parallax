"""Offline export of actual state into bounded authenticated-source objects.

This producer never signs, initializes, trains, or installs a model. The
operator must include its inventory CID in the original signed RunObject.
Every physical blob fits the existing DynBlob.Get and committed-read cap.
"""
import os
from pathlib import Path
import secrets

from mesh.control import schema as S
from mesh.runtime.fleet_formats.tensors import TensorBytes, pack
from mesh.runtime.fleet_native_artifacts import (
    PAYLOAD_BYTES_V2, ROOT_BYTES, SLICE_BYTES, validate_export)
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


class NativeExportWriter:
    def __init__(self, put):
        require(callable(put), D.REFUSED_BINDING)
        self.put, self.payloads, self.objects = put, {}, {}

    def _put(self, raw):
        require(type(raw) is bytes and 0 < len(raw) <= S.BULK_BYTES, D.REFUSED_LIMIT)
        cid = self.put(raw)
        require(cid == ids.cid(raw), D.REFUSED_DIGEST)
        self.objects[cid] = len(raw)
        return cid

    def add(self, raw):
        require(type(raw) is bytes and 0 < len(raw) <= PAYLOAD_BYTES_V2, D.REFUSED_LIMIT)
        cid = ids.cid(raw)
        parts = [self._put(raw[i:i+SLICE_BYTES]) for i in range(0,len(raw),SLICE_BYTES)]
        index = self._put(cbor.encode(dict(v=1,cid=cid,size=len(raw),parts=parts)))
        self.payloads[cid] = len(raw), index
        return cid

    def value(self, value):
        return self.add(pack(value))

    def tensor(self, tensor):
        require(type(tensor) is TensorBytes, D.REFUSED_BINDING)
        from mesh.runtime.fleet_formats.tensors import ITEMSIZE
        width = ITEMSIZE[tensor.dtype]
        chunks = tuple(self.value(TensorBytes(tensor.dtype,(len(part)//width,),part))
            for i in range(0,len(tensor.data),4 << 20)
            for part in (tensor.data[i:i+(4 << 20)],))
        return dict(dtype=tensor.dtype,shape=tensor.shape,chunks=chunks)

    def tree(self, value, *, inline_bytes=0):
        if type(value) is TensorBytes:
            if inline_bytes and len(value.data) <= inline_bytes:
                return value
            return {'__native_tensor_v1__':self.tensor(value)}
        if type(value) is dict:
            require('__native_tensor_v1__' not in value, D.REFUSED_BINDING)
            return {k:self.tree(v, inline_bytes=inline_bytes) for k,v in value.items()}
        if type(value) in (list,tuple):
            return type(value)(self.tree(v, inline_bytes=inline_bytes) for v in value)
        return value

    def finish(self, *, run, participant_id, incarnation, capacity_class, descriptor):
        from mesh.runtime.fleet_native_objects import build
        value = dict(v=2,binding=S.binding_of(run),participant_id=participant_id,
            incarnation=incarnation,capacity_class=capacity_class,
            shape_cid=run['model']['shape_cid'],recipe_cid=run['model']['recipe_cid'],
            payloads=dict(self.payloads),descriptor=descriptor,object_index_cid=ids.cid(b''))
        # CID widths are fixed. Size the exact v2 root before writing its
        # index so a large inventory has no discarded index generation.
        if len(pack(value)) > ROOT_BYTES:
            from mesh.runtime.fleet_native_payloads import entries
            raw = pack(entries(dict(self.payloads)))
            require(len(raw) <= PAYLOAD_BYTES_V2,D.REFUSED_LIMIT)
            parts = tuple(self._put(raw[i:i+SLICE_BYTES]) for i in range(0,len(raw),SLICE_BYTES))
            value.pop('payloads')
            value.update(v=3,payload_index=dict(v=1,cid=ids.cid(raw),size=len(raw),parts=parts))
        value['object_index_cid'] = build(self.objects,self.put)
        validate_export(
            value,
            run=run,
            participant_id=participant_id,
            incarnation=incarnation,
            capacity_class=capacity_class,
            allow_class_template=(participant_id == '0' * 64 and incarnation == 1),
        )
        raw = pack(value)
        require(len(raw) <= ROOT_BYTES, D.REFUSED_LIMIT)
        return self._put(raw)


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _install(path, raw, *, sync_dir=True, source_path=None):
    """Link complete, fsynced bytes into place without replacing a concurrent publication."""
    if path.exists():
        with path.open('rb') as existing:
            require(existing.read(len(raw)+1) == raw, D.REFUSED_DIGEST)
        return
    if source_path is not None and source_path.is_file():
        try:
            os.link(source_path, path)
            with path.open('rb') as linked:
                require(linked.read(len(raw)+1) == raw, D.REFUSED_DIGEST)
            if sync_dir:
                _sync_directory(path.parent)
            return
        except FileExistsError:
            with path.open('rb') as existing:
                require(existing.read(len(raw)+1) == raw, D.REFUSED_DIGEST)
            return
        except OSError:
            pass
    temp = path.parent/('.native-export-'+secrets.token_hex(16))
    out = temp.open('xb')
    try:
        with out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(temp, path)
        except FileExistsError:
            with path.open('rb') as existing:
                require(existing.read(len(raw)+1) == raw, D.REFUSED_DIGEST)
        if sync_dir:
            _sync_directory(path.parent)
    finally:
        os.unlink(temp)


def directory_writer(directory, *, sync_dir=True, source_dir=None):
    """Immutable files for an operator's run closure, never executable paths."""
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    src = None if source_dir is None else Path(source_dir)
    def put(raw):
        cid = ids.cid(raw)
        name = cid.hex()
        _install(directory/name, raw, sync_dir=sync_dir,
                 source_path=None if src is None else src/name)
        return cid
    return NativeExportWriter(put)


def publish_run_directory(run_dir, inventory_file, objects_dir, *, now_ms, root_pubkey=None):
    """Publish the signed inventory only after its entire original closure is durable."""
    from mesh.runtime.backbone.dyn_relay.config import RelayConfig
    from mesh.runtime.fleet_native_initial import payload_bytes
    from mesh.runtime.fleet_native_objects import walk
    from mesh.runtime.fleet_native_payloads import table
    from mesh.runtime.fleet_native_registry import class_template_roots, roots
    run_dir, objects_dir = Path(run_dir), Path(objects_dir)
    plan = RelayConfig.read_plan(run_dir, now_ms, root_pubkey=root_pubkey)
    run = plan.run_object
    policy = S.POLICY_COPIES.decode((run_dir/'policy-copy.cbor').read_bytes())
    S.validate_policy_binding(policy, run, plan.run_object_env)
    max_inv = S.BULK_BYTES if S.native_max_nodes(run) > S.DEFAULT_NATIVE_MAX_NODES else S.CONTROL_BYTES
    with Path(inventory_file).open('rb') as incoming:
        inventory = incoming.read(max_inv + 1)
    require(len(inventory) <= max_inv and ids.cid(inventory) == run.get('native_exports_cid'),
            D.REFUSED_DIGEST)
    target = run_dir/'native-exports'
    output = directory_writer(target, sync_dir=False, source_dir=objects_dir)
    def fetch(cid):
        if cid == run['native_exports_cid']:
            return inventory
        with (objects_dir/cid.hex()).open('rb') as source:
            return source.read(S.BULK_BYTES+1)
    seed = run.get('native_faa_seed')
    trunk = run.get('native_trunk_model')
    staged_seed = staged_trunk = False
    def current():
        require((run_dir/'run-object.cbor').read_bytes() == plan.run_object_env, D.WRONG_RUN)
    verified_sizes = {}
    for entry, export, raw in list(roots(run, fetch)) + list(class_template_roots(run, fetch)):
        members = set()
        for cid, blob in walk(fetch, export['object_index_cid'],
                              verified_sizes=verified_sizes, members_out=members):
            require(output.put(blob) == cid, D.REFUSED_DIGEST)
        def resident(cid):
            require(cid in members, D.REFUSED_RECEIPT)
            with (target/cid.hex()).open('rb') as source:
                return source.read(S.BULK_BYTES+1)
        if export['v'] == 3:
            require(set(export['payload_index']['parts']) <= members, D.REFUSED_RECEIPT)
        payloads = table(export, resident, verify_parts=True)
        for cid in payloads:
            payload_bytes(payloads, cid, resident)
        if trunk is not None and entry['cid'] == trunk['export_cid']:
            from mesh.runtime.fleet_native_objects import checked
            from mesh.runtime.native_trunk_model import stage as stage_trunk
            layout = checked(fetch, trunk['layout_cid'])
            stage_trunk(run, raw, resident, output.put, layout=layout, boundary=current)
            if trunk['v'] in (3, 4, 5):
                from mesh.runtime.native_trunk_receiver import stage as stage_receiver
                def accepted(key):
                    return inventory if key == run['native_exports_cid'] else resident(key)
                def readback(key):
                    with (target/key.hex()).open('rb') as physical:
                        return physical.read(S.BULK_BYTES+1)
                copies = stage_receiver(run, raw, layout, fetch=accepted, put=output.put,
                                        readback=readback, boundary=current)
                _install(run_dir/'native-trunk-copies.cbor', copies)
            staged_trunk = True
        if seed is not None and entry['cid'] == seed['export_cid']:
            from mesh.runtime.native_faa_seed import stage
            stage(run, raw, resident, output.put, boundary=current)
            staged_seed = True
        require(output.put(raw) == entry['cid'], D.REFUSED_DIGEST)
    require((seed is None or staged_seed) and (trunk is None or staged_trunk), D.REFUSED_RECEIPT,
            'signed numerical origin missing from native inventory')
    # Recheck both signed bindings after copying the potentially large object tree.
    require((run_dir/'run-object.cbor').read_bytes() == plan.run_object_env, D.WRONG_RUN)
    S.validate_policy_binding(S.POLICY_COPIES.decode((run_dir/'policy-copy.cbor').read_bytes()), run, plan.run_object_env)
    # A retry can observe a concurrent link before the first publisher syncs it.
    _sync_directory(target)
    _install(run_dir/'native-export-inventory.cbor', inventory)
    _sync_directory(run_dir)
    return run['native_exports_cid']


def main():
    import argparse
    import time
    parser = argparse.ArgumentParser(description='Publish signed native model exports into a prepared relay run directory.')
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--inventory', required=True, type=Path)
    parser.add_argument('--objects', required=True, type=Path)
    args = parser.parse_args()
    cid = publish_run_directory(args.run_dir, args.inventory, args.objects, now_ms=time.time_ns()//1_000_000)
    print(cid.hex())


if __name__ == '__main__':
    main()
