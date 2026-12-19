"""Route the restored original rank's two cold F ACKs to the placement election."""
from contextlib import closing

from mesh.control import schema as S
from mesh.control.native_trunk_model import validate
from mesh.runtime.fleet_native_faa_publish import ElectedNativePublication
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trunk_replication import receipt_body
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


class TrunkPublication(ElectedNativePublication):
    def __init__(self, bootstrap, frag, effect):
        policy = validate(bootstrap.inputs.run_object)
        run = bootstrap.inputs.run_object
        require(type(effect) is dict and set(effect) == {'run_object_cid','export_cid','frag','term','version',
                'model_cid','state_pages_cid','state_cid','rank_digests'}
                and effect['run_object_cid'] == ids.cid(S.RUN_OBJECTS.encode(run))
                and (effect['term'], effect['version']) == (1, 0)
                and all(ids.is_cid(effect[k]) for k in ('model_cid', 'state_pages_cid', 'state_cid'))
                and type(effect['rank_digests']) is list and len(effect['rank_digests']) == 1
                and type(effect['rank_digests'][0]) is bytes and len(effect['rank_digests'][0]) == 32,
                D.REFUSED_BINDING)
        model = effect['model_cid']
        self.measured = effect
        require(effect['frag'] == frag and effect['export_cid'] == bootstrap.source, D.REFUSED_BINDING)
        require(policy['v'] in (3, 4, 5) and bootstrap.source == policy['export_cid'] and ids.is_cid(model),
                D.REFUSED_BINDING)
        super().__init__(bootstrap, f'.native-trunk-{frag}.sqlite',
                         dict(layout='native-trunk-publication-v1', frag=frag, model_cid=model))

        try:
            if self.value is not None:
                stored = self.value['receipts']
                require(type(stored) is list and len(stored) <= 2 <= len(self.value['peers'])
                        and len(stored) == min(self.value['index'], 2), D.REFUSED_RECEIPT)
                domains = [self.check_copy(peer, raw)['failure_domain']
                           for peer, raw in zip(self.value['peers'], stored)]
                require(len(domains) == len(set(domains)), D.REFUSED_RECEIPT)
        except BaseException:
            self.close()
            raise

    def _action(self):
        index = self.value['index']
        origin = dict(frag=self.identity['frag'], source=self.identity['source'])
        if index < 2:
            return 'ack', dict(origin, kind='native-trunk-initial-copy'), self.value['peers'][index]
        if index == 2:
            return 'import', dict(origin, kind='native-trunk-initial-install', receipts=self.value['receipts']), None
        return None

    def consume_reply(self, kind, body, reply):
        self.budget.check()
        if kind == 'import':
            value = cbor.decode(reply['body'])
            require(type(value) is dict and set(value) == {'revision'} and type(value['revision']) is int
                    and value['revision'] > 0, D.REFUSED_RECEIPT)
            return
        peer = self.value['peers'][self.value['index']]
        row = self.check_copy(peer, reply['body'])
        if self.value['receipts']:
            first = self.check_copy(self.value['peers'][0], self.value['receipts'][0])
            require(first['failure_domain'] != row['failure_domain'], D.REFUSED_RECEIPT)

    def check_copy(self, peer, raw):
        from mesh.runtime.backbone.dyn_handlers.publication import DURABILITY
        row = DURABILITY.validate(envelope.verify('durability-receipt', raw, ids.pubkey_from_peer_id(peer)).body)
        require(row == receipt_body(self.run, self.measured, peer, row['failure_domain']), D.REFUSED_RECEIPT,
                'replica receipt differs from the originating physical trunk receiver')
        return row


def publish(bootstrap, fragments):
    require(type(fragments) is tuple and fragments
            and all(type(e) is dict and e.get('frag') == i for i,e in enumerate(fragments)), D.REFUSED_BINDING)
    observation = bootstrap.check()
    if observation['run_status'] == 'TRAINING':
        require(not bootstrap.fleet.pending(), D.UNKNOWN_COMMIT)
        head = observation['source_head_cid']
        for expected in fragments:
            value = bootstrap.request('NativeSourceRead', dict(v=5, source=bootstrap.source, frag=expected['frag']))
            require(value == dict(source_head_cid=head, effect=expected), D.REFUSED_DIGEST,
                    'released F receiver differs from the restored physical rank')
        require(bootstrap.check()['source_head_cid'] == head, D.HEAD_BELOW_FLOOR)
        return
    for frag, effect in enumerate(fragments):
        with closing(TrunkPublication(bootstrap, frag, effect)) as publication:
            publication.publish(None)
