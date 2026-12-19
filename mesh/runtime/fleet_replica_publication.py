"""Publish one original handle to its independently authenticated physical replicas."""
import time

from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.fleet_cpu_bootstrap import InitialPublication
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D, SUCCESS


class ReplicatedPublication(InitialPublication):
    def _publish_action(self, action):
        kind, body, peers = action
        if not isinstance(peers, tuple):
            return super()._publish_action(action)
        from mesh.participant.session import RETRYABLE
        if kind == 'ack' and body['kind'] == 'fold':
            expected = None
        elif kind == 'upload' and body['kind'] == 'block-state-pages':
            # DynBlob normalizes only multi-frame streams into a page batch.
            cids = list(body['cids']) if 'cids' in body else [ids.cid(raw) for raw in body['pages']]
            expected = cbor.encode(dict(cid=cids[0]) if len(cids) == 1 else dict(cids=cids))
        elif kind == 'upload' and body['kind'] == 'cpu-contribution':
            expected = cbor.encode(dict(cids=[ids.cid(body['signed']), ids.cid(body['payload'])]))
        elif kind == 'upload' and body['kind'] == 'evl-frame':
            expected = cbor.encode(dict(cid=ids.cid(body['frame'])))
        else:
            raise DynError(D.REFUSED_BINDING)

        def verify_reply(peer, reply):
            if expected is not None:
                require(reply['body'] == expected, D.REFUSED_DIGEST)
            else:
                receipt = E.DURABILITY.decode(envelope.verify('durability-receipt',
                    reply['body'], ids.pubkey_from_peer_id(peer)).body_bytes)
                require(receipt['replica'] == peer, D.REFUSED_RECEIPT)

        v = self.value
        deadline = self._prepare_pending(action)
        replies = v['reply'] or [b''] * len(peers)
        require(type(replies) is list and len(replies) == len(peers), D.REFUSED_RECEIPT)
        # A previously confirmed group can finish local cleanup after its
        # send window. Any missing replica still spends the original window.
        retire_deadline = None if all(replies) else deadline
        retryable = (*RETRYABLE, D.HEAD_BELOW_FLOOR, D.HEAD_STALE)
        while missing := [i for i, raw in enumerate(replies) if not raw]:
            require(time.monotonic() < deadline, D.UNKNOWN_COMMIT)
            try:
                batch = self.fleet.send_many(v['pending'], peer_ids=[peers[i] for i in missing])
            except DynError as exc:
                if exc.status not in retryable or time.monotonic() >= deadline:
                    raise
            else:
                require(type(batch) is list and len(batch) == len(missing), D.REFUSED_RECEIPT)
                terminal = []
                for i, reply in zip(missing, batch):
                    status = D(reply['status'])
                    if status in SUCCESS:
                        verify_reply(peers[i], reply)
                        replies[i] = cbor.encode(reply)
                    elif status not in retryable:
                        terminal.append(status)
                # The supervisor also settles each physical peer durably. A
                # lost batch reply can only replay this same handle and budget.
                # Persist partial progress immediately; when all peers succeed
                # in one round, the retire+advance save right below commits atomically.
                v['reply'] = replies
                if terminal or any(not raw for raw in replies):
                    self.save()
                if terminal:
                    raise DynError(terminal[0])
            if any(not raw for raw in replies):
                time.sleep(min(.02, max(0, deadline-time.monotonic())))
        receipts = []
        for peer, raw in zip(peers, replies):
            reply = cbor.decode(raw)
            require(D(reply['status']) in SUCCESS, D.REFUSED_RECEIPT)
            verify_reply(peer, reply)
            if kind == 'ack':
                receipts.append(reply['body'])
        self.fleet.retire(v['pending'], deadline=retire_deadline)
        v.update(index=v['index']+len(peers), receipts=v['receipts']+receipts, pending=b'', deadline=b'', reply=b'')
        self.save()
