"""CID-pinned, operator-signed ASN prefix snapshots; no network fallback.

The registered B1 domain `admission-asn` binds the exact current OperatorCert.
Missing or stale source produces rate backpressure, never a bypass.
Snapshot/cache bounds and lifetime are committed by the snapshot's signed CID.
"""
from __future__ import annotations

from collections import OrderedDict
import ipaddress
import threading

from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D


DOMAIN = 'admission-asn'


def source_cid(source):
    try:
        if type(source) is not str or not source.startswith('cid:'):
            raise ValueError('source CID')
        value = bytes.fromhex(source[4:])
        if not ids.is_cid(value) or source != 'cid:' + value.hex():
            raise ValueError('source CID')
        return value
    except ValueError:
        raise DynError(D.REFUSED_POLICY, 'ASN source must pin a canonical signed snapshot CID') from None


class ASNSource:
    def __init__(self, signed_snapshot, *, settings, operator_certificate, trust_store):
        if (type(signed_snapshot) is not bytes or len(signed_snapshot) > settings.max_value_bytes
                or ids.cid(signed_snapshot) != source_cid(settings.asn_source)):
            raise DynError(D.REFUSED_POLICY, 'ASN snapshot bytes/CID')
        if DOMAIN not in envelope.SIGNED_RECORDS:
            raise DynError(D.REFUSED_POLICY, 'wire admission-asn domain not mounted')
        verified = trust_store.verify_asn_snapshot(signed_snapshot,
            operator_certificate=operator_certificate, max_size=settings.max_value_bytes)
        op = trust_store.verify_operator(operator_certificate)
        body = verified.body
        expected = {'v', *settings.binding, 'operator_id', 'operator_certificate_cid',
                    'not_before_unix_ms', 'expiry_unix_ms', 'prefix_bound', 'cache_bound', 'prefixes'}
        if (body.keys() != expected or type(body['v']) is not int or body['v'] != 1
                or any(body[k] != v for k, v in settings.binding.items())
                or body['operator_id'] != op.body['operator_id']
                or body['operator_certificate_cid'] != ids.cid(operator_certificate)):
            raise DynError(D.REFUSED_BINDING, 'ASN snapshot operator/run binding')
        for key in ('prefix_bound', 'cache_bound'):
            if type(body[key]) is not int or not 0 < body[key] <= settings.max_value_bytes:
                raise DynError(D.RECORD_REJECTED, 'ASN snapshot ' + key)
        if type(body['prefixes']) is not list or len(body['prefixes']) > body['prefix_bound']:
            raise DynError(D.RECORD_REJECTED, 'ASN snapshot prefix bound')
        self._prefixes = {4: {}, 6: {}}
        seen = set()
        for row in body['prefixes']:
            try:
                if type(row) is not dict or row.keys() != {'prefix', 'asn'} or type(row['prefix']) is not str:
                    raise ValueError('prefix row')
                network = ipaddress.ip_network(row['prefix'], strict=True)
                if str(network) != row['prefix'] or row['prefix'] in seen:
                    raise ValueError('noncanonical/duplicate prefix')
                if (type(row['asn']) is not str or not row['asn'].isascii()
                        or not row['asn'].isdecimal() or len(row['asn']) > 10
                        or not 0 < int(row['asn']) < 1 << 32 or str(int(row['asn'])) != row['asn']):
                    raise ValueError('ASN')
            except (ValueError, TypeError):
                raise DynError(D.RECORD_REJECTED, 'invalid ASN prefix mapping') from None
            seen.add(row['prefix'])
            self._prefixes[network.version].setdefault(network.prefixlen, {})[int(network.network_address)] = row['asn']
        self._lengths = {v: sorted(t, reverse=True) for v, t in self._prefixes.items()}
        self._body, self._op, self._trust = body, op, trust_store
        self._cache, self._lock = OrderedDict(), threading.Lock()
        self._check_live()

    def _check_live(self):
        self._trust.receipt_time_live(self._op.body)
        if self._trust.is_revoked(self._op) is not False:
            raise DynError(D.REVOKED, 'ASN snapshot operator revoked')
        try:
            self._trust.receipt_time_live(self._body)
        except DynError as exc:
            if exc.status == D.EXPIRED:
                raise DynError(D.HEAD_STALE, 'ASN snapshot expired') from None
            raise

    @property
    def cache_size(self):
        with self._lock:
            return len(self._cache)

    def __call__(self, address):
        # Recheck time/current CRL even on cache hits. Cache contains lookup
        # results only; it never contains an authorization or a positive lease.
        self._check_live()
        try:
            ip = ipaddress.ip_address(address)
        except (ValueError, TypeError):
            raise DynError(D.RECORD_REJECTED, 'ASN lookup IP') from None
        if ip.version == 6 and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        label = ip.version, int(ip)
        with self._lock:
            if label in self._cache:
                self._cache.move_to_end(label)
                return self._cache[label]
            bits = ip.max_prefixlen
            result = None
            for length in self._lengths[ip.version]:
                network = (int(ip) >> (bits-length)) << (bits-length)
                result = self._prefixes[ip.version][length].get(network)
                if result is not None:
                    break
            self._cache[label] = result
            if len(self._cache) > self._body['cache_bound']:
                self._cache.popitem(last=False)
            return result
