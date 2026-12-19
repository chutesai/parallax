"""STUB — replaced by Stage 1 packages X/Y/A/B. Small etcd JSON gateway client."""
import base64
import http.client
import json
import threading
import urllib.error
from urllib.parse import urlsplit


class EtcdUnavailable(RuntimeError):
    """No configured endpoint answered the request."""


def _b64(value):
    return base64.b64encode(value.encode() if isinstance(value, str) else value).decode()


def _compare(key, target, op, value):
    result = {'key': _b64(key), 'target': target, 'result':
              {'=': 'EQUAL', '==': 'EQUAL', '!=': 'NOT_EQUAL', '>': 'GREATER', '<': 'LESS'}.get(op, op)}
    field = {'VERSION': 'version', 'VALUE': 'value', 'MOD': 'mod_revision', 'CREATE': 'create_revision'}[target]
    result[field] = _b64(value) if target == 'VALUE' else str(value)
    return result


class Compare:
    version = staticmethod(lambda key, op, n: _compare(key, 'VERSION', op, n))
    value = staticmethod(lambda key, op, value: _compare(key, 'VALUE', op, value))
    mod_revision = staticmethod(lambda key, op, n: _compare(key, 'MOD', op, n))
    create_revision = staticmethod(lambda key, op, n: _compare(key, 'CREATE', op, n))


class Op:
    @staticmethod
    def put(key, value, lease=0):
        return {'request_put': {'key': _b64(key), 'value': _b64(value), 'lease': str(lease)}}

    @staticmethod
    def delete(key, range_end=None):
        body = {'key': _b64(key)}
        if range_end is not None:
            body['range_end'] = _b64(range_end)
        return {'request_delete_range': body}

    @staticmethod
    def get(key):
        return {'request_range': {'key': _b64(key)}}


class EtcdClient:
    """Gateway calls; ops counts every HTTP attempt, including endpoint retries."""
    def __init__(self, endpoints: list[str], timeout: float = 3.0):
        self.endpoints = list(endpoints)
        self.timeout = timeout
        self.ops = 0
        self._ops_lock = threading.Lock()
        self.ops_by_type = {}
        self._local = threading.local()

    def _post(self, path, body, endpoints=None):
        errors = []
        connections = getattr(self._local, 'connections', None)
        if connections is None:
            connections = self._local.connections = {}
        payload = json.dumps(body).encode()
        for endpoint in self.endpoints if endpoints is None else endpoints:
            # Each endpoint connection belongs to exactly one calling thread.
            conn = connections.get(endpoint)
            if conn is None:
                url = urlsplit(endpoint)
                cls = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
                conn = connections[endpoint] = cls(url.hostname, url.port, timeout=self.timeout)
            try:
                with self._ops_lock:
                    self.ops += 1
                    kind = path.removeprefix('/v3/')
                    self.ops_by_type[kind] = self.ops_by_type.get(kind, 0) + 1
                conn.request('POST', urlsplit(endpoint).path.rstrip('/') + path, payload, {'Content-Type': 'application/json'})
                response = conn.getresponse()
                # The gateway receives one keepalive ID, then closes its
                # response stream. Drain through EOF (including chunk trailer)
                # so keepalive calls can reuse this connection too.
                data = response.read()
                if response.status >= 400:
                    raise urllib.error.HTTPError(endpoint + path, response.status,
                                                 response.reason, response.headers, None)
                result = json.loads(data)
                if 'error' in result:
                    raise RuntimeError(result['error'])
                return result
            except urllib.error.HTTPError:
                raise  # Application errors do not trigger endpoint failover.
            except (TimeoutError, ConnectionError, OSError, http.client.HTTPException) as exc:
                conn.close()
                connections.pop(endpoint, None)
                errors.append(str(exc))
        raise EtcdUnavailable('; '.join(errors) or 'no endpoints')

    def get_many(self, keys):
        """Read exact keys at one revision in one gateway round trip."""
        _, responses = self.txn([], [Op.get(key) for key in keys])
        rows = []
        for response in responses:
            kvs = response['response_range'].get('kvs', [])
            kv = kvs[0] if kvs else None
            rows.append((base64.b64decode(kv.get('value', '')), int(kv['mod_revision']),
                         int(kv['version'])) if kv else (None, 0, 0))
        return rows

    def op_counts(self):
        with self._ops_lock:
            return dict(self.ops_by_type)

    def get(self, key):
        kvs = self._post('/v3/kv/range', {'key': _b64(key)}).get('kvs', [])
        if not kvs:
            return None, 0, 0
        kv = kvs[0]
        return base64.b64decode(kv.get('value', '')), int(kv['mod_revision']), int(kv['version'])

    @staticmethod
    def _prefix_request(prefix):
        raw = prefix.encode()
        end = bytearray(raw)
        while end and end[-1] == 255:
            end.pop()
        if end:
            end[-1] += 1
        return {'key': _b64(raw or b'\0'), 'range_end': _b64(bytes(end) or b'\0')}

    def count(self, prefix):
        """Count keys under a prefix without transferring their values."""
        body = {**self._prefix_request(prefix), 'count_only': True}
        return int(self._post('/v3/kv/range', body).get('count', 0))

    def range(self, prefix, *, limit=None, sort_desc=False):
        """Read a prefix, optionally limiting results or sorting keys descending."""
        body = self._prefix_request(prefix)
        if limit is not None:
            body['limit'] = str(limit)
        if sort_desc:
            body.update(sort_order='DESCEND', sort_target='KEY')
        result = self._post('/v3/kv/range', body)
        return [(base64.b64decode(kv['key']).decode(), base64.b64decode(kv.get('value', '')),
                 int(kv['mod_revision']), int(kv['version'])) for kv in result.get('kvs', [])]

    def put(self, key, value: bytes, lease: int = 0):
        return int(self._post('/v3/kv/put', Op.put(key, value, lease)['request_put'])['header']['revision'])

    def delete(self, key):
        return int(self._post('/v3/kv/deleterange', {'key': _b64(key)}).get('deleted', 0))

    def txn(self, compares, success, failure=()):
        result = self._post('/v3/kv/txn', {'compare': compares, 'success': success, 'failure': list(failure)})
        return bool(result.get('succeeded', False)), result.get('responses', [])

    def lease_grant(self, ttl: int):
        return int(self._post('/v3/lease/grant', {'TTL': str(ttl)})['ID'])

    def lease_keepalive(self, lease_id):
        return int(self._post('/v3/lease/keepalive', {'ID': str(lease_id)}).get('result', {}).get('TTL', 0))

    def lease_revoke(self, lease_id):
        self._post('/v3/lease/revoke', {'ID': str(lease_id)})

    def member_list(self):
        return self._post('/v3/cluster/member/list', {}).get('members', [])

    def status(self, endpoint):
        return self._post('/v3/maintenance/status', {}, [endpoint])

    def header_revision(self):
        return int(self._post('/v3/kv/range', {'key': _b64('\0')})['header']['revision'])
