"""A small TPM 2.0 command client for the learner side of the ``measured-tpm`` attestation class.

It speaks raw TPM 2.0 commands over one of two transports that carry the SAME bytes:
  - the kernel resource manager device of a real TPM (``/dev/tpmrm0``), and
  - the TCP protocol of the TCG reference simulator (``tpm_server``), used by tests and by the CPU kit.

Only what attestation needs is here: the endorsement key and an attestation key as primary keys of the
endorsement hierarchy (both are re-derived from the TPM's endorsement seed each boot, so nothing is stored),
PCR read and extend, quote, and credential activation. It needs no TPM software stack on the machine.
"""
from __future__ import annotations

import os
import socket
import struct
from typing import Iterable, Sequence

from mesh.control import attestation_tpm as T

TPM_ST_NO_SESSIONS = 0x8001
TPM_ST_SESSIONS = 0x8002
TPM_RH_OWNER = 0x40000001
TPM_RH_NULL = 0x40000007
TPM_RS_PW = 0x40000009
TPM_RH_ENDORSEMENT = 0x4000000B
CC_STARTUP = 0x144
CC_ACTIVATE_CREDENTIAL = 0x147
CC_POLICY_SECRET = 0x151
CC_QUOTE = 0x158
CC_FLUSH_CONTEXT = 0x165
CC_START_AUTH_SESSION = 0x176
CC_PCR_READ = 0x17E
CC_PCR_EXTEND = 0x182
CC_CREATE_PRIMARY = 0x131
CC_NV_READ_PUBLIC = 0x169
CC_NV_READ = 0x14E
RC_INITIALIZE = 0x100
NV_EK_CERT_RSA = 0x01C00002


class TpmError(Exception):
    def __init__(self, rc: int, what: str) -> None:
        super().__init__(f"TPM command {what} failed with response code 0x{rc:08x}")
        self.rc = rc


class _DeviceTransport:
    def __init__(self, path: str) -> None:
        self.fd = os.open(path, os.O_RDWR)

    def transmit(self, cmd: bytes) -> bytes:
        os.write(self.fd, cmd)
        return os.read(self.fd, 8192)

    def close(self) -> None:
        os.close(self.fd)


class _SimulatorTransport:
    """The reference simulator's TCP framing (TpmTcpProtocol.h): command port and platform port + 1."""

    def __init__(self, host: str, port: int, *, power_on: bool) -> None:
        self.host, self.port = host, int(port)
        if power_on:
            plat = socket.create_connection((host, self.port + 1), timeout=10)
            try:
                for signal in (1, 11):  # POWER_ON, NV_ON
                    plat.sendall(struct.pack(">I", signal))
                    self._recv(plat, 4)
            finally:
                plat.close()
        self.sock = socket.create_connection((host, self.port), timeout=30)

    @staticmethod
    def _recv(sock: socket.socket, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("TPM simulator closed the connection")
            buf += chunk
        return buf

    def transmit(self, cmd: bytes) -> bytes:
        self.sock.sendall(struct.pack(">IBI", 8, 0, len(cmd)) + cmd)  # SEND_COMMAND, locality 0
        size = struct.unpack(">I", self._recv(self.sock, 4))[0]
        resp = self._recv(self.sock, size)
        self._recv(self.sock, 4)
        return resp

    def close(self) -> None:
        try:
            self.sock.sendall(struct.pack(">I", 20))  # SESSION_END
        except OSError:
            pass
        self.sock.close()


def _pw_auth(auth: bytes = b"") -> bytes:
    return struct.pack(">IHB", TPM_RS_PW, 0, 0) + T.tpm2b(auth)


class Tpm:
    """One open TPM. ``Tpm.open("device:/dev/tpmrm0")`` or ``Tpm.open("sim:127.0.0.1:2321")``."""

    def __init__(self, transport) -> None:
        self.t = transport

    @classmethod
    def open(cls, target: str, *, power_on: bool = False) -> "Tpm":
        if target.startswith("device:"):
            return cls(_DeviceTransport(target[len("device:"):]))
        if target.startswith("sim:"):
            host, _, port = target[len("sim:"):].rpartition(":")
            tpm = cls(_SimulatorTransport(host or "127.0.0.1", int(port), power_on=power_on))
            if power_on:
                tpm.startup()
            return tpm
        raise ValueError("TPM target must be device:<path> or sim:<host>:<port>")

    def close(self) -> None:
        self.t.close()

    # ---- framing
    def _run(self, cc: int, handles: Sequence[int], auths: Sequence[bytes], params: bytes, *, what: str,
             ok: Iterable[int] = (0,)) -> T.Reader:
        body = b"".join(struct.pack(">I", h) for h in handles)
        if auths:
            area = b"".join(auths)
            body += struct.pack(">I", len(area)) + area
        body += params
        tag = TPM_ST_SESSIONS if auths else TPM_ST_NO_SESSIONS
        resp = self.t.transmit(struct.pack(">HII", tag, 10 + len(body), cc) + body)
        r = T.Reader(resp, what=what)
        _rtag, _size, rc = r.u16(), r.u32(), r.u32()
        if rc not in tuple(ok):
            raise TpmError(rc, what)
        return r

    # ---- commands
    def startup(self) -> None:
        self._run(CC_STARTUP, (), (), struct.pack(">H", 0), what="Startup", ok=(0, RC_INITIALIZE))

    def flush(self, handle: int) -> None:
        self._run(CC_FLUSH_CONTEXT, (), (), struct.pack(">I", handle), what="FlushContext")

    def create_primary(self, hierarchy: int, template: bytes) -> tuple[int, bytes, bytes]:
        """Returns (handle, TPMT_PUBLIC, name)."""
        params = (T.tpm2b(T.tpm2b(b"") + T.tpm2b(b"")) + T.tpm2b(template) + T.tpm2b(b"")
                  + struct.pack(">I", 0))
        r = self._run(CC_CREATE_PRIMARY, (hierarchy,), (_pw_auth(),), params, what="CreatePrimary")
        handle = r.u32()
        r.u32()
        public = r.tpm2b()
        r.tpm2b()  # creation data
        r.tpm2b()  # creation hash
        r.u16(), r.u32(), r.tpm2b()  # creation ticket
        name = r.tpm2b()
        return handle, public, name

    def create_ek(self) -> tuple[int, bytes, bytes]:
        return self.create_primary(TPM_RH_ENDORSEMENT, T.rsa_ek_template())

    def create_ak(self) -> tuple[int, bytes, bytes]:
        return self.create_primary(TPM_RH_ENDORSEMENT, T.ecc_ak_template())

    def pcr_extend(self, index: int, digest: bytes, *, alg: int = T.TPM_ALG_SHA256) -> None:
        params = struct.pack(">IH", 1, alg) + bytes(digest)
        self._run(CC_PCR_EXTEND, (int(index),), (_pw_auth(),), params, what="PCR_Extend")

    def pcr_read(self, indices: Iterable[int], *, alg: int = T.TPM_ALG_SHA256) -> dict[int, bytes]:
        want = sorted(set(int(i) for i in indices))
        out: dict[int, bytes] = {}
        while want:
            r = self._run(CC_PCR_READ, (), (), T.pcr_selection(alg, want), what="PCR_Read")
            r.u32()
            got = [i for _alg, idx in T.parse_pcr_selection(r) for i in idx]
            n = r.u32()
            if not got or n != len(got):
                raise TpmError(0, "PCR_Read returned no digests")
            for i in got:
                out[i] = r.tpm2b()
            want = [i for i in want if i not in out]
        return out

    def quote(self, ak_handle: int, nonce: bytes, pcrs: Iterable[int], *, alg: int = T.TPM_ALG_SHA256) -> tuple[bytes, bytes]:
        """Returns (TPMS_ATTEST bytes, TPMT_SIGNATURE bytes)."""
        params = T.tpm2b(nonce) + struct.pack(">H", T.TPM_ALG_NULL) + T.pcr_selection(alg, pcrs)
        r = self._run(CC_QUOTE, (ak_handle,), (_pw_auth(),), params, what="Quote")
        size = r.u32()
        start = r.p
        attest = r.tpm2b()
        signature = r.d[r.p:start + size]
        return attest, signature

    def activate_credential(self, ak_handle: int, ek_handle: int, credential_blob: bytes, encrypted_secret: bytes) -> bytes:
        """Open a credential made for (this endorsement key, this attestation key's name)."""
        r = self._run(CC_START_AUTH_SESSION, (TPM_RH_NULL, TPM_RH_NULL), (),
                      T.tpm2b(os.urandom(16)) + T.tpm2b(b"") + struct.pack(">B", 1)
                      + struct.pack(">H", T.TPM_ALG_NULL) + struct.pack(">H", T.TPM_ALG_SHA256),
                      what="StartAuthSession")
        session = r.u32()
        try:
            self._run(CC_POLICY_SECRET, (TPM_RH_ENDORSEMENT, session), (_pw_auth(),),
                      T.tpm2b(b"") + T.tpm2b(b"") + T.tpm2b(b"") + struct.pack(">i", 0), what="PolicySecret")
            policy_auth = struct.pack(">IHB", session, 0, 1) + T.tpm2b(b"")
            r = self._run(CC_ACTIVATE_CREDENTIAL, (ak_handle, ek_handle), (_pw_auth(), policy_auth),
                          T.tpm2b(credential_blob) + T.tpm2b(encrypted_secret), what="ActivateCredential")
            r.u32()
            return r.tpm2b()
        finally:
            try:
                self.flush(session)
            except Exception:
                pass

    def read_ek_certificate(self, index: int = NV_EK_CERT_RSA) -> bytes:
        """The endorsement certificate the manufacturer stored in the TPM (DER), read with owner authorisation."""
        r = self._run(CC_NV_READ_PUBLIC, (index,), (), b"", what="NV_ReadPublic")
        pub = T.Reader(r.tpm2b(), what="TPMS_NV_PUBLIC")
        pub.u32(), pub.u16(), pub.u32(), pub.tpm2b()
        size = pub.u16()
        out = b""
        while len(out) < size:
            n = min(512, size - len(out))
            r = self._run(CC_NV_READ, (TPM_RH_OWNER, index), (_pw_auth(),), struct.pack(">HH", n, len(out)),
                          what="NV_Read")
            r.u32()
            out += r.tpm2b()
        return out
