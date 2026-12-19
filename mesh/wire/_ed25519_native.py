"""Optional, package-local Ed25519 math; no authority or signature cache."""
import ctypes
from pathlib import Path


def public_key_class():
    # The installed package manifest covers this exact file and library. Never
    # search the environment, working directory or system loader search path.
    path = Path(__file__).with_name('libpxp2p.dylib')
    if path.is_symlink() or not path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(path.resolve()))
        lib.mesh_ed25519_abi.argtypes = []
        lib.mesh_ed25519_abi.restype = ctypes.c_uint32
        if lib.mesh_ed25519_abi() != 1:
            return None
        new, drop, verify = lib.mesh_key_new, lib.mesh_key_drop, lib.mesh_verify
        new.argtypes, new.restype = [ctypes.c_char_p], ctypes.c_void_p
        drop.argtypes, drop.restype = [ctypes.c_void_p], None
        verify.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        verify.restype = ctypes.c_int
        # Bind the very same symbol on the already loaded package handle.
        # A short equation under a keeper lock otherwise yields to unrelated
        # Python work before the owner can perform its closing checks.
        verify_short = ctypes.PyDLL(lib._name, handle=lib._handle).mesh_verify
        verify_short.argtypes, verify_short.restype = verify.argtypes, verify.restype
    except (OSError, AttributeError):
        return None

    class PublicKey:
        __slots__ = ('_context',)

        @classmethod
        def from_public_bytes(cls, raw):
            if type(raw) is not bytes or len(raw) != 32:
                raise ValueError('Ed25519 public key must contain 32 bytes')
            context = new(raw)
            if not context:
                raise ValueError('invalid Ed25519 public key')
            key = cls()
            key._context = context
            return key

        def verify(self, signature, message):
            if (type(signature) is not bytes or len(signature) != 64
                    or type(message) is not bytes):
                raise ValueError('invalid Ed25519 signature input')
            # Bulk message hashing still runs concurrently on native workers.
            equation = verify_short if len(message) <= 4096 else verify
            if equation(self._context, signature, message, len(message)) != 1:
                raise ValueError('Ed25519 signature refused')

        def __del__(self, release=drop):
            # Keep the native function/library alive through interpreter exit.
            context = getattr(self, '_context', None)
            if context:
                self._context = None
                release(context)

    return PublicKey
