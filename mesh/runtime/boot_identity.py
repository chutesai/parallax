"""Stable boot identity even when a provider's procfs bridge is unavailable."""


def boot_id(*, sys_uuid='/proc/sys/kernel/random/boot_id',
            proc_self_ns_pid='/proc/self/ns/pid', proc1stat='/proc/1/stat',
            shm_dir='/dev/shm', mountinfo='/proc/self/mountinfo'):
    """Read the kernel UUID or a protected, namespace-bound tmpfs nonce.

    All dependencies are local so deployment readers can embed this exact
    function source. An established nonce wins if procfs later recovers.
    """
    import ctypes
    import fcntl
    import hashlib
    import os
    import re
    import secrets
    import stat
    import subprocess
    import sys
    import uuid

    if sys.platform == 'darwin' and sys_uuid == '/proc/sys/kernel/random/boot_id':
        return subprocess.check_output(['sysctl', '-n', 'kern.boottime'], text=True).strip()

    namespace = os.readlink(proc_self_ns_pid)
    if not re.fullmatch(r'pid:\[\d+\]', namespace):
        raise RuntimeError('boot identity: invalid PID namespace')
    with open(proc1stat) as source:
        fields = source.read().rsplit(')', 1)[1].split()
    start = int(fields[19])
    if start < 0:
        raise RuntimeError('boot identity: invalid PID1 start ticks')
    uid = os.getuid()
    key = hashlib.sha256(f'{namespace}:{start}:{uid}'.encode()).hexdigest()
    name = '.mesh-boot-' + key + '.nonce'
    nonce_path = os.path.join(shm_dir, name)

    def kernel_uuid():
        try:
            with open(sys_uuid) as source:
                value = source.read().strip()
            return str(uuid.UUID(value))
        except (OSError, ValueError):
            return None

    # lexists catches hostile symlinks, including dangling ones. A nonce being
    # initialized is read only after taking its per-identity initialization lock.
    existing = os.path.lexists(nonce_path)
    initial_uuid = kernel_uuid()
    if not existing and initial_uuid is not None:
        return initial_uuid
    directory = os.open(shm_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        try:
            with open(mountinfo) as source:
                mounts = source.read().splitlines()
        except OSError:
            # Linux statfs starts with a native long filesystem type. Use an
            # oversized aligned buffer so this is independent of trailing ABI.
            buffer = (ctypes.c_long * 64)()
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.fstatfs(directory, ctypes.byref(buffer)) != 0:
                raise OSError(ctypes.get_errno(), 'boot identity: fstatfs failed')
            if buffer[0] != 0x01021994:
                raise RuntimeError('boot identity: fallback requires tmpfs')
        else:
            actual = os.path.realpath(shm_dir)
            candidates = []
            for line in mounts:
                left, separator, right = line.partition(' - ')
                if not separator:
                    continue
                pieces = left.split()
                if len(pieces) < 5 or not right.split():
                    continue
                point = re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), pieces[4])
                try:
                    contains = os.path.commonpath([actual, point]) == point
                except ValueError:
                    contains = False
                if contains:
                    candidates.append((len(point), right.split()[0]))
            if not candidates or max(candidates)[1] != 'tmpfs':
                raise RuntimeError('boot identity: fallback requires tmpfs')

        def checked_open(filename, flags):
            fd = os.open(filename, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=directory)
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != uid or stat.S_IMODE(metadata.st_mode) != 0o600 or metadata.st_nlink != 1:
                os.close(fd)
                raise RuntimeError('boot identity: unsafe nonce or lock file')
            return fd

        # Separate creation from lookup. Concurrent openat(O_CREAT) on APFS
        # can return ENOENT when creations race,
        # even though the held parent fd and final lock file both exist.
        # Exclusive creation elects exactly one initializer; losers open the
        # existing inode with the same no-follow/ownership/mode checks.
        try:
            lock = checked_open(name + '.lock', os.O_RDWR | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            lock = checked_open(name + '.lock', os.O_RDWR)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                nonce = checked_open(name, os.O_RDONLY)
            except FileNotFoundError:
                # Another process may have obtained the kernel UUID during our
                # wait. A current UUID needs no fallback unless a nonce exists.
                current = kernel_uuid()
                if current is not None:
                    return current
                nonce = checked_open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
                try:
                    token = secrets.token_hex(32)
                    payload = ('mesh-boot-v1:' + token + '\n').encode()
                    offset = 0
                    while offset < len(payload):
                        written = os.write(nonce, payload[offset:])
                        if written <= 0:
                            raise RuntimeError('boot identity: incomplete nonce write')
                        offset += written
                    os.fsync(nonce)
                    os.fsync(directory)
                finally:
                    os.close(nonce)
                return 'mesh-tmpfs:' + token
            else:
                try:
                    payload = os.read(nonce, 128)
                finally:
                    os.close(nonce)
                if not re.fullmatch(b'mesh-boot-v1:[0-9a-f]{64}\n', payload):
                    raise RuntimeError('boot identity: corrupt nonce')
                return 'mesh-tmpfs:' + payload[13:-1].decode()
        finally:
            os.close(lock)
    finally:
        os.close(directory)
