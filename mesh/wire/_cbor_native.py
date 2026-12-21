"""Optional, manifest-covered encoding math beside this installed module."""
import ctypes
from pathlib import Path
import sys


def container_encoder(max_depth,library_name='libmesh_wire_math.dylib'):
    if sys.implementation.name != 'cpython' or sys.version_info < (3,10):
        return None
    gil_enabled=getattr(sys,'_is_gil_enabled',None)
    if gil_enabled is not None and not gil_enabled():
        return None
    path=Path(__file__).with_name(library_name)  # sealed relay_capacity.native_encoder names its own sibling
    if path.is_symlink() or not path.is_file():
        return None
    try:
        # PyDLL retains the GIL while borrowed exact-builtin values are read.
        # Resolve ONLY this package sibling; no loader/env search is allowed.
        lib=ctypes.PyDLL(str(path.resolve()))
        lib.mesh_wire_abi.argtypes=[];lib.mesh_wire_abi.restype=ctypes.c_uint32
        lib.mesh_wire_depth.argtypes=[];lib.mesh_wire_depth.restype=ctypes.c_uint32
        if lib.mesh_wire_abi()!=1 or lib.mesh_wire_depth()!=max_depth:
            return None
        encode,data,length,release=(lib.mesh_wire_encode,lib.mesh_wire_data,
            lib.mesh_wire_len,lib.mesh_wire_free)
        encode.argtypes=[ctypes.py_object];encode.restype=ctypes.c_void_p
        data.argtypes=[ctypes.c_void_p];data.restype=ctypes.c_void_p
        length.argtypes=[ctypes.c_void_p];length.restype=ctypes.c_size_t
        release.argtypes=[ctypes.c_void_p];release.restype=None
    except (OSError,AttributeError):
        return None

    def encode_container(value):
        if gil_enabled is not None and not gil_enabled():
            return None
        pointer=encode(value)
        if not pointer:
            return None
        try:return ctypes.string_at(data(pointer),length(pointer))
        finally:release(pointer)

    try:
        compare=lib.mesh_wire_matches
        compare.argtypes=[ctypes.py_object,ctypes.py_object]
        compare.restype=ctypes.c_int
    except AttributeError:
        return encode_container  # Original ABI-1 libraries remain usable.

    def matches(value,raw):
        if gil_enabled is not None and not gil_enabled():return None
        result=compare(value,raw)
        return bool(result) if result in (0,1) else None

    encode_container.matches=matches
    try:
        projection=lib.mesh_wire_iarray
        projection.argtypes=[ctypes.py_object,ctypes.py_object]
        projection.restype=ctypes.c_int
    except AttributeError:
        return encode_container

    def iarray(elements,fields):
        if gil_enabled is not None and not gil_enabled():return None
        result=projection(elements,fields)
        return result if result in (0,1,2,3) else None

    encode_container.iarray=iarray
    try:
        scalars=lib.mesh_wire_scalar_fields
        scalars.argtypes=[ctypes.py_object,ctypes.py_object]
        scalars.restype=ctypes.c_int
    except AttributeError:
        return encode_container

    def scalar_fields(value,plan):
        if gil_enabled is not None and not gil_enabled():return False
        return scalars(value,plan)==1

    encode_container.scalar_fields=scalar_fields
    try:
        typed = lib.mesh_wire_typed_matches
        typed.argtypes = [ctypes.py_object, ctypes.py_object]
        typed.restype = ctypes.c_int
    except AttributeError:
        pass
    else:
        def typed_matches(value, raw):
            return (gil_enabled is None or gil_enabled()) and typed(value, raw) == 1

        encode_container.typed_matches = typed_matches
    try:
        copy_tree = lib.mesh_wire_copy_profile
        copy_tree.argtypes = [ctypes.py_object, ctypes.py_object]
        copy_tree.restype = ctypes.c_int
    except AttributeError:
        pass
    else:
        def copy_profile(value):
            if gil_enabled is not None and not gil_enabled():
                return None
            result = []
            return result[0] if copy_tree(value, result) else None

        encode_container.copy_profile = copy_profile

    try:
        size = lib.mesh_wire_encoded_size
        size.argtypes = [ctypes.py_object]
        size.restype = ctypes.c_ssize_t
    except AttributeError:
        pass
    else:
        def encoded_size(value):
            if gil_enabled is not None and not gil_enabled():
                return None
            result = size(value)
            return result if result >= 0 else None

        encode_container.encoded_size = encoded_size

    try:
        peak = lib.mesh_wire_float_peak
        peak.argtypes = [ctypes.py_object]
        peak.restype = ctypes.c_double
        squares = lib.mesh_wire_float_squares
        squares.argtypes = [ctypes.py_object, ctypes.c_int]
        squares.restype = ctypes.c_void_p
    except AttributeError:
        return encode_container

    def float_peak(value):
        if gil_enabled is not None and not gil_enabled():
            return None
        result = peak(value)
        return result if result >= 0 else None

    def float_squares(value, exponent):
        if gil_enabled is not None and not gil_enabled():
            return None
        pointer = squares(value, exponent)
        if not pointer:
            return None
        try:
            return ctypes.string_at(data(pointer), length(pointer))
        finally:
            release(pointer)

    encode_container.float_peak = float_peak
    encode_container.float_squares = float_squares
    return encode_container
