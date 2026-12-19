"""Named raw-bit and tuned execution hooks, with lazy framework imports."""


def capture_tensor(tensor, *, source_spec, expected_spec):
    from .spark_native.tensors import capture_tensor as capture
    return capture(tensor, source_spec=source_spec, expected_spec=expected_spec)


def install_tensor(tensor, value, *, source_spec, expected_spec):
    from .spark_native.tensors import install_tensor as install
    return install(tensor, value, source_spec=source_spec, expected_spec=expected_spec)


def shape_config(shape_id='fine3_f7168_k10'):
    from .spark_native.optimized_recipe import shape_config as _shape_config
    return _shape_config(shape_id)


def build_model(**kwargs):
    from .spark_native.tuned import build_model as _build_model
    return _build_model(**kwargs)


def build_optimized_trunk_optimizer(*args, **kwargs):
    from .spark_native.optimized_recipe import build_optimized_trunk_optimizer as _build
    return _build(*args, **kwargs)


def native_bindings(**kwargs):
    from .spark_native.tuned import native_fine3_bindings
    return native_fine3_bindings(**kwargs)


def get_nvfp4_telemetry():
    from .spark_native.optimized_recipe import get_nvfp4_telemetry as _get
    return _get()


def reset_nvfp4_telemetry():
    from .spark_native.optimized_recipe import reset_nvfp4_telemetry as _reset
    return _reset()
