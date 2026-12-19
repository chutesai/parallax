"""Discover all sibling handler modules; import/register failures abort startup."""
import importlib
import pkgutil


def discover_handler_modules():
    return [importlib.import_module(f'{__name__}.{item.name}')
            for item in sorted(pkgutil.iter_modules(__path__), key=lambda item: item.name)]
