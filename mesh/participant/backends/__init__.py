"""Lazy participant backend launch API; importing this package probes no device."""
from .base import benchmark_capture, hardware_argv, select_backend

__all__ = ['benchmark_capture', 'hardware_argv', 'select_backend']
