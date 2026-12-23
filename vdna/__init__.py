"""vdna: Python SDK and zero-dependency HTTP server for the native C++/CUDA vdna engine."""

from .client import VDnaClient, VDnaLocalWorker, find_vdna_binary
from .pool import VDnaWorkerPool, detect_gpu_ids, parse_gpu_spec

__all__ = [
    "VDnaClient",
    "VDnaLocalWorker",
    "VDnaWorkerPool",
    "detect_gpu_ids",
    "find_vdna_binary",
    "parse_gpu_spec",
]
__version__ = "0.1.0"
