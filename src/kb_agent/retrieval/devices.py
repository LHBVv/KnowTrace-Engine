"""Where the local retrieval models run (#75): the CPU, or a CUDA GPU when configured.

The embedding device is part of the index fingerprint, because vectors computed on
another device differ in their last bits. It is therefore never chosen silently: "cuda"
without a usable GPU fails instead of falling back to the CPU, and switching an
existing library needs ``migrate``. The reranker only scores at question time, so its
device is a separate setting that leaves every index valid; the run records it.
"""

import importlib

from kb_agent.asset_verification import AssetError

DEVICES = ("cpu", "cuda")


def checked_device(name):
    """The configured device if this process can use it; never a different one."""
    if name not in DEVICES:
        raise AssetError("RETRIEVAL_DEVICE_INVALID")
    if name == "cuda":
        # torch comes with the `local` extra, which CI does not install (like chromadb).
        torch = importlib.import_module("torch")
        if not torch.cuda.is_available():
            raise AssetError("RETRIEVAL_DEVICE_UNAVAILABLE")
    return name
