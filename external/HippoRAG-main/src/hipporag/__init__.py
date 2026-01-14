# Keep __init__ lightweight to avoid heavy imports at package import time.

__all__ = ["HippoRAG"]

def __getattr__(name):
    if name == "HippoRAG":
        from .HippoRAG import HippoRAG
        return HippoRAG
    raise AttributeError(name)
