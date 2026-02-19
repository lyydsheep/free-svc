"""
svc — core library for the free-svc singing voice conversion pipeline.

Public API
----------
    from svc.preprocess import preprocess
    from svc.separate   import separate
    from svc.train      import train
    from svc.infer      import infer
    from svc.mix        import mix
"""

from svc.preprocess import preprocess
from svc.separate import separate
from svc.train import train
from svc.infer import infer
from svc.mix import mix

__all__ = ["preprocess", "separate", "train", "infer", "mix"]
