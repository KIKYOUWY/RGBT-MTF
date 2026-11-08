from fvcore.common.config import CfgNode

def get_cfg():
    from .defaults import _C
    return _C.clone()
