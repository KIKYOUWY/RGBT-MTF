import inspect
import torch
from detectron2.utils.env import TORCH_VERSION
try:
    from torch.fx._symbolic_trace import is_fx_tracing as is_fx_tracing_current
    tracing_current_exists = True
except ImportError:
    tracing_current_exists = False
try:
    from torch.fx._symbolic_trace import _orig_module_call
    tracing_legacy_exists = True
except ImportError:
    tracing_legacy_exists = False

@torch.jit.ignore
def is_fx_tracing_legacy() -> bool:

    return torch.nn.Module.__call__ is not _orig_module_call

def is_fx_tracing() -> bool:

    if torch.jit.is_scripting():
        return False
    if TORCH_VERSION >= (1, 10) and tracing_current_exists:
        return is_fx_tracing_current()
    elif tracing_legacy_exists:
        return is_fx_tracing_legacy()
    else:
        return False

def assert_fx_safe(condition: bool, message: str) -> torch.Tensor:

    if torch.jit.is_scripting() or is_fx_tracing():
        return torch.zeros(1)
    return _do_assert_fx_safe(condition, message)

def _do_assert_fx_safe(condition: bool, message: str) -> torch.Tensor:
    try:
        if isinstance(condition, str):
            caller_frame = inspect.currentframe().f_back
            torch._assert(eval(condition, caller_frame.f_globals, caller_frame.f_locals), message)
            return torch.ones(1)
        else:
            torch._assert(condition, message)
            return torch.ones(1)
    except torch.fx.proxy.TraceError as e:
        print('Found a non-FX compatible assertion. Skipping the check. Failure is shown below' + str(e))
