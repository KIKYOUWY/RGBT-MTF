import platform
import torch
import torchvision
import numpy as np
from tabulate import tabulate


def collect_env_info():
    rows = [("Python", platform.python_version()), ("Platform", platform.platform()),
            ("PyTorch", torch.__version__), ("torchvision", torchvision.__version__),
            ("NumPy", np.__version__), ("CUDA available", torch.cuda.is_available()),
            ("PyTorch CUDA", torch.version.cuda)]
    if torch.cuda.is_available():
        rows.extend(("GPU " + str(i), torch.cuda.get_device_name(i))
                    for i in range(torch.cuda.device_count()))
    return tabulate(rows)
