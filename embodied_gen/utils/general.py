import argparse
import logging
import random
import warnings

import numpy as np
import torch

__all__ = ["filter_warnings", "set_seed", "override_args_with_kwargs"]


def override_args_with_kwargs(
    args: argparse.Namespace, kwargs: dict
) -> argparse.Namespace:
    """Override parsed CLI ``args`` with non-None values from ``kwargs``.

    Only attributes already present on ``args`` are updated, so unknown keyword
    arguments are silently ignored. Modifies ``args`` in place and returns it.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
        kwargs (dict): Overrides, typically the keyword arguments of an
            ``entrypoint(**kwargs)`` function.

    Returns:
        argparse.Namespace: The updated ``args``.
    """
    for k, v in kwargs.items():
        if hasattr(args, k) and v is not None:
            setattr(args, k, v)

    return args


def filter_warnings() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings(
        "ignore",
        message="To copy construct from a tensor.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="Unable to load pointnet2_ops cpp extension.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="TORCH_CUDA_ARCH_LIST is not set.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="The given buffer is not writable.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="Using torch.cross without specifying the dim arg is deprecated.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message="torch.meshgrid: in an upcoming release.*",
        category=UserWarning,
    )
    logging.getLogger("grasp_gen.dataset.renderer").setLevel(logging.ERROR)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
