import torch


def reference(tgt: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    return tgt.clone().scatter_add_(0, idx, src)

