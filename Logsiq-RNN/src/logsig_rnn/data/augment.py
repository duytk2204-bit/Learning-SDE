"""Data augmentation for skeleton sequences (Appendix D.3).

"Three methods of data augmentation are used in the experiments.  The first one is rotating
coordinates along x, y, z axis in range of [-pi/36, pi/36], [-pi/18, pi/18] and
[-pi/36, pi/36] respectively.  The second one is randomly shifting the frame temporally in
range of [-5, 5].  The last one is adding Gaussian noise with standard deviation 0.001 to
joints coordinates."

As in the authors' data generator, every mini-batch is extended with one rotated, one
temporally shifted and one noisy copy of itself (the batch becomes four times larger).
All operations work on ``(B, T, J, C)`` tensors with ``C`` a multiple of 3.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor


def rotation_matrices(angles: Tensor) -> Tensor:
    """``(B, 3)`` angles about the x, y, z axes -> ``(B, 3, 3)`` rotation matrices.

    ``R = R_x^T R_y^T R_z^T`` with the elementary rotations of the authors' generator.
    """
    a, b, c = angles[:, 0], angles[:, 1], angles[:, 2]
    zero, one = torch.zeros_like(a), torch.ones_like(a)
    rx = torch.stack([one, zero, zero, zero, a.cos(), a.sin(), zero, -a.sin(), a.cos()], dim=1).view(-1, 3, 3)
    ry = torch.stack([b.cos(), zero, -b.sin(), zero, one, zero, b.sin(), zero, b.cos()], dim=1).view(-1, 3, 3)
    rz = torch.stack([c.cos(), c.sin(), zero, -c.sin(), c.cos(), zero, zero, zero, one], dim=1).view(-1, 3, 3)
    return rx.transpose(1, 2) @ ry.transpose(1, 2) @ rz.transpose(1, 2)


def random_rotation(
    x: Tensor,
    max_angles: Sequence[float] = (math.pi / 36, math.pi / 18, math.pi / 36),
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Rotate every sample by random angles drawn uniformly in ``[-max, max]`` per axis."""
    b, t, j, c = x.shape
    limits = torch.tensor(max_angles, dtype=x.dtype)
    angles = (torch.rand(b, 3, generator=generator, dtype=x.dtype) * 2 - 1) * limits
    rot = rotation_matrices(angles).to(x.device)  # (B, 3, 3)
    xyz = x.reshape(b, t * j * (c // 3), 3)
    return (xyz @ rot.transpose(1, 2)).reshape(b, t, j, c)


def random_temporal_shift(x: Tensor, max_shift: int = 5, generator: Optional[torch.Generator] = None) -> Tensor:
    """Shift every sample in time by ``s`` frames, ``s`` uniform in ``{-max_shift..max_shift}``.

    Frames shifted out are dropped and the gap is filled by repeating the first / last frame.
    """
    b, t = x.shape[:2]
    shift = torch.randint(-max_shift, max_shift + 1, (b, 1), generator=generator)
    index = (torch.arange(t).unsqueeze(0) + shift).clamp_(0, t - 1).to(x.device)  # (B, T)
    return torch.gather(x, 1, index.view(b, t, *([1] * (x.dim() - 2))).expand_as(x))


def gaussian_noise(x: Tensor, std: float = 0.001, generator: Optional[torch.Generator] = None) -> Tensor:
    """Add i.i.d. Gaussian noise of standard deviation ``std`` to the joint coordinates."""
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype) * std
    return x + noise.to(x.device)


class ConcatAugmentation:
    """``(x, y) -> ([x, rotate(x), shift(x), noise(x)], [y, y, y, y])``."""

    def __init__(
        self,
        max_angles: Sequence[float] = (math.pi / 36, math.pi / 18, math.pi / 36),
        max_shift: int = 5,
        noise_std: float = 0.001,
        seed: Optional[int] = None,
    ) -> None:
        self.max_angles = tuple(max_angles)
        self.max_shift = max_shift
        self.noise_std = noise_std
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __call__(self, x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
        g = self.generator
        augmented = [
            x,
            random_rotation(x, self.max_angles, g),
            random_temporal_shift(x, self.max_shift, g),
            gaussian_noise(x, self.noise_std, g),
        ]
        return torch.cat(augmented, dim=0), y.repeat(len(augmented))
