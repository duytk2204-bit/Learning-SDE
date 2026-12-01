"""Path Transformation Layers -- Section 3.3 of the paper.

* **Embedding Layer**: a trainable *linear* map ``L: R^d -> R^{d'}`` (``d' < d``) applied
  to every time step, reducing the path dimension before the Log-Signature Layer.
  In the experiments (Appendix D.2 / D.3, Table 7) it is realised by two ``Conv2D`` layers
  followed by one ``Conv1D`` layer, none of them with a non-linearity.
* **Accumulative Layer**: partial sums ``Y_{t_i} = sum_{j<=i} X_{t_j}``.
* **Time-incorporated Layer**: adds the time coordinate, ``(t_i, X_{t_i})``.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class EmbeddingLayer(nn.Module):
    """Generic linear Embedding Layer ``X_{t_i} -> L X_{t_i}``: ``(B, n, d) -> (B, n, d')``."""

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x)


class SkeletonEmbedding(nn.Module):
    """Embedding Layer of the action / gesture models: Conv2D -> Conv2D -> Conv1D.

    Input ``(B, T, J, C)`` (frames, joints, coordinates), output ``(B, T', d')``.
    With the NTU RGB+D 120 settings of Table 7 the shapes are::

        Input   (72, 25, 6)
        Conv2D  (72, 25, 32)   kernel 1 x 1 x 32
        Conv2D  (68, 25, 16)   kernel 5 x 1 x 16   (temporal kernel, no padding)
        Conv1D  (68, 40)       kernel 1 x 400 x 40 (acts on the 25 * 16 = 400 flattened features)
    """

    def __init__(
        self,
        n_joints: int,
        in_channels: int,
        conv1_filters: int = 32,
        conv2_filters: int = 16,
        conv2_kernel: int = 5,
        conv2_padding: str = "valid",
        out_dim: int = 40,
    ) -> None:
        super().__init__()
        if conv2_padding not in ("valid", "same"):
            raise ValueError("conv2_padding must be 'valid' or 'same'")
        if conv2_padding == "same" and conv2_kernel % 2 == 0:
            raise ValueError("'same' padding requires an odd temporal kernel")
        self.conv2_kernel = conv2_kernel
        self.conv2_padding = conv2_padding
        self.out_dim = out_dim
        pad = (conv2_kernel // 2, 0) if conv2_padding == "same" else (0, 0)
        self.conv1 = nn.Conv2d(in_channels, conv1_filters, kernel_size=(1, 1))
        self.conv2 = nn.Conv2d(conv1_filters, conv2_filters, kernel_size=(conv2_kernel, 1), padding=pad)
        self.conv3 = nn.Conv1d(n_joints * conv2_filters, out_dim, kernel_size=1)

    def out_frames(self, n_frames: int) -> int:
        return n_frames if self.conv2_padding == "same" else n_frames - self.conv2_kernel + 1

    def forward(self, x: Tensor, return_intermediate: bool = False):
        h = x.permute(0, 3, 1, 2)  # (B, C, T, J): PyTorch channels-first layout
        h1 = self.conv1(h)  # (B, 32, T, J)
        h2 = self.conv2(h1)  # (B, 16, T', J)
        flat = h2.permute(0, 2, 3, 1).flatten(2)  # (B, T', J * 16), Keras Reshape((T', 16 * J))
        out = self.conv3(flat.transpose(1, 2)).transpose(1, 2)  # (B, T', d')
        if return_intermediate:
            return out, (h1.permute(0, 2, 3, 1), h2.permute(0, 2, 3, 1))
        return out


class AccumulativeLayer(nn.Module):
    """Accumulative Layer: partial sums along time, ``(B, n, d) -> (B, n, d)``."""

    def forward(self, x: Tensor) -> Tensor:
        return torch.cumsum(x, dim=1)


class TimeIncorporatedLayer(nn.Module):
    """Time-incorporated Layer: ``X_{t_i} -> (t_i, X_{t_i})``, ``(B, n, d) -> (B, n, d + 1)``.

    Time is the normalised index ``t_i = (i - 1) / (n - 1)`` in ``[0, 1]``.  ``position``
    chooses whether the time coordinate is the first (paper's formula) or the last channel
    (authors' code); the two only differ by a relabelling of the path coordinates.
    """

    def __init__(self, position: str = "first") -> None:
        super().__init__()
        if position not in ("first", "last"):
            raise ValueError("position must be 'first' or 'last'")
        self.position = position

    def forward(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        t = torch.linspace(0.0, 1.0, n, device=x.device, dtype=x.dtype).view(1, n, 1).expand(b, n, 1)
        return torch.cat([t, x], dim=-1) if self.position == "first" else torch.cat([x, t], dim=-1)

    def extra_repr(self) -> str:
        return f"position={self.position}"
