"""Building blocks shared by the models."""
from __future__ import annotations

from torch import nn

RNN_TYPES = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}


def make_rnn(rnn_type: str, input_dim: int, hidden: int, bidirectional: bool = False) -> nn.Module:
    """Single-layer, batch-first recurrent layer ("RNN / LSTM / GRU layer" of Figure 3)."""
    try:
        cls = RNN_TYPES[rnn_type.lower()]
    except KeyError as exc:
        raise ValueError(f"rnn_type must be one of {sorted(RNN_TYPES)}") from exc
    return cls(input_dim, hidden, num_layers=1, batch_first=True, bidirectional=bidirectional)


def keras_style_init_(module: nn.Module) -> nn.Module:
    """Initialise weights like the Keras defaults used by the authors' implementation.

    * Dense / Conv kernels: Glorot uniform, zero bias.
    * Recurrent layers: Glorot uniform input kernel, orthogonal recurrent kernel, zero
      bias and (LSTM only) forget-gate bias 1 (``unit_forget_bias=True``).
    """
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LSTM, nn.GRU, nn.RNN)):
            hidden = m.hidden_size
            for name, param in m.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_uniform_(param)
                elif "weight_hh" in name:
                    for gate in range(param.shape[0] // hidden):
                        nn.init.orthogonal_(param.data[gate * hidden : (gate + 1) * hidden])
                elif "bias" in name:
                    nn.init.zeros_(param)
                    if isinstance(m, nn.LSTM) and "bias_ih" in name:
                        param.data[hidden : 2 * hidden].fill_(1.0)  # gate order: i, f, g, o
    return module


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
