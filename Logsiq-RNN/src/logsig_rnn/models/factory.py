"""Build skeleton models (action / gesture recognition) from a config dictionary."""
from __future__ import annotations

from typing import Any, Dict

from torch import nn

from .pt_logsig_rnn import PTLogsigRNN, SkeletonLSTM


def build_skeleton_model(model_cfg: Dict[str, Any], n_frames: int, n_joints: int, in_channels: int, n_classes: int) -> nn.Module:
    """Instantiate the model described by ``model_cfg``.

    ``model_cfg["name"]`` is one of

    ``pt_logsig_rnn``
        Path Transformation Layers + Log-Signature Layer + RNN (the proposed model);
    ``pt_rnn``
        Path Transformation Layers + RNN, without the Log-Signature Layer ("PT + LSTM");
    ``rnn``
        RNN on the raw coordinates ("LSTM (baseline)" / ``RNN_0``).

    All remaining keys are passed to the model constructor.
    """
    cfg = dict(model_cfg)
    name = cfg.pop("name")
    common = dict(n_frames=n_frames, n_joints=n_joints, in_channels=in_channels, n_classes=n_classes)
    if name == "pt_logsig_rnn":
        return PTLogsigRNN(**common, use_logsig=True, **cfg)
    if name == "pt_rnn":
        for key in ("logsig_depth", "n_segments", "logsig_mode", "add_start_point", "logsig_batchnorm"):
            cfg.pop(key, None)
        return PTLogsigRNN(**common, use_logsig=False, **cfg)
    if name == "rnn":
        allowed = {k: cfg[k] for k in ("rnn_type", "rnn_hidden", "rnn_dropout", "keras_init") if k in cfg}
        return SkeletonLSTM(**common, **allowed)
    raise ValueError(f"unknown model name {name!r}")
