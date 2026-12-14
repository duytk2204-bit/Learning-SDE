"""Numbers reported in the paper (arXiv:1908.08286v2), used for side-by-side comparison."""

# Table 2 -- SDE data: (feature dim, error x 1e-6, train time in seconds); None = "-"
TABLE2 = {
    "high_frequency": {
        "rnn0": ("(50k, 1)", None, None),
        "sig_olr": ("62", 2.25, 178),
        "sig_rnn": ("(4, 14)", 2.40, 360),
        "logsig_rnn": ("(4, 8)", 2.14, 529),
    },
    "downsampling": {
        "rnn0": ("(1k, 1)", 7.79, 50930),
        "sig_olr": ("62", 3.69, 9),
        "sig_rnn": ("(4, 14)", 2.55, 177),
        "logsig_rnn": ("(4, 8)", 2.16, 343),
    },
    "missing_data": {
        "rnn0": ("(1k, 1)", 16.40, 47114),
        "sig_olr": ("62", 3.75, 9),
        "sig_rnn": ("(4, 14)", 3.05, 182),
        "logsig_rnn": ("(4, 8)", 2.91, 372),
    },
}
TABLE2_REGIME_NAMES = {
    "high_frequency": "High frequency (50k steps)",
    "downsampling": "Down-sampling (1k steps)",
    "missing_data": "Missing data (drop 5% from 1k)",
}
TABLE2_METHOD_NAMES = {"rnn0": "RNN_0", "sig_olr": "Sig-OLR", "sig_rnn": "Sig-RNN", "logsig_rnn": "Logsig-RNN"}
