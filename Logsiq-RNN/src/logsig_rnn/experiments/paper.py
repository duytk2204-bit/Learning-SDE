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

# Table 3 -- NTU RGB+D 120 accuracy (%): (X-Subject, X-Setup)
TABLE3_CITED = {
    "Dynamic Skeleton [16]": (50.8, 54.7),
    "ST LSTM [26]": (55.7, 57.9),
    "FSNet [24]": (59.9, 62.4),
    "TS Attention LSTM [27]": (61.2, 63.3),
    "MT-CNN + RotClips [19]": (62.2, 61.8),
    "Pose Evolution Map [28]": (64.6, 66.9),
}
TABLE3 = {"lstm": (61.6, 58.5), "pt_lstm": (62.0, 60.5), "pt_logsig_lstm": (65.7, 64.5)}
TABLE3_NAMES = {"lstm": "LSTM (baseline)", "pt_lstm": "PT + LSTM", "pt_logsig_lstm": "PT + Logsig + LSTM"}

# Table 4 -- Chalearn 2013 accuracy (%): (accuracy, data augmentation)
TABLE4_CITED = {
    "Deep LSTM [39]": (87.10, "-"),
    "Two-stream LSTM [41]": (91.70, "yes"),
    "ST-LSTM + Trust Gate [25]": (92.00, "yes"),
    "3s_net_TTM [22]": (92.08, "yes"),
}
TABLE4 = {"rnn0": 90.92, "rnn0_aug": 91.18, "pt_logsig_rnn": 92.21, "pt_logsig_rnn_aug": 93.27}
TABLE4_NAMES = {
    "rnn0": "RNN_0",
    "rnn0_aug": "RNN_0 (+data augmentation)",
    "pt_logsig_rnn": "PT-Logsig-RNN",
    "pt_logsig_rnn_aug": "PT-Logsig-RNN (+data augmentation)",
}

# Table 5 -- Chalearn 2013, accuracy (%) with a ratio r of frames set to zero (N = 4)
TABLE5 = {
    0.0: {"M2": 92.21, "M3": 89.66, "M4": 70.71, "rnn0": 90.92},
    0.1: {"M2": 91.32, "M3": 88.58, "M4": 69.11, "rnn0": 81.77},
    0.2: {"M2": 90.33, "M3": 86.60, "M4": 67.89, "rnn0": 68.22},
    0.3: {"M2": 87.68, "M3": 81.74, "M4": 63.24, "rnn0": 50.35},
    0.5: {"M2": 74.40, "M3": 57.13, "M4": 41.07, "rnn0": 21.78},
}

# Table 6 -- UCI pen-digit, accuracy (%) with missing-data rate r (N = 4)
TABLE6 = {
    0.0: {"M2": 97.83, "M3": 97.83, "M4": 97.88, "M5": 97.40, "M6": 97.68, "rnn0": 95.80},
    0.1: {"M2": 97.63, "M3": 97.77, "M4": 97.14, "M5": 96.88, "M6": 97.60, "rnn0": 40.91},
    0.2: {"M2": 96.74, "M3": 97.06, "M4": 96.68, "M5": 95.85, "M6": 97.06, "rnn0": 37.28},
    0.3: {"M2": 95.99, "M3": 95.40, "M4": 95.17, "M5": 95.03, "M6": 95.77, "rnn0": 32.65},
}

# Figure 8 -- UCI pen-digit test accuracy (%) vs degree M for N = 2, 4, 8 segments.
# N = 4 is exact (row r = 0% of Table 6); the other curves are read off the plot (+-0.05).
FIG8_APPROX = {
    2: {2: 96.80, 3: 96.45, 4: 96.65, 5: 96.65, 6: 96.50},
    4: {2: 97.83, 3: 97.83, 4: 97.88, 5: 97.40, 6: 97.68},
    8: {2: 96.53, 3: 96.20, 4: 97.33, 5: 96.53, 6: 96.50},
    "rnn0": 95.57,
}

# Figure 9 -- accuracy (%) of the trained models on the test set down-sampled to 8 points
# (read off the plot, +-1); "The accuracy of RNN is below 13.5%".
FIG9_APPROX = {
    2: {2: 58.0, 3: 57.0, 4: 52.5, 5: 57.5, 6: 54.0},
    4: {2: 86.0, 3: 86.5, 4: 85.0, 5: 86.0, 6: 87.0},
    8: {2: 36.5, 3: 30.0, 4: 30.0, 5: 32.5, 6: 35.5},
    "rnn0": 12.0,
}

# Table 7 -- architecture of the action recognition model
TABLE7 = [
    ("Input", (72, 25, 6)),
    ("Conv2D", (72, 25, 32)),
    ("Conv2D", (68, 25, 16)),
    ("Conv1D", (68, 40)),
    ("Logsig", (32, 820)),
    ("Add Starting Points", (32, 860)),
    ("LSTM", (32, 256)),
    ("Output", (120,)),
]

# Signature of degree 3 of the normalised pen trajectory ``train_X[47]`` printed in the
# authors' notebook ``pendigit_demo.ipynb`` (computed with esig), without the leading 1.
PENDIGIT_SIG3_SAMPLE47 = [
    1.10989011, -1.40659341, 0.61592803, -1.04667311, -0.514491, 0.98925251, 0.22787081,
    -0.32691921, -0.50785372, 1.22825011, -0.03158738, -0.98425674, 0.85396819, -0.46382535,
]
# lengths of the first training trajectories quoted in the same notebook
PENDIGIT_TRAIN_LENGTHS = {0: 78, 1: 39, 10: 53}
