"""Seminar experiments built on top of the reproduction of arXiv:1908.08286.

This sub-package answers the questions of the seminar series (missing data, imputation,
noise, choice of the truncation degree and of the number of segments, counterexamples)
with the components of the reproduction: the SDE simulator of ``data.sde``, the PyTorch
(log-)signatures of ``signature``, the models of ``models`` and the training protocol of
``engine.regression``.  Nothing of the reproduction itself is modified; everything here
only calls it.

Modules
-------
``data``        main data set (T = 1, 2000 paths on the 1k grid) and large samples
``missing``     missingness masks (MCAR, MAR, block, MNAR saturation, end point)
``impute``      imputation methods (zero, mean, LOCF, interpolation of several degrees)
``noise``       imputation / measurement noise, blind noise estimators, Kalman-RTS smoother
``features``    model inputs and geometric distortion measures (Levy area, spikes)
``models``      the five models of the seminar and their training / evaluation
``variants``    a data variant (mask + imputation + noise + processing) as a small dict
``runner``      cached, resumable execution of (variant, model, seed) jobs on parallel workers
``ode``         deterministic solution of the controlled equation along a given path
``stats``       summaries, paired tests with Holm correction
``experiments`` the experiments of the seminar (one function per question group)
"""
