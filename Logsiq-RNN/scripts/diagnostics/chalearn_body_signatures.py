"""Do different Chalearn 2013 recording sessions show the same people?

    python -I scripts/diagnostics/chalearn_body_signatures.py <session stats .npz of chalearn_sessions.py>

Body signature of a session = median lengths of nine upper-body bones (robust to legs that the
camera does not see).  Distances between signatures are root mean squares in centimetres.  Two
sessions of one person are a few millimetres apart; the script compares that with the distance
from the held-out sessions of both hold-out modes, and from the validation sessions of the
challenge, to the nearest training session.
"""
import sys

import numpy as np

SAME_PERSON_CM = 0.35   # three quarters of the sessions have another session of the same person this close


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2))


def main() -> None:
    stats = np.load(sys.argv[1])
    train, val = stats["train"], stats["val"]
    train, val = train[~np.isnan(train).any(axis=1)], val[~np.isnan(val).any(axis=1)]
    ft, fv = train[:, 4:13] * 100, val[:, 4:13] * 100   # nine upper-body bones, in cm
    ids = train[:, 0]
    q = [5, 25, 50, 75, 95]

    def show(name: str, values: np.ndarray) -> None:
        values = values[np.isfinite(values)]
        if not len(values):
            print(f"  {name:42s} n/a")
            return
        print(f"  {name:42s}", np.round(np.percentile(values, q), 2).tolist(),
              f" below {SAME_PERSON_CM} cm: {(values < SAME_PERSON_CM).mean():.0%}")

    dtt = dist(ft, ft)
    consecutive = np.array([dtt[i, i + 1] for i in range(len(ft) - 1)])
    far = np.abs(ids[:, None] - ids[None, :]) > 40
    rng = np.random.default_rng(0)
    pairs = rng.integers(0, len(ft), size=(4000, 2))
    random_pairs = dtt[pairs[:, 0], pairs[:, 1]]
    np.fill_diagonal(dtt, np.inf)
    print("signature distance (cm), percentiles", q)
    show("consecutive training sessions", consecutive)
    show("training session -> nearest other", dtt.min(axis=1))
    show("training session -> nearest > 40 ids away", np.where(far, dtt, np.inf).min(axis=1))
    show("validation session -> nearest training", dist(fv, ft).min(axis=1))
    show("two random training sessions", random_pairs)
    # where the signature jumps along the identifiers, a new person starts
    print("the 25 largest jumps between consecutive training sessions are at ids:",
          ids[1:][np.sort(np.argsort(-consecutive)[:25])].astype(int).tolist())
    # the two hold-out modes of prepare_data.py: is the nearest training signature as close as for one person?
    cut = len(ft) - round(len(ft) / 3)
    show("'last': test -> nearest training", dist(ft[cut:], ft[:cut]).min(axis=1))
    show("'last': training -> nearest other training", np.where(np.eye(cut, dtype=bool), np.inf, dist(ft[:cut], ft[:cut])).min(axis=1))
    inter_test, inter_train = np.arange(len(ft)) % 3 == 2, np.arange(len(ft)) % 3 != 2
    show("'interleaved': test -> nearest training", dist(ft[inter_test], ft[inter_train]).min(axis=1))
    # the reverse of 'last' (variant B of chalearn_learning_curve.py): first third held out
    third = round(len(ft) / 3)
    show("first third -> nearest in the other two", dist(ft[:third], ft[third:]).min(axis=1))


if __name__ == "__main__":
    main()
