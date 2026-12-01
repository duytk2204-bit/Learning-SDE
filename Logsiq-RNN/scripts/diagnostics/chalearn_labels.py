"""Statistics of the gesture labels of Chalearn 2013 recordings.

    python -I scripts/diagnostics/chalearn_labels.py <folder with *_data.mat> <output .npz> [<folder with label files>]

Prints how long the labelled gestures are, how they follow one another and how well the skeleton
is tracked, and stores every labelled gesture (pre-processed like the project does) together
with the index of its recording session; the other ``chalearn_*`` checks read that file.  The
labels are those of the recordings (training set) or, with a third argument, those of the label
files ``SampleXXXXX.txt`` that the organisers published for the validation set.

A session is called "slot-like" when most of its labels are exactly 40, 60 or 80 frames long or
follow one another without a gap (equal time slots rather than gesture boundaries), and
"precise" when hardly any label is.
"""
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402,F401  (makes the project importable)
from logsig_rnn.data.chalearn2013 import GESTURES, read_label_file  # noqa: E402
from logsig_rnn.data.skeleton import preprocess_clip  # noqa: E402

SLOT_LENGTHS = (40, 60, 80)


def main() -> None:
    folder, out_file = sys.argv[1], sys.argv[2]
    labels_dir = sys.argv[3] if len(sys.argv) > 3 else None
    index = {name: i for i, name in enumerate(GESTURES)}
    files = sorted(f for f in os.listdir(folder) if f.endswith("_data.mat"))
    clips, labels, sessions, lengths, gaps, tracked_share = [], [], [], [], [], []
    frames_total, frames_tracked, contiguous_sessions, unknown_names, beyond_end = 0, 0, 0, {}, 0
    per_session = []
    for s, file in enumerate(files):
        video = loadmat(os.path.join(folder, file), squeeze_me=True, struct_as_record=False)["Video"]
        frames = np.atleast_1d(video.Frames)
        positions = np.zeros((len(frames), 20, 3))
        for i, frame in enumerate(frames):
            world = np.asarray(frame.Skeleton.WorldPosition, dtype=float)
            if world.shape == (20, 3):
                positions[i] = world
        tracked = np.abs(positions).sum(axis=(1, 2)) > 0
        frames_total += len(frames)
        frames_tracked += int(tracked.sum())
        if labels_dir is None:
            labs = [lab for lab in np.atleast_1d(video.Labels) if hasattr(lab, "_fieldnames")]
            spans = sorted((int(lab.Begin), int(lab.End), str(lab.Name).strip().lower()) for lab in labs)
        else:
            spans = sorted((begin, end, name.strip().lower())
                           for name, begin, end in read_label_file(os.path.join(labels_dir, file[:11] + ".txt")))
        beyond_end += sum(begin < 1 or end > len(frames) or end < begin for begin, end, _ in spans)
        session_gaps = [b2 - e1 - 1 for (_, e1, _), (b2, _, _) in zip(spans, spans[1:])]
        gaps += session_gaps
        contiguous_sessions += bool(spans) and all(g == 0 for g in session_gaps)
        n_kept = 0
        for begin, end, name in spans:
            lengths.append(end - begin + 1)
            idx = np.arange(max(begin - 1, 0), min(end, len(frames)))
            tracked_share.append(float(tracked[idx].mean()) if len(idx) else 0.0)
            if name not in index:
                unknown_names[name] = unknown_names.get(name, 0) + 1
                continue
            idx = idx[tracked[idx]]
            if len(idx) >= 2:
                clips.append(preprocess_clip(positions[idx], 39, "max_abs"))
                labels.append(index[name])
                sessions.append(s)
                n_kept += 1
        span_lengths = np.array([e - b + 1 for b, e, _ in spans]) if spans else np.array([0])
        per_session.append((file[:11], len(frames), float(tracked.mean()), len(spans), n_kept,
                            float(np.isin(span_lengths, SLOT_LENGTHS).mean()),
                            float(np.mean([g == 0 for g in session_gaps])) if session_gaps else 0.0))

    lengths, gaps, tracked_share = np.array(lengths), np.array(gaps), np.array(tracked_share)
    print(f"{len(files)} sessions, {len(lengths)} labels, {len(clips)} gestures kept; unknown names: {unknown_names}")
    print(f"frames: {frames_total}, tracked {frames_tracked / frames_total:.1%}; "
          f"labels outside the recording or with End < Begin: {beyond_end}")
    counts_per_class = np.bincount(np.array(labels, dtype=np.int64), minlength=len(GESTURES))
    print(f"gestures kept per class: min {counts_per_class.min()}, max {counts_per_class.max()}")
    print("label length (frames): min %d, 5%% %d, median %d, 95%% %d, max %d" % (
        lengths.min(), np.percentile(lengths, 5), np.median(lengths), np.percentile(lengths, 95), lengths.max()))
    values, counts = np.unique(lengths, return_counts=True)
    top = np.argsort(-counts)[:8]
    print("most frequent label lengths (length, count):", [(int(values[i]), int(counts[i])) for i in top])
    print("labels of length exactly 40, 60 or 80: %d of %d" % (int(np.isin(lengths, SLOT_LENGTHS).sum()), len(lengths)))
    print("gap between consecutive labels: share == 0: %.1f%%, median %d, 95%% %d, max %d" % (
        100 * (gaps == 0).mean(), np.median(gaps), np.percentile(gaps, 95), gaps.max()))
    print(f"sessions whose labels are all back to back: {contiguous_sessions} of {len(files)}")
    print("share of tracked frames inside a label: mean %.1f%%, labels with < 50%% tracked: %d, fully untracked: %d" % (
        100 * tracked_share.mean(), int((tracked_share < 0.5).sum()), int((tracked_share == 0).sum())))
    regular = np.array([row[5] for row in per_session])
    back_to_back = np.array([row[6] for row in per_session])
    print("sessions by share of labels of length exactly 40/60/80: == 1.0: %d, >= 0.8: %d, 0.2-0.8: %d, <= 0.2: %d, == 0: %d" % (
        (regular == 1).sum(), (regular >= 0.8).sum(), ((regular > 0.2) & (regular < 0.8)).sum(), (regular <= 0.2).sum(),
        (regular == 0).sum()))
    print("sessions by share of back-to-back labels: == 1.0: %d, >= 0.8: %d, <= 0.2: %d" % (
        (back_to_back == 1).sum(), (back_to_back >= 0.8).sum(), (back_to_back <= 0.2).sum()))
    precise = (regular <= 0.2) & (back_to_back <= 0.2)
    slots = (regular >= 0.8) | (back_to_back >= 0.8)
    print(f"precise sessions: {int(precise.sum())}, slot-like sessions: {int(slots.sum())}, "
          f"other: {len(files) - int(precise.sum()) - int(slots.sum())}")
    ids = np.array([int(row[0][6:]) for row in per_session])
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    np.savez_compressed(out_file, x=np.stack(clips).astype(np.float32), y=np.array(labels), session=np.array(sessions),
                        n_sessions=len(files), session_regular=regular, session_back_to_back=back_to_back, session_id=ids)
    print("saved", out_file)


if __name__ == "__main__":
    main()
