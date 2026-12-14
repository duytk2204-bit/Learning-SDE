"""Pen-Digit methods from the seminar BS23 experiment."""
import time
import numpy as np

def lyndon_words(d, M):
    """Mọi từ Lyndon độ dài <= M trên bảng chữ {0, ..., d-1} (thuật toán Duval)."""
    w, out = [-1], []
    while w:
        w[-1] += 1
        out.append(tuple(w))
        m = len(w)
        while len(w) < M:
            w.append(w[len(w) - m])
        while w and w[-1] == d - 1:
            w.pop()
    return out


def _is_lyndon(w):
    return all(w < w[i:] for i in range(1, len(w)))


def _bracket(w, d):
    """Móc chuẩn của từ Lyndon w, viết thành tensor (véc-tơ độ dài d^|w|)."""
    if len(w) == 1:
        e = np.zeros(d)
        e[w[0]] = 1.0
        return e
    for i in range(1, len(w)):                        # hậu tố Lyndon dài nhất
        if _is_lyndon(w[i:]):
            a, b = _bracket(w[:i], d), _bracket(w[i:], d)
            return np.kron(a, b) - np.kron(b, a)
    raise ValueError(w)


_PROJ = {}


def lyndon_projections(d, M):
    if (d, M) not in _PROJ:
        words = lyndon_words(d, M)
        _PROJ[(d, M)] = {m: np.linalg.pinv(np.stack([_bracket(w, d) for w in words if len(w) == m], axis=1)).T
                         for m in range(1, M + 1)}
    return _PROJ[(d, M)]


def sig_to_logsig_d(sig, d, M):
    """Như L.sig_to_logsig nhưng cho d kênh bất kỳ: log trong đại số tensor rồi chiếu lên cơ sở Lyndon."""
    shape = sig.shape[:-1]
    s = sig.reshape(-1, sig.shape[-1])
    B = s.shape[0]
    lv, idx = {}, 0
    for m in range(1, M + 1):
        lv[m] = s[:, idx:idx + d**m]
        idx += d**m
    Lg = {m: lv[m].copy() for m in lv}
    P = {m: lv[m].copy() for m in lv}
    for r in range(2, M + 1):
        P_next = {}
        for m in range(r, M + 1):
            acc = np.zeros((B, d**m))
            for k in range(r - 1, m):
                acc += (P[k][..., :, None] * lv[m - k][..., None, :]).reshape(B, d**m)
            P_next[m] = acc
            Lg[m] += ((-1)**(r - 1) / r) * acc
        P = P_next
    proj = lyndon_projections(d, M)
    return np.concatenate([Lg[m] @ proj[m] for m in range(1, M + 1)], axis=-1).reshape(*shape, -1)


def _sig_update(S, v, M, rows=None):
    """S <- S ⊗ exp(v), cắt bậc M (nối thêm một đoạn thẳng có độ tăng v). Mảng xếp theo cột: S[m] dạng (d^m, B),
    v dạng (d, B), để vòng lặp trong của NumPy chạy dọc B quỹ đạo — nhanh hơn nhiều lần so với xếp (B, d^m), vì khi
    d = 2 trục trong cùng của phép nhân ngoài chỉ dài 2. Cùng phép tính với L.segment_signatures nên kết quả trùng từng bit.
    rows: mặt nạ bool các quỹ đạo được cập nhật (None: mọi quỹ đạo)."""
    Ssub = S if rows is None else {i: S[i][:, rows] for i in range(1, M)}
    B = v.shape[1]
    v_div = {k: v / k for k in range(1, M + 1)}
    for m in range(M, 0, -1):                         # từ bậc cao xuống bậc thấp (Horner), dùng giá trị cũ
        acc = v_div[m]
        for i in range(1, m):
            acc = ((acc + Ssub[i])[:, None, :] * v_div[m - i][None, :, :]).reshape(-1, B)
        if rows is None:
            S[m] += acc
        else:
            S[m][:, rows] += acc


def load_pendigits_orig(path):
    """Đọc tệp pendigits-orig (định dạng UNIPEN). Mỗi chữ số: nối các nét theo thứ tự, trả về danh sách mảng (n, 2)
    tọa độ (x, y) và mảng nhãn."""
    digits, labels, cur = [], [], None
    with open(path, encoding="latin-1") as f:
        for line in f:
            s = line.strip()
            if s.startswith(".SEGMENT DIGIT"):
                if cur:
                    digits.append(np.array(cur, float))
                cur = []
                labels.append(int(s.split('"')[1]))
            elif s and not s.startswith(".") and cur is not None:
                x, y = s.split()[:2]
                cur.append((float(x), float(y)))
    if cur:
        digits.append(np.array(cur, float))
    return digits, np.array(labels)


def pen_paths(digits, drop=0.0, seed=0):
    """Chuẩn hóa mỗi chữ số về khung [0, 1] (giữ tỉ lệ), thêm kênh thời gian t = k/(n−1) (lấy mẫu đều 100 ms).
    drop > 0: bỏ ngẫu nhiên tỉ lệ drop điểm bên trong (giữ điểm đầu, điểm cuối) — đường gấp khúc nối các điểm còn lại."""
    rng = np.random.RandomState(seed)
    out = []
    for p in digits:
        n = len(p)
        q = p - p.min(0)
        q = q / max(q.max(), 1e-9)
        tt = np.arange(n) / max(n - 1, 1)
        keep = np.ones(n, dtype=bool)
        if drop > 0 and n > 2:
            k = int(round(drop * (n - 2)))
            keep[1 + rng.choice(n - 2, k, replace=False)] = False
        out.append(np.column_stack([tt[keep], q[keep]]))
    return out


def _time_segments(p, N):
    """Chia đường gấp khúc p (cột 0 là thời gian) thành N đoạn theo THỜI GIAN [τ_k, τ_{k+1}], τ_k chia đều [t_0, t_end]:
    thêm điểm nội suy tuyến tính tại các mốc τ_k, nên mỗi đoạn đúng là phần của đường gấp khúc trên khoảng thời gian đó
    (khi bỏ bớt điểm, các đoạn vẫn phủ cùng một khoảng thời gian như khi đủ điểm). Trả về danh sách số gia của từng đoạn."""
    t = p[:, 0]
    tau = np.linspace(t[0], t[-1], N + 1)
    bpts = np.column_stack([np.interp(tau, t, p[:, j]) for j in range(p.shape[1])])
    return [np.diff(np.vstack([bpts[k], p[(t > tau[k]) & (t < tau[k + 1])], bpts[k + 1]]), axis=0) for k in range(N)]


def ragged_seg_sig(paths, N, M, by_time=True):
    """Signature bậc M của N đoạn cho các đường gấp khúc độ dài khác nhau; tính chính xác bằng cách đệm số gia 0
    (không đổi Signature). by_time=True: chia đoạn theo thời gian (_time_segments); False: theo chỉ số điểm.
    Trả về (B, N, q_sig(M, d))."""
    d, B = paths[0].shape[1], len(paths)
    incs, maxlen = [], 1
    for p in paths:
        if by_time:
            segs = _time_segments(p, N)
        else:
            bnd = np.round(np.linspace(0, len(p) - 1, N + 1)).astype(int)
            segs = [np.diff(p[bnd[k]:bnd[k + 1] + 1], axis=0) for k in range(N)]
        incs.append(segs)
        maxlen = max(maxlen, max(len(s) for s in segs))
    A = np.zeros((maxlen, d, B * N))
    for i, segs in enumerate(incs):
        for k, s in enumerate(segs):
            A[:len(s), :, i * N + k] = s
    S = {m: np.zeros((d**m, B * N)) for m in range(1, M + 1)}
    for j in range(maxlen):
        _sig_update(S, A[j], M)
    return np.concatenate([S[m].T for m in range(1, M + 1)], axis=-1).reshape(B, N, -1)


def pen_logsig_job(digits, drop, seed, N, M, by_time=True):
    paths = pen_paths(digits, drop=drop, seed=seed)
    return sig_to_logsig_d(ragged_seg_sig(paths, N, M, by_time), 3, M)


def pen_sig_job(digits, drop, seed, N, M, by_time=True):
    """Signature bậc M của N đoạn cho mọi chữ số (để cắt xuống các bậc thấp hơn rồi đổi sang Log-signature)."""
    return ragged_seg_sig(pen_paths(digits, drop=drop, seed=seed), N, M, by_time)


def pen_classifier_job(Xtr, ytr, Xte_list, yte, seed=0, H=64, epochs=60, lr=2e-3, batch=128, raw=False):
    """Bộ phân loại LSTM (H nơ-ron) + lớp tuyến tính, mất mát cross-entropy, Adam. raw=False: đầu vào là chuỗi N
    véc-tơ Log-signature (chuẩn hóa z-score theo tập huấn luyện). raw=True (RNN0): đầu vào là chuỗi điểm thô
    (t, x, y) độ dài khác nhau (đóng gói theo độ dài). Huấn luyện trên dữ liệu sạch, trả về độ chính xác (%) trên
    từng phiên bản tập kiểm tra trong Xte_list."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    def to_batch(X, idx):
        if not raw:
            return torch.as_tensor(X[idx], dtype=torch.float32)
        seqs = [torch.as_tensor(X[i], dtype=torch.float32) for i in idx]
        lens = torch.as_tensor([len(s) for s in seqs])
        pad = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        return torch.nn.utils.rnn.pack_padded_sequence(pad, lens, batch_first=True, enforce_sorted=False)

    if not raw:
        mu, sd = Xtr.reshape(-1, Xtr.shape[-1]).mean(0), Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-8
        Xtr = (Xtr - mu) / sd
        Xte_list = [(X - mu) / sd for X in Xte_list]
        D = Xtr.shape[-1]
    else:
        D = Xtr[0].shape[1]
    lstm, head = torch.nn.LSTM(D, H, batch_first=True), torch.nn.Linear(H, 10)
    opt = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=lr)
    ytr_t = torch.as_tensor(ytr)

    def logits(batch_in):
        out, (h, _) = lstm(batch_in)
        return head(h[-1])

    n = len(ytr)
    t0 = time.time()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for b0 in range(0, n, batch):
            idx = perm[b0:b0 + batch]
            loss = torch.nn.functional.cross_entropy(logits(to_batch(Xtr, idx)), ytr_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    acc = []
    with torch.no_grad():
        for X in Xte_list:
            pred = torch.cat([logits(to_batch(X, np.arange(b0, min(b0 + 512, len(yte))))).argmax(1)
                              for b0 in range(0, len(yte), 512)]).numpy()
            acc.append(100.0 * np.mean(pred == yte))
    return {"acc": acc, "time": time.time() - t0}


def pen_zero_fill(digits, drop, seed):
    """Như L2.pen_paths(digits, drop, seed) (cùng các điểm bị bỏ) nhưng giữ nguyên độ dài chuỗi và thay (x, y) của
    điểm bị bỏ bằng (0, 0) — như khi chuỗi có độ dài cố định và ô trống được điền 0."""
    rng = np.random.RandomState(seed)
    out = []
    for p in digits:
        n = len(p)
        q = p - p.min(0)
        q = q / max(q.max(), 1e-9)
        if drop > 0 and n > 2:
            k = int(round(drop * (n - 2)))
            q[1 + rng.choice(n - 2, k, replace=False)] = 0.0
        out.append(q)
    return out
