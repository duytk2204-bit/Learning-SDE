"""Architecture checks: layers of Section 3 and the network shapes of Table 7 / Appendix D."""
import unittest

import _bootstrap  # noqa: F401
import numpy as np
import torch
from torch import nn

from logsig_rnn.layers import (
    AccumulativeLayer,
    LogSignatureSequence,
    StartPoints,
    TimeIncorporatedLayer,
    segment_boundaries,
)
from logsig_rnn.models import (
    LogsigRNN,
    PTLogsigRNN,
    RNNClassifier,
    SequenceRNN,
    SigOLR,
    SkeletonLSTM,
    build_skeleton_model,
)
from logsig_rnn.signature import logsig_dim, logsignature, sig_dim, signature

# configurations of the paper (Table 7, Appendix D.2 and D.3)
NTU_KWARGS = dict(
    n_frames=72, n_joints=25, in_channels=6, n_classes=120,
    conv1_filters=32, conv2_filters=16, conv2_kernel=5, conv2_padding="valid", embed_dim=40,
    logsig_depth=2, n_segments=32, add_start_point=True, rnn_hidden=256, rnn_dropout=0.8,
)
CHALEARN_KWARGS = dict(
    n_frames=39, n_joints=20, in_channels=3, n_classes=20,
    conv1_filters=32, conv2_filters=16, conv2_kernel=3, conv2_padding="same", embed_dim=30,
    embed_dropout=0.3, accumulative=True, time_incorporated=True,
    logsig_depth=2, n_segments=4, add_start_point=True, rnn_hidden=128, rnn_dropout=0.5,
)


class TestLogSignatureLayer(unittest.TestCase):
    def test_segment_boundaries(self):
        self.assertEqual(segment_boundaries(39, 4), [0, 9, 19, 29, 38])
        self.assertEqual(segment_boundaries(1001, 4), [0, 250, 500, 750, 1000])
        self.assertEqual(segment_boundaries(50001, 4), [0, 12500, 25000, 37500, 50000])
        for n, n_seg in [(68, 32), (39, 4), (8, 8), (53, 2)]:
            b = segment_boundaries(n, n_seg)
            self.assertEqual(len(b), n_seg + 1)
            self.assertEqual((b[0], b[-1]), (0, n - 1))
            self.assertTrue(all(b[i] <= b[i + 1] for i in range(n_seg)))
            reference = [int(round(v)) - 1 for v in np.linspace(1, n, n_seg + 1)]
            self.assertEqual(b, reference)

    def test_layer_equals_per_segment_logsignature(self):
        torch.manual_seed(0)
        x = torch.randn(3, 23, 4, dtype=torch.float64).cumsum(1)
        for depth, n_seg in [(2, 5), (3, 4), (4, 2)]:
            layer = LogSignatureSequence(depth, n_seg)
            out = layer(x)
            self.assertEqual(out.shape, (3, n_seg, logsig_dim(4, depth)))
            b = segment_boundaries(23, n_seg)
            for k in range(n_seg):
                direct = logsignature(x[:, b[k] : b[k + 1] + 1], depth)
                self.assertTrue(torch.allclose(out[:, k], direct, rtol=1e-9, atol=1e-11))

    def test_signature_sequence_kind(self):
        x = torch.randn(2, 17, 3, dtype=torch.float64).cumsum(1)
        layer = LogSignatureSequence(3, 4, kind="sig")
        out = layer(x)
        self.assertEqual(out.shape, (2, 4, sig_dim(3, 3)))
        b = segment_boundaries(17, 4)
        self.assertTrue(torch.allclose(out[:, 1], signature(x[:, b[1] : b[2] + 1], 3)))

    def test_degree_one_reduces_to_increments(self):
        # Remark 3.1: for M = 1 the Logsig-RNN is an RNN on the increments x_{u_{k+1}} - x_{u_k}
        x = torch.randn(2, 21, 3, dtype=torch.float64)
        out = LogSignatureSequence(1, 5)(x)
        b = segment_boundaries(21, 5)
        expected = torch.stack([x[:, b[k + 1]] - x[:, b[k]] for k in range(5)], dim=1)
        self.assertTrue(torch.allclose(out, expected))

    def test_start_points(self):
        x = torch.randn(2, 39, 5)
        sp = StartPoints(4)(x)
        self.assertTrue(torch.equal(sp, x[:, [0, 9, 19, 29]]))

    def test_layer_has_no_weights_and_is_differentiable(self):
        layer = LogSignatureSequence(3, 3)
        self.assertEqual(len(list(layer.parameters())), 0)
        x = torch.randn(2, 10, 2, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(layer, (x,), atol=1e-6))


class TestPathTransformLayers(unittest.TestCase):
    def test_accumulative_layer(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        self.assertTrue(torch.equal(AccumulativeLayer()(x), torch.tensor([[[1.0, 2.0], [4.0, 6.0], [9.0, 12.0]]])))

    def test_time_incorporated_layer(self):
        x = torch.randn(2, 5, 3)
        first = TimeIncorporatedLayer("first")(x)
        self.assertEqual(first.shape, (2, 5, 4))
        self.assertTrue(torch.allclose(first[0, :, 0], torch.linspace(0, 1, 5)))
        self.assertTrue(torch.equal(first[..., 1:], x))
        last = TimeIncorporatedLayer("last")(x)
        self.assertTrue(torch.allclose(last[1, :, -1], torch.linspace(0, 1, 5)))


class TestPTLogsigRNN(unittest.TestCase):
    def test_ntu_architecture_matches_table_7(self):
        model = PTLogsigRNN(**NTU_KWARGS)
        expected = [
            ("Input", (72, 25, 6)),
            ("Conv2D", (72, 25, 32)),
            ("Conv2D", (68, 25, 16)),
            ("Conv1D", (68, 40)),
            ("Logsig", (32, 820)),
            ("Add Starting Points", (32, 860)),
            ("LSTM", (32, 256)),
            ("Output", (120,)),
        ]
        self.assertEqual(model.layer_shapes(), expected)
        # kernel sizes of Table 7: 1x1x32, 5x1x16 and 1x400x40
        emb = model.embedding
        self.assertEqual((emb.conv1.kernel_size, emb.conv1.out_channels), ((1, 1), 32))
        self.assertEqual((emb.conv2.kernel_size, emb.conv2.out_channels), ((5, 1), 16))
        self.assertEqual((emb.conv3.kernel_size, emb.conv3.in_channels, emb.conv3.out_channels), ((1,), 400, 40))
        self.assertEqual(model.rnn_dropout.p, 0.8)
        self.assertEqual(model(torch.randn(3, 72, 25, 6)).shape, (3, 120))

    def test_chalearn_architecture_matches_appendix_d3(self):
        model = PTLogsigRNN(**CHALEARN_KWARGS)
        expected = [
            ("Input", (39, 20, 3)),
            ("Conv2D", (39, 20, 32)),
            ("Conv2D", (39, 20, 16)),
            ("Conv1D", (39, 30)),  # d' = 30
            ("Accumulative", (39, 30)),
            ("Time-incorporated", (39, 31)),
            ("Logsig", (4, logsig_dim(31, 2))),  # M = 2, N = 4
            ("Add Starting Points", (4, logsig_dim(31, 2) + 31)),
            ("LSTM", (4, 128)),
            ("Output", (20,)),
        ]
        self.assertEqual(model.layer_shapes(), expected)
        self.assertEqual(model.embed_dropout.p, 0.3)
        self.assertEqual(model.rnn_dropout.p, 0.5)
        self.assertEqual(model(torch.randn(5, 39, 20, 3)).shape, (5, 20))

    def test_order_of_accumulative_and_time_layers(self):
        torch.manual_seed(0)
        x = torch.randn(2, 39, 20, 3, dtype=torch.float64)
        default = PTLogsigRNN(**CHALEARN_KWARGS).double().eval()
        emb = default.embedding(x)
        t = torch.linspace(0, 1, 39, dtype=torch.float64).view(1, 39, 1).expand(2, 39, 1)
        # default (Figure 3 / Section 3.3): accumulate, then add the time coordinate
        self.assertTrue(torch.allclose(default.path_transform(x), torch.cat([t, emb.cumsum(1)], dim=-1)))
        # alternative (order of the sentence in Appendix D.3): time first, then accumulate everything
        other = PTLogsigRNN(**dict(CHALEARN_KWARGS, pt_order="time_accumulative")).double().eval()
        other.load_state_dict(default.state_dict())
        self.assertTrue(torch.allclose(other.path_transform(x), torch.cat([t, emb], dim=-1).cumsum(1)))
        names = [name for name, _ in other.layer_shapes()]
        self.assertLess(names.index("Time-incorporated"), names.index("Accumulative"))
        self.assertEqual(default.layer_shapes()[4:6], [("Accumulative", (39, 30)), ("Time-incorporated", (39, 31))])

    def test_embedding_is_linear(self):
        # Section 3.3: the Embedding Layer is a linear map (no activation functions)
        model = PTLogsigRNN(**NTU_KWARGS).double().eval()
        emb = model.embedding
        x, y = torch.randn(2, 72, 25, 6, dtype=torch.float64), torch.randn(2, 72, 25, 6, dtype=torch.float64)
        zero = emb(torch.zeros_like(x))
        lhs = emb(2.0 * x - 3.0 * y) - zero
        rhs = 2.0 * (emb(x) - zero) - 3.0 * (emb(y) - zero)
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-9))

    def test_gradients_reach_the_embedding_through_the_logsig_layer(self):
        torch.manual_seed(0)
        model = PTLogsigRNN(**CHALEARN_KWARGS)
        x = torch.randn(6, 39, 20, 3)
        loss = nn.functional.cross_entropy(model(x), torch.randint(0, 20, (6,)))
        loss.backward()
        for name in ("embedding.conv1.weight", "embedding.conv2.weight", "embedding.conv3.weight"):
            grad = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_higher_degree_and_ablations(self):
        kwargs = dict(CHALEARN_KWARGS, embed_dim=6)
        for depth in (3, 4):
            model = PTLogsigRNN(**dict(kwargs, logsig_depth=depth))
            shapes = dict(model.layer_shapes())
            self.assertEqual(shapes["Logsig"], (4, logsig_dim(7, depth)))
            self.assertEqual(model(torch.randn(2, 39, 20, 3)).shape, (2, 20))
        # "PT + LSTM": no Log-Signature Layer, the LSTM runs on the 68 embedded frames
        pt_lstm = build_skeleton_model(
            dict(name="pt_rnn", conv2_kernel=5, embed_dim=40, rnn_hidden=256, rnn_dropout=0.8, n_segments=32),
            72, 25, 6, 120,
        )
        self.assertEqual(dict(pt_lstm.layer_shapes())["LSTM"], (68, 256))
        self.assertEqual(pt_lstm(torch.randn(2, 72, 25, 6)).shape, (2, 120))
        # "LSTM (baseline)": raw 150-dimensional stream
        baseline = build_skeleton_model(dict(name="rnn", rnn_hidden=256, rnn_dropout=0.8), 72, 25, 6, 120)
        self.assertIsInstance(baseline, SkeletonLSTM)
        self.assertEqual(baseline.rnn.input_size, 150)
        self.assertEqual(baseline(torch.randn(2, 72, 25, 6)).shape, (2, 120))

    def test_keras_style_initialisation(self):
        model = PTLogsigRNN(**CHALEARN_KWARGS)
        hidden = model.rnn.hidden_size
        self.assertTrue(torch.equal(model.rnn.bias_ih_l0[hidden : 2 * hidden], torch.ones(hidden)))
        self.assertEqual(model.rnn.bias_hh_l0.abs().sum().item(), 0.0)
        self.assertEqual(model.fc.bias.abs().sum().item(), 0.0)
        self.assertEqual((model.logsig_bn.eps, model.logsig_bn.momentum), (1e-3, 0.01))


class TestSDEModels(unittest.TestCase):
    def test_logsig_rnn_feature_dims_of_table_2(self):
        # Table 2: Logsig-RNN (4, 8), Sig-RNN (4, 14) for the 2-d path (t, W_t)
        x = torch.randn(3, 1001, 2, dtype=torch.float64).cumsum(1) * 0.05
        logsig_rnn = LogsigRNN(path_dim=2, depth=4, n_segments=4, hidden=64).double()
        sig_rnn = LogsigRNN(path_dim=2, depth=3, n_segments=4, hidden=64, kind="sig").double()
        self.assertEqual(logsig_rnn.features(x).shape, (3, 4, 8))
        self.assertEqual(sig_rnn.features(x).shape, (3, 4, 14))
        self.assertEqual(logsig_rnn(x).shape, (3, 1))
        feats = logsig_rnn.features(x)
        self.assertTrue(torch.allclose(logsig_rnn(x), logsig_rnn(feats, precomputed=True)))

    def test_rnn0_and_options(self):
        rnn0 = SequenceRNN(input_dim=1, out_dim=1, hidden=64)
        self.assertEqual(rnn0(torch.randn(4, 50, 1)).shape, (4, 1))
        model = LogsigRNN(path_dim=1, depth=3, n_segments=5, add_time=True, add_start_point=True)
        self.assertEqual(model.feature_dim, logsig_dim(2, 3) + 2)
        self.assertEqual(model(torch.randn(2, 40, 1)).shape, (2, 1))

    def test_sig_olr_recovers_linear_functional(self):
        torch.manual_seed(0)
        feats = torch.randn(200, 62, dtype=torch.float64)
        weight = torch.randn(62, 1, dtype=torch.float64)
        target = feats @ weight + 0.7
        model = SigOLR().fit(feats[:150], target[:150])
        self.assertTrue(torch.allclose(model.predict(feats[150:]), target[150:], atol=1e-8))

    def test_sig_olr_on_rank_deficient_signature_features(self):
        # The signature of (t, W) on a fixed horizon satisfies exact linear relations (e.g. the
        # pure-time coordinates are constant), so the design matrix is rank deficient.  The
        # least-squares fit must not be worse than predicting the mean, and must not depend
        # on badly scaled / redundant columns.
        torch.manual_seed(0)
        w = torch.randn(300, 200, dtype=torch.float64).cumsum(1) * 0.05
        t = torch.linspace(0, 10, 200, dtype=torch.float64).expand_as(w)
        feats = signature(torch.stack([t, w], dim=-1), 5)
        self.assertEqual(feats.shape, (300, 62))
        target = (w[:, -1] - w[:, 100]).unsqueeze(1) + 0.3 * w[:, 150:].mean(dim=1, keepdim=True)
        model = SigOLR().fit(feats[:200], target[:200])
        train_mse = torch.mean((model.predict(feats[:200]) - target[:200]) ** 2)
        self.assertLess(train_mse.item(), target[:200].var().item())
        rank = torch.linalg.matrix_rank(model._design(feats[:200]), rtol=1e-10).item()
        self.assertLess(rank, 63)
        # adding redundant columns (rescaled copies) changes nothing
        redundant = torch.cat([feats, 1e3 * feats[:, :10]], dim=1)
        other = SigOLR().fit(redundant[:200], target[:200])
        self.assertTrue(torch.allclose(other.predict(redundant[200:]), model.predict(feats[200:]), atol=1e-6))


class TestRNNClassifier(unittest.TestCase):
    def test_shapes_and_masking(self):
        torch.manual_seed(0)
        model = RNNClassifier(input_dim=10, n_classes=10).eval()
        x = torch.randn(4, 8, 10)
        self.assertEqual(model(x).shape, (4, 10))
        # with lengths, padded steps must not influence the prediction
        lengths = torch.tensor([8, 5, 3, 6])
        x2 = x.clone()
        for i, n in enumerate(lengths):
            x2[i, n:] = 123.0
        self.assertTrue(torch.allclose(model(x, lengths), model(x2, lengths), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
