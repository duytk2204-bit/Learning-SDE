"""Mathematical checks of the pure-PyTorch signature / log-signature implementation.

None of these tests relies on an external signature library: they verify the definitions
and identities stated in Section 2 and Appendix A of the paper.
"""
import itertools
import math
import unittest

import _bootstrap  # noqa: F401
import numpy as np
import torch

from logsig_rnn.signature import (
    bracket_expansion,
    logsig_dim,
    logsig_labels,
    logsignature,
    logsignature_levels,
    lyndon_words,
    outer,
    path_increments,
    sig_dim,
    signature,
    signature_levels,
    tensor_mult,
)

def setUpModule():
    # double precision for the identities below; restored afterwards so that the other
    # test modules (which build float32 networks) are not affected
    torch.set_default_dtype(torch.float64)


def tearDownModule():
    torch.set_default_dtype(torch.float32)


def random_path(*shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).cumsum(dim=-2)


def bracket(u, v):
    """Lie bracket of two homogeneous tensors given as flat vectors."""
    return outer(u, v) - outer(v, u)


class TestDimensions(unittest.TestCase):
    def test_witt_formula(self):
        # values quoted in the paper: Table 2 feature dims (62, 14, 8) and Table 7 (820, 860)
        self.assertEqual(sig_dim(2, 5), 62)
        self.assertEqual(sig_dim(2, 3), 14)
        self.assertEqual(logsig_dim(2, 4), 8)
        self.assertEqual(logsig_dim(40, 2), 820)
        self.assertEqual([logsig_dim(2, m) for m in range(1, 7)], [2, 3, 5, 8, 14, 23])
        self.assertEqual(logsig_dim(31, 2), 496)
        self.assertEqual(logsig_dim(31, 3), 10416)
        self.assertEqual(logsig_dim(31, 4), 241056)

    def test_lyndon_word_counts_match_witt(self):
        for d, depth in [(2, 6), (3, 5), (4, 4), (6, 3)]:
            words = lyndon_words(d, depth)
            self.assertEqual(sum(len(w) for w in words), logsig_dim(d, depth))
            for level in words:  # lexicographic order inside a level
                self.assertEqual(level, sorted(level))

    def test_basis_labels(self):
        self.assertEqual(logsig_labels(2, 3), ["1", "2", "[1,2]", "[1,[1,2]]", "[[1,2],2]"])
        self.assertEqual(
            logsig_labels(2, 4)[5:], ["[1,[1,[1,2]]]", "[1,[[1,2],2]]", "[[[1,2],2],2]"]
        )


class TestSignature(unittest.TestCase):
    def test_linear_path(self):
        # Lemma A.1: S^n(X) = (X_T - X_S)^{(x)n} / n!
        z = torch.tensor([0.3, -1.2, 0.7])
        path = torch.stack([torch.zeros(3), z])
        levels = signature_levels(path_increments(path), 4)
        power = z
        for n, level in enumerate(levels, start=1):
            self.assertTrue(torch.allclose(level, power / math.factorial(n)))
            power = outer(power, z)
        # the log-signature of a linear path is its increment (Section A.2.3)
        logsig = logsignature(path, 4)
        self.assertTrue(torch.allclose(logsig[:3], z))
        self.assertTrue(torch.allclose(logsig[3:], torch.zeros_like(logsig[3:]), atol=1e-12))

    def test_one_dimensional_path(self):
        # Eq. (21): X^k = (X_T - X_S)^k / k!
        path = random_path(9, 1, seed=1)
        sig = signature(path, 5)
        inc = (path[-1] - path[0]).item()
        expected = torch.tensor([inc**k / math.factorial(k) for k in range(1, 6)])
        self.assertTrue(torch.allclose(sig, expected))

    def test_level_two_iterated_integrals(self):
        # second level of a piecewise linear path: sum_{i<j} z_i (x) z_j + 1/2 sum_i z_i (x) z_i
        path = random_path(4, 7, 3, seed=2)
        dz = path_increments(path)
        levels = signature_levels(dz, 2)
        expected = torch.zeros(4, 3, 3)
        for i in range(dz.shape[1]):
            expected += 0.5 * torch.einsum("ba,bc->bac", dz[:, i], dz[:, i])
            for j in range(i + 1, dz.shape[1]):
                expected += torch.einsum("ba,bc->bac", dz[:, i], dz[:, j])
        self.assertTrue(torch.allclose(levels[1], expected.flatten(1)))

    def test_chen_identity(self):
        # Theorem A.1: S(X * Y) = S(X) (x) S(Y)
        path = random_path(5, 12, 3, seed=3)
        for split in (1, 4, 10):
            whole = signature_levels(path_increments(path), 4)
            left = signature_levels(path_increments(path[:, : split + 1]), 4)
            right = signature_levels(path_increments(path[:, split:]), 4)
            for a, b in zip(whole, tensor_mult(left, right)):
                self.assertTrue(torch.allclose(a, b))

    def test_time_reversal_gives_inverse(self):
        path = random_path(3, 8, 2, seed=4)
        forward = signature_levels(path_increments(path), 4)
        backward = signature_levels(path_increments(path.flip(-2)), 4)
        for level in tensor_mult(forward, backward):
            self.assertTrue(torch.allclose(level, torch.zeros_like(level), atol=1e-10))

    def test_reparameterisation_invariance(self):
        # Lemma 2.2 / A.3: repeating points or refining a linear piece changes nothing
        path = random_path(6, 2, seed=5)
        refined = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            refined += [a + 0.25 * (b - a), a + 0.25 * (b - a), a + 0.8 * (b - a), b]
        refined = torch.stack(refined)
        self.assertTrue(torch.allclose(signature(path, 5), signature(refined, 5)))
        self.assertTrue(torch.allclose(logsignature(path, 5), logsignature(refined, 5)))

    def test_chunked_equals_sequential(self):
        path = random_path(3, 301, 2, seed=6) * 0.1
        dz = path_increments(path)
        seq = signature_levels(dz, 4, chunk_size=10**9)
        for chunk in (7, 16, 64, None):
            for a, b in zip(seq, signature_levels(dz, 4, chunk_size=chunk)):
                self.assertTrue(torch.allclose(a, b, rtol=1e-9, atol=1e-11))

    def test_single_point_path(self):
        path = torch.randn(2, 1, 3)
        self.assertTrue(torch.equal(signature(path, 3), torch.zeros(2, sig_dim(3, 3))))
        self.assertTrue(torch.equal(logsignature(path, 3), torch.zeros(2, logsig_dim(3, 3))))


class TestLogSignature(unittest.TestCase):
    def test_bch_two_segments(self):
        # log(e^a e^b) = a + b + 1/2[a,b] + 1/12([a,[a,b]] - [b,[a,b]]) - 1/24[b,[a,[a,b]]] + ...
        a = torch.tensor([0.4, -0.3, 0.9])
        b = torch.tensor([-0.7, 0.5, 0.2])
        path = torch.stack([torch.zeros(3), a, a + b])
        levels = logsignature_levels(path_increments(path), 4)
        ab = bracket(a, b)
        self.assertTrue(torch.allclose(levels[0], a + b))
        self.assertTrue(torch.allclose(levels[1], 0.5 * ab))
        self.assertTrue(torch.allclose(levels[2], (bracket(a, ab) - bracket(b, ab)) / 12))
        self.assertTrue(torch.allclose(levels[3], -bracket(b, bracket(a, ab)) / 24))

    def test_level_two_is_levy_area(self):
        # Eq. (7): lS_2 = (increment, A^{(i,j)}) with A = 1/2 (X^{(i,j)} - X^{(j,i)})
        path = random_path(5, 9, 4, seed=7)
        sig2 = signature_levels(path_increments(path), 2)[1].reshape(5, 4, 4)
        area = 0.5 * (sig2 - sig2.transpose(1, 2))
        iu = torch.triu_indices(4, 4, offset=1)
        expected = torch.cat([path[:, -1] - path[:, 0], area[:, iu[0], iu[1]]], dim=1)
        for mode in ("brackets", "words"):
            self.assertTrue(torch.allclose(logsignature(path, 2, mode=mode), expected))

    def _dense_basis(self, d, k):
        """(n_lyndon_k, d**k) matrix whose rows are the expanded Lyndon brackets P_w."""
        words = lyndon_words(d, k)[k - 1]
        mat = torch.zeros(len(words), d**k)
        for row, w in enumerate(words):
            for word, coeff in bracket_expansion(w).items():
                flat = sum(letter * d ** (k - 1 - pos) for pos, letter in enumerate(word))
                mat[row, flat] = coeff
        return mat

    def test_brackets_coordinates_reexpand_to_log_signature(self):
        # logsig = sum_w c_w P_w : checks (i) the log-signature is a Lie element (Thm 2.1)
        # and (ii) the "brackets" coordinates are the Lyndon-basis coefficients.
        for d, depth in [(2, 6), (3, 5), (4, 4), (5, 3)]:
            path = random_path(3, 6, d, seed=10 + d) * 0.5
            expanded = logsignature_levels(path_increments(path), depth)
            coords = logsignature(path, depth, mode="brackets")
            offset = 0
            for k in range(1, depth + 1):
                basis = self._dense_basis(d, k)
                c_k = coords[:, offset : offset + basis.shape[0]]
                offset += basis.shape[0]
                self.assertTrue(
                    torch.allclose(c_k @ basis, expanded[k - 1], rtol=1e-8, atol=1e-10),
                    msg=f"d={d} level={k}",
                )
            self.assertEqual(offset, logsig_dim(d, depth))

    def test_words_and_brackets_coincide_in_low_degree(self):
        path = random_path(4, 7, 2, seed=20)
        self.assertTrue(
            torch.allclose(logsignature(path, 4, mode="words"), logsignature(path, 4, mode="brackets"))
        )
        path = random_path(4, 7, 5, seed=21)
        self.assertTrue(
            torch.allclose(logsignature(path, 2, mode="words"), logsignature(path, 2, mode="brackets"))
        )
        # ... and differ from degree 3 on when d >= 3 (e.g. P_123 contains the Lyndon word 132)
        self.assertFalse(
            torch.allclose(logsignature(path, 3, mode="words"), logsignature(path, 3, mode="brackets"))
        )

    def test_expand_mode_matches_levels(self):
        path = random_path(2, 5, 3, seed=22)
        expanded = torch.cat(logsignature_levels(path_increments(path), 3), dim=-1)
        self.assertTrue(torch.equal(logsignature(path, 3, mode="expand"), expanded))

    def test_exp_of_log_recovers_signature(self):
        # Lemma 2.1 / A.4: log is a bijection with inverse exp
        path = random_path(3, 8, 3, seed=23) * 0.5
        depth = 4
        sig = signature_levels(path_increments(path), depth)
        log = logsignature_levels(path_increments(path), depth)
        # exp(l) = sum_n l^{(x)n} / n!  computed with truncated products of Lie elements
        result = [lv.clone() for lv in log]
        power = [lv.clone() for lv in log]
        for n in range(2, depth + 1):
            new_power = []
            for k in range(1, depth + 1):
                acc = torch.zeros_like(log[k - 1])
                for i in range(1, k):
                    acc = acc + outer(power[i - 1], log[k - i - 1])
                new_power.append(acc)
            power = new_power
            result = [r + p / math.factorial(n) for r, p in zip(result, power)]
        for a, b in zip(result, sig):
            self.assertTrue(torch.allclose(a, b, rtol=1e-8, atol=1e-10))

    def test_gradcheck(self):
        # autograd replaces iisignature.logsigbackprop (Eq. (10)-(11))
        path = (random_path(2, 5, 3, seed=24) * 0.5).requires_grad_(True)
        for mode in ("brackets", "words", "expand"):
            self.assertTrue(
                torch.autograd.gradcheck(lambda p: logsignature(p, 3, mode=mode), (path,), atol=1e-6)
            )
        self.assertTrue(torch.autograd.gradcheck(lambda p: signature(p, 3), (path,), atol=1e-6))


class TestAgainstIisignature(unittest.TestCase):
    """Optional cross-check with the library used by the authors (skipped if absent)."""

    def setUp(self):
        try:
            import iisignature  # noqa: F401
        except Exception:  # pragma: no cover - optional dependency
            self.skipTest("iisignature is not installed")

    def test_sig_and_logsig_match(self):
        import iisignature

        rng = np.random.default_rng(0)
        for d, depth in itertools.product((2, 3, 4), (2, 3, 4)):
            path = rng.normal(size=(9, d)).cumsum(axis=0)
            ours_sig = signature(torch.as_tensor(path), depth).numpy()
            np.testing.assert_allclose(ours_sig, iisignature.sig(path, depth), rtol=1e-9, atol=1e-10)
            prepared = iisignature.prepare(d, depth)
            ours_logsig = logsignature(torch.as_tensor(path), depth, mode="brackets").numpy()
            np.testing.assert_allclose(
                ours_logsig, iisignature.logsig(path, prepared), rtol=1e-8, atol=1e-9,
                err_msg=f"d={d} depth={depth}",
            )


if __name__ == "__main__":
    unittest.main()
