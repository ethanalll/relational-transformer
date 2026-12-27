"""Masked RT variants use cell metadata only and preserve the original support."""

import unittest

import torch
from torch.nn.attention.flex_attention import flex_attention

from rt.model import VARIANTS, RelationalTransformer
from rt.rotary import graph_bias, graph_coordinates, log_age, phases, rotate


def fixture():
    # Two cells in row 10, then parent, sibling, child, disconnected row and pad.
    nodes = torch.tensor([[10, 10, 20, 30, 40, 50, -1]])
    fk = torch.tensor([[20, 20, -1, 20, 10, -1, -1]])
    target = torch.tensor([[True, False, False, False, False, False, False]])
    return dict(
        node_idxs=nodes,
        f2p_nbr_idxs=torch.stack((fk, fk), -1),
        table_name_idxs=torch.ones_like(nodes),
        col_name_idxs=torch.tensor([[1, 2, 3, 1, 4, 1, 1]]),
        is_padding=nodes < 0,
        is_targets=target,
        masks=target.clone(),
        sem_types=torch.zeros_like(nodes),
        timestamps=torch.tensor(
            [[86400, 86400, -(2**31), 0, 43200, 0, -(2**31)]], dtype=torch.int32
        ),
        col_name_values=torch.randn(1, 7, 8),
        text_values=torch.randn(1, 7, 8),
        number_values=torch.randn(1, 7, 1),
        datetime_values=torch.zeros(1, 7, 1),
        boolean_values=torch.zeros(1, 7, 1),
    )


def tiny(variant="none"):
    torch.manual_seed(5)
    return RelationalTransformer(1, 32, 8, 2, 64, variant=variant)


class VariantTests(unittest.TestCase):
    def test_coordinates(self):
        b = fixture()
        edges = (b["node_idxs"][:, None, :, None] == b["f2p_nbr_idxs"][:, :, None]).any(
            -1
        )
        expected = [[[0, 0], [0, 0], [1, 1], [2, -1], [1, -1], [4, 0], [0, 0]]]
        self.assertEqual(graph_coordinates(b, edges).tolist(), expected)

    def test_missing_and_masked_dates(self):
        b = fixture()
        ages = log_age(b)
        self.assertEqual(ages[0, 2].item(), 0)
        self.assertAlmostEqual(ages[0, 3].item(), 0.69314718)
        b["sem_types"][0, 0] = 2
        self.assertFalse(log_age(b).any())
        b["sem_types"].zero_()
        b["timestamps"][0, 0] = -(2**31)
        self.assertFalse(log_age(b).any())

    def test_rotation(self):
        x = torch.randn(2, 3, 7, 16)
        age = torch.rand(2, 7)
        y = rotate(x, phases(age, x.dtype))
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))
        torch.testing.assert_close(y[..., 8:], x[..., 8:])
        z = rotate(x, phases(age + 2, x.dtype))
        torch.testing.assert_close(z @ z.mT, y @ y.mT)

    def test_attention_and_invariance(self):
        b = fixture()
        original = tiny()
        _, base = original(b)
        order = torch.tensor([1, 6, 3, 5, 2, 0, 4])
        changed = {k: v[:, order].clone() for k, v in b.items()}
        for key in ("node_idxs", "f2p_nbr_idxs"):
            ids = changed[key]
            ids[ids >= 0] = 100 - ids[ids >= 0]
        changed["number_values"][changed["is_targets"]] = -900
        for mode in VARIANTS:
            with self.subTest(mode=mode):
                model = tiny(mode)
                loss, preds = model(b)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(
                    all(
                        p.grad is None or torch.isfinite(p.grad).all()
                        for p in model.parameters()
                    )
                )
                if mode in ("none", "bias"):
                    torch.testing.assert_close(preds["number"], base["number"])
                else:
                    self.assertFalse(torch.allclose(preds["number"], base["number"]))
                if mode == "bias":
                    weights = model.blocks[0].attns["col"].bias_weights
                    self.assertGreater(weights.grad.abs().sum().item(), 0)
                    with torch.no_grad():
                        weights.fill_(0.4)
                    _, preds = model(b)
                    self.assertFalse(torch.allclose(preds["number"], base["number"]))
                _, after = model(changed)
                torch.testing.assert_close(after["number"], preds["number"][:, order])

    def test_strict_snapshot(self):
        models = [tiny(v) for v in VARIANTS]
        for i, model in enumerate(models):
            for j, other in enumerate(models):
                if i != j:
                    with self.assertRaises(RuntimeError):
                        model.load_state_dict(other.state_dict())

    def test_flex_score_mod_gradient(self):
        q, k, v = torch.randn(3, 1, 2, 8, 8, requires_grad=True).unbind()
        coords = torch.randn(1, 8, 2)
        w = torch.randn(2, 2, requires_grad=True)
        actual = flex_attention(q, k, v, score_mod=graph_bias(coords, w))
        delta = (coords[:, :, None] - coords[:, None, :]).abs()
        bias = torch.einsum("bijd,hd->bhij", delta, w)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=bias
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), w)[0],
            torch.autograd.grad(expected.sum(), w)[0],
        )
