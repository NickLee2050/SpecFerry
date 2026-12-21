"""Check causal visibility, port order and Gemma4 cache updates without an SDK."""

import unittest
from unittest.mock import Mock

import torch

from tools.deploy.export.rk1828.gemma4.bank import e4b_packed
from tools.deploy.export.rk1828.gemma4.rows import (
    CAPACITY,
    HEADS,
    HIDDEN,
    PLE,
    ROWS,
    PackedAttention,
    causal_mask,
    pack_inputs,
)
from tools.deploy.export.rk1828.gemma4.unified_bank import validate_layer


class GemmaRowsTest(unittest.TestCase):
    def test_sliding_window_includes_current_and_excludes_expired_prefix(self):
        for window in (512, 1024):
            for shared in (False, True):
                for valid in (1, 127, 128):
                    mask = causal_mask(128, window, shared, 2048, valid, window)[0, 0]
                    for i in (0, 1, 126, 127):
                        q = min(i, valid - 1)
                        start = window if shared else 1920
                        slots = list(range(q + 1, window)) + list(range(start, start + q + 1))
                        self.assertEqual(torch.where(mask[i] == 0)[0].tolist(), slots)

    def test_e4b_c512_reader_layout_and_partial_chunk(self):
        for layer in (0, 22, 23, 24, 29, 41):
            self.assertTrue(e4b_packed(layer, 512, 1, True, False))
            self.assertEqual(e4b_packed(layer, 512, 128, False, True), layer < 24)
            mask = causal_mask(128, 384, layer >= 24, capacity=512, valid=1)[0, 0]
            self.assertTrue(torch.all(mask[:, :385] == 0))
            self.assertTrue(torch.all(mask[:, 385:] == -10000))
        for capacity, rows in ((128, 128), (512, 128), (512, 48)):
            with self.assertRaises(ValueError):
                e4b_packed(24, capacity, rows, True, False)

    def test_unified_masks_exclude_padding_and_future_tokens(self):
        for rows in (64, 128):
            for occupied, valid in [(0, rows), (rows, 1), (512 - rows, rows - 1)]:
                mask = causal_mask(rows, occupied, False, 512, valid)[0, 0]
                for i, row in enumerate(mask):
                    live = min(i + 1, valid)
                    self.assertTrue(torch.all(row[:occupied] == 0))
                    self.assertTrue(torch.all(row[occupied : 512 - rows] == -10000))
                    self.assertTrue(torch.all(row[512 - rows : 512 - rows + live] == 0))
                    self.assertEqual(row.eq(0).sum().item(), occupied + live)

    def test_unified_packed_layers_have_no_per_layer_embedding(self):
        rows = 128
        for index, heads, width in [(0, 8, 256), (5, 1, 512)]:
            hidden = torch.zeros(1, rows, 3840)
            cos = torch.ones(1, rows, width)
            key = torch.ones(1, heads, 512 - rows, width)
            inputs = (hidden, cos, -cos, key, -key, causal_mask(rows, 128, False, 512))
            ports = pack_inputs(*inputs)
            step = Mock(shared=False)
            update = torch.arange(heads * rows * width).reshape(1, heads, rows, width).float()
            step.return_value = hidden, update, -update
            result = PackedAttention(step, width, hidden=3840, heads=heads, ple=0, capacity=512)(
                **ports
            )
            self.assertIsNone(step.call_args.args[-1])
            for value, actual in zip(inputs, step.call_args.args[:-1], strict=True):
                self.assertTrue(torch.equal(value, actual))
            expected = torch.cat((update, -update), 1).transpose(1, 2).flatten(2)
            self.assertTrue(torch.equal(result[..., 3840:], expected))
            info = dict(
                model="gemma4_unified_text",
                layer=index,
                rows=rows,
                capacity=512,
                packed=True,
                precision="w4a16",
                fixture=False,
                cores=1,
                kind="sliding_attention" if index == 0 else "full_attention",
                cache_owner=index,
                cache_shape=list(key.shape),
                outputs=["result"],
                inputs={k: list(v.shape) for k, v in ports.items()},
            )
            validate_layer(info, index, rows, True)
            with self.assertRaises(ValueError):
                validate_layer(dict(info, cache_owner=23), index, rows, True)
            with self.assertRaises(ValueError):
                validate_layer(dict(info, inputs={}), index, rows, True)

    def test_only_live_rows_are_visible(self):
        for rows in ROWS:
            for occupied in (0, 7, CAPACITY - rows):
                for shared in (False, True):
                    mask = causal_mask(rows, occupied, shared)
                    start = occupied if shared else CAPACITY - rows
                    expected = torch.full((1, 1, rows, CAPACITY), -10000.0)
                    expected[..., :occupied] = 0
                    for i in range(rows):
                        expected[0, 0, i, start : start + i + 1] = 0
                    self.assertTrue(torch.equal(mask, expected))
            with self.assertRaises(ValueError):
                causal_mask(rows, CAPACITY - rows + 1, False)

    def test_producer_and_reader_port_order(self):
        rows = 16
        for shared in (False, True):
            for width in (256, 512):
                slots = CAPACITY if shared else CAPACITY - rows
                hidden = torch.zeros(1, rows, HIDDEN)
                cos = torch.full((1, rows, width), 1.0)
                sin = torch.full_like(cos, 2.0)
                ple = torch.full((1, rows, PLE), 3.0)
                mask = causal_mask(rows, 7, shared)
                key = torch.full((1, HEADS, slots, width), 4.0)
                value = torch.full_like(key, 5.0)
                inputs = (hidden, cos, sin, key, value, mask, ple)
                ports = pack_inputs(*inputs)
                self.assertEqual(ports["history"].shape, (1, 2 * HEADS, slots, width))
                self.assertEqual(ports["bundle"].shape, (1, rows, HIDDEN + 2 * width + PLE + 128))
                result = hidden + 1
                new_key = torch.arange(HEADS * rows * width).float().reshape(1, HEADS, rows, width)
                new_value = -new_key
                step = Mock(shared=shared)
                step.return_value = result if shared else (result, new_key, new_value)
                output = PackedAttention(step, width)(**ports)
                for original, unpacked in zip(inputs, step.call_args.args, strict=True):
                    self.assertTrue(torch.equal(original, unpacked))
                self.assertTrue(torch.equal(output[..., :HIDDEN], result))
                if shared:
                    self.assertEqual(output.shape, result.shape)
                else:
                    updates = output[..., HIDDEN:].reshape(1, rows, 2 * HEADS, width)
                    expected = torch.cat((new_key, new_value), dim=1)
                    self.assertTrue(torch.equal(updates.transpose(1, 2), expected))


if __name__ == "__main__":
    unittest.main()
