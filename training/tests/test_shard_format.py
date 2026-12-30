"""Unit tests for `.azshard` binary sample shard format."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.shard_format import (
    AZSHARD_AUX_FLAG_TOP_Q,
    AZSHARD_EMPTY_ACTION_IDX,
    AZSHARD_FEATURE_DIM,
    AZSHARD_HEADER_SIZE,
    AZSHARD_MAGIC,
    AZSHARD_NUM_ACTIONS,
    AZSHARD_RECORD_SIZE,
    AZSHARD_RECORD_SIZE_V1,
    AZSHARD_RECORD_SIZE_V2,
    AZSHARD_VERSION,
    AZSHARD_VERSION_V1,
    AZSHARD_VERSION_V2,
    RECORD_DTYPE,
    RECORD_DTYPE_V1,
    RECORD_DTYPE_V2,
    AzShardHeader,
    MultiShardReader,
    decode_legal_mask,
    empty_records,
    encode_legal_mask,
    generate_synthetic_shard,
    open_shard_mmap,
    write_shard,
)


class TestAzShardFormat(unittest.TestCase):
    def test_exact_header_and_record_layout(self) -> None:
        self.assertEqual(AZSHARD_HEADER_SIZE, 32)
        self.assertEqual(AZSHARD_RECORD_SIZE_V1, 720)
        self.assertEqual(AZSHARD_RECORD_SIZE_V2, 880)
        self.assertEqual(AZSHARD_RECORD_SIZE, 880)
        self.assertEqual(RECORD_DTYPE_V1.itemsize, 720)
        self.assertEqual(RECORD_DTYPE_V2.itemsize, 880)
        self.assertEqual(RECORD_DTYPE.itemsize, 880)
        self.assertEqual(RECORD_DTYPE.itemsize % 16, 0)

        # Verify exact byte offsets matching Rust `azshard.rs` (v1 0..720 prefix + v2 720..880)
        expected_offsets = {
            "features": 0,
            "policy_target": 512,
            "legal_mask": 664,
            "z_mc": 672,
            "v_mix": 676,
            "steps_rem": 680,
            "p_comp": 684,
            "p_full": 688,
            "q_ratio": 692,
            "tiers_hit": 696,
            "sample_weight": 708,
            "is_full_search": 712,
            "train_aux_flags": 713,
            "pad": 714,
            "pad2": 716,
            "top_q_u": 720,
            "top_q_steps": 760,
            "katago_aux": 800,
            "top_visits": 840,
            "top_act_idx": 860,
            "pad_v2": 870,
        }
        for field, offset in expected_offsets.items():
            self.assertEqual(RECORD_DTYPE_V2.fields[field][1], offset, f"offset mismatch for {field}")

        hdr = AzShardHeader(flags=7, num_records=123456789)
        raw = hdr.pack()
        self.assertEqual(len(raw), 32)
        magic, ver, fdim, nact, flags, nrec, res = struct.unpack("<4sIHHIQQ", raw)
        self.assertEqual(magic, AZSHARD_MAGIC)
        self.assertEqual(ver, AZSHARD_VERSION_V2)
        self.assertEqual(ver, AZSHARD_VERSION)
        self.assertEqual(fdim, AZSHARD_FEATURE_DIM)
        self.assertEqual(nact, AZSHARD_NUM_ACTIONS)
        self.assertEqual(flags, 7)
        self.assertEqual(nrec, 123456789)
        self.assertEqual(res, 0)
        self.assertEqual(AzShardHeader.unpack(raw), hdr)

    def test_zero_copy_mmap_roundtrip_and_multi_shard_reader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "s1_v2.azshard"
            p2 = Path(td) / "s2_v1.azshard"
            generate_synthetic_shard(p1, 137, seed=11, full_search_ratio=0.3, version=AZSHARD_VERSION_V2)
            generate_synthetic_shard(p2, 89, seed=22, full_search_ratio=0.2, version=AZSHARD_VERSION_V1)

            hdr1, mm1 = open_shard_mmap(p1)
            self.assertIsInstance(mm1, np.memmap)
            self.assertEqual(hdr1.version, AZSHARD_VERSION_V2)
            self.assertEqual(hdr1.num_records, 137)
            self.assertEqual(p1.stat().st_size, 32 + 137 * 880)
            self.assertEqual(mm1["features"].shape, (137, 128))
            self.assertEqual(mm1["policy_target"].shape, (137, 38))
            self.assertTrue((mm1["steps_rem"] > 80.0).any())
            self.assertTrue(((mm1["train_aux_flags"] & AZSHARD_AUX_FLAG_TOP_Q) > 0).any())

            hdr2, mm2 = open_shard_mmap(p2)
            self.assertEqual(hdr2.version, AZSHARD_VERSION_V1)
            self.assertEqual(p2.stat().st_size, 32 + 89 * 720)

            with MultiShardReader([p1, p2]) as reader:
                self.assertEqual(len(reader), 226)
                idx = np.array([0, 136, 137, 225, 42], dtype=np.int64)
                batch = reader.take(idx)
                self.assertEqual(batch.dtype, RECORD_DTYPE_V2)
                np.testing.assert_array_equal(batch["features"][0], mm1["features"][0])
                np.testing.assert_array_equal(batch["features"][1], mm1["features"][136])
                # Legacy v1 records promoted cleanly with train_aux_flags=0 and empty top_act_idx
                self.assertEqual(int(batch["train_aux_flags"][2]), 0)
                self.assertTrue((batch["top_act_idx"][2] == AZSHARD_EMPTY_ACTION_IDX).all())
                all_recs = reader.load_all()
                self.assertEqual(len(all_recs), 226)
                self.assertEqual(all_recs.dtype, RECORD_DTYPE_V2)
                np.testing.assert_array_equal(batch["features"][3], all_recs["features"][225])

    def test_legal_mask_bit_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        legal = rng.random((32, AZSHARD_NUM_ACTIONS)) > 0.4
        u64 = encode_legal_mask(legal)
        self.assertEqual(u64.dtype, np.uint64)
        decoded = decode_legal_mask(u64, AZSHARD_NUM_ACTIONS)
        np.testing.assert_array_equal(decoded, legal)

    def test_rejects_corrupt_header_or_truncated_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.azshard"
            rec = empty_records(5)
            write_shard(p, rec)
            raw = bytearray(p.read_bytes())

            # Bad magic
            bad_magic = Path(td) / "bad_magic.azshard"
            b1 = bytearray(raw)
            b1[0:4] = b"XXXX"
            bad_magic.write_bytes(b1)
            with self.assertRaises(ValueError):
                open_shard_mmap(bad_magic)

            # Truncated payload
            trunc = Path(td) / "trunc.azshard"
            trunc.write_bytes(raw[:-16])
            with self.assertRaises(ValueError):
                open_shard_mmap(trunc)


if __name__ == "__main__":
    unittest.main()
