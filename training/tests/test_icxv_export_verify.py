"""Unit tests for ICXV abi=1 export, pure-Python verification, forward parity, and tamper detection."""

from __future__ import annotations

import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import torch

from training.export_icxv import (
    FLAG_HAS_FILM,
    FLAG_HAS_HEAD_ACT,
    HEADER_STRUCT,
    ICXV_HEADER_SIZE,
    ICXV_TRAILER_SIZE,
    TLV_FLAG_REQUIRED,
    TLV_HEADER_STRUCT,
    export_icxv,
    fnv1a_64,
    serialize_icxv_bytes,
)
from training.model import (
    DEFAULT_ACTIONS_38,
    CraftV1Config,
    CraftV1Net,
)
from training.verify_icxv import (
    IcxvFormatError,
    parse_icxv_bytes,
    parse_icxv_file,
    verify_against_pytorch,
)


def _init_nonzero_film(model: CraftV1Net) -> None:
    """Give FiLM fc2 non-zero weights so FiLM path is non-trivially exercised."""
    if model.film is not None:
        torch.nn.init.normal_(model.film.fc2.weight, mean=0.0, std=0.08)
        torch.nn.init.normal_(model.film.fc2.bias, mean=0.0, std=0.05)


class TestIcxvExportVerify(unittest.TestCase):
    def test_fnv1a_64_reference_vectors(self) -> None:
        self.assertEqual(fnv1a_64(b""), 0xCBF29CE484222325)
        self.assertEqual(fnv1a_64(b"a"), 0xAF63DC4C8601EC8C)
        self.assertEqual(fnv1a_64(b"foobar"), 0x85944171F73967E8)

    def test_export_and_verify_preln_silu_and_swiglu_fp32_and_fp16(self) -> None:
        torch.manual_seed(2026)
        with tempfile.TemporaryDirectory() as td:
            for backbone in ("preln_silu", "preln_swiglu"):
                model = CraftV1Net(CraftV1Config(backbone=backbone, hidden_dim=256, num_blocks=4))
                _init_nonzero_film(model)

                for dt, tol in (("fp32", 1e-5), ("fp16", 1e-3)):
                    out_p = Path(td) / f"{backbone}_{dt}.icxv"
                    export_icxv(model, out_p, weight_dtype=dt, metadata={"tag": backbone})

                    parsed = parse_icxv_file(out_p)
                    hdr = parsed.header
                    self.assertEqual(hdr.magic, b"ICXV")
                    self.assertEqual(hdr.abi_version, 1)
                    self.assertEqual(hdr.header_size, 64)
                    self.assertEqual(hdr.flags, FLAG_HAS_FILM | FLAG_HAS_HEAD_ACT)
                    self.assertEqual(hdr.feature_dim, 128)
                    self.assertEqual(hdr.hidden_dim, 256)
                    self.assertEqual(hdr.ff_dim, 256 if backbone == "preln_silu" else 176)
                    self.assertEqual(hdr.num_blocks, 4)
                    self.assertEqual(hdr.num_actions, 38)
                    self.assertEqual(hdr.num_value_logits, 38)
                    self.assertEqual(hdr.feature_mask_lo, 0x0FFF)
                    self.assertEqual(hdr.feature_mask_hi, 0)
                    self.assertEqual(hdr.tensor_offset % 16, 0)
                    self.assertEqual(
                        hdr.tensor_offset + hdr.tensor_bytes + ICXV_TRAILER_SIZE,
                        out_p.stat().st_size,
                    )
                    self.assertEqual(parsed.actions, DEFAULT_ACTIONS_38)
                    self.assertEqual(parsed.actions[35:], ("FinalAppraisal", "TrainedEye", "MaterialMiracle"))
                    self.assertIsNotNone(parsed.film_spec)
                    assert parsed.film_spec is not None
                    self.assertEqual(parsed.film_spec.cond_indices, (121, 122, 123, 124, 125))
                    self.assertEqual(parsed.film_spec.apply_mask, 0x1F)
                    self.assertAlmostEqual(parsed.film_spec.scale_bound, 0.5, places=6)

                    rep = verify_against_pytorch(out_p, model, atol_fp32=1e-5, atol_fp16=1e-3)
                    self.assertLess(rep["policy_max_err"], tol)
                    self.assertLess(rep["value_max_err"], tol)
                    self.assertLess(rep["root_fold_max_err"], 1e-5)

    def test_export_no_film_and_no_head_act_variant(self) -> None:
        torch.manual_seed(99)
        model = CraftV1Net(
            CraftV1Config(
                backbone="preln_silu",
                hidden_dim=64,
                num_blocks=2,
                has_film=False,
                has_head_act=False,
            )
        )
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "no_film.icxv"
            export_icxv(model, out_p, weight_dtype="fp32")
            parsed = parse_icxv_file(out_p)
            self.assertEqual(parsed.header.flags, 0)
            self.assertIsNone(parsed.film_spec)
            rep = verify_against_pytorch(out_p, model)
            self.assertLess(rep["policy_max_err"], 1e-5)

    def test_export_rejects_preln_silu_ff_dim_mismatch(self) -> None:
        bad_model = CraftV1Net(
            CraftV1Config(backbone="preln_silu", hidden_dim=64, ff_dim=128, num_blocks=2)
        )
        with self.assertRaises(ValueError):
            serialize_icxv_bytes(bad_model, weight_dtype="fp32")

    def test_tamper_detection_and_unknown_tlv_rules(self) -> None:
        torch.manual_seed(11)
        model = CraftV1Net(CraftV1Config(backbone="preln_silu", hidden_dim=64, num_blocks=2))
        _init_nonzero_film(model)
        good = serialize_icxv_bytes(model, weight_dtype="fp32")

        # 1. Flip 1 byte in header -> checksum fails
        b_hdr = bytearray(good)
        b_hdr[14] ^= 0x01
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(bytes(b_hdr))

        # 2. Flip 1 byte in tensor payload -> checksum fails
        b_ten = bytearray(good)
        b_ten[-60] ^= 0x80
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(bytes(b_ten))

        # 3. Flip 1 byte in FNV-1a-64 trailer -> fails
        b_fnv = bytearray(good)
        b_fnv[-40] ^= 0x01
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(bytes(b_fnv))

        # 4. Flip 1 byte in SHA-256 trailer -> fails
        b_sha = bytearray(good)
        b_sha[-1] ^= 0x01
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(bytes(b_sha))

        # 5. Truncated file -> fails
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(good[:-4])

        # 6. Inject unknown OPTIONAL vs REQUIRED TLV (with valid recomputed checksums)
        def _inject_tlv(tag: int, flags: int, payload: bytes) -> bytes:
            fields = list(HEADER_STRUCT.unpack_from(good, 0))
            old_tlv_count = fields[3]
            old_tensor_off = fields[17]
            tensor_bytes = fields[18]
            # Locate exact end of existing TLVs
            cur = ICXV_HEADER_SIZE
            for _ in range(old_tlv_count):
                _, _, l = TLV_HEADER_STRUCT.unpack_from(good, cur)
                cur += 8 + l + ((4 - (l % 4)) % 4)
            extra = TLV_HEADER_STRUCT.pack(tag, flags, len(payload)) + payload + (
                b"\x00" * ((4 - (len(payload) % 4)) % 4)
            )
            new_tlvs = good[ICXV_HEADER_SIZE:cur] + extra
            after = ICXV_HEADER_SIZE + len(new_tlvs)
            align_pad = (16 - (after % 16)) % 16
            new_tensor_off = after + align_pad
            fields[3] = old_tlv_count + 1
            fields[17] = new_tensor_off
            new_hdr = HEADER_STRUCT.pack(*fields)
            tensors = good[old_tensor_off : old_tensor_off + tensor_bytes]
            body = new_hdr + new_tlvs + (b"\x00" * align_pad) + tensors
            return body + struct.pack("<Q", fnv1a_64(body)) + hashlib.sha256(body).digest()

        # Unknown optional TLV (flags=0) MUST be ignored cleanly
        with_opt = _inject_tlv(0x7F01, 0, b"hello")
        parsed_opt = parse_icxv_bytes(with_opt)
        self.assertEqual(parsed_opt.header.tlv_count, parse_icxv_bytes(good).header.tlv_count + 1)

        # Unknown required TLV (flags=1) MUST be rejected
        with_req = _inject_tlv(0x7F02, TLV_FLAG_REQUIRED, b"boom")
        with self.assertRaises(IcxvFormatError):
            parse_icxv_bytes(with_req)

    def test_fp16_verify_sharpened_logits_magnitude_aware_and_decoded_guards(self) -> None:
        torch.manual_seed(2026)
        model = CraftV1Net(
            CraftV1Config(backbone="preln_silu", hidden_dim=128, num_blocks=2, has_film=True)
        )
        _init_nonzero_film(model)
        with torch.no_grad():
            # Sharpen policy & value heads so raw logits reach ~15-25 (mimicking trained RL policy)
            # where 10-bit FP16 mantissa causes >5e-3 raw logit drift while decoded prob/value stay <5e-3.
            model.policy_head.weight.mul_(12.0)
            model.policy_head.bias.copy_(torch.linspace(-18.0, 12.0, model.num_actions))
            model.value_head.weight.mul_(4.0)
            model.value_head.bias.copy_(torch.linspace(-6.0, 6.0, model.num_value_logits))

        with tempfile.TemporaryDirectory(prefix="icxv_sharp_fp16_") as td:
            p16 = Path(td) / "sharp_fp16.icxv"
            export_icxv(model, p16, weight_dtype="fp16")
            rep = verify_against_pytorch(p16, model, num_samples=16, seed=99)
            # Confirm raw policy logit drift really exceeded old 5e-3 cap while decoded metrics stayed tight
            self.assertGreater(rep["policy_max_err"], 5e-3)
            self.assertLessEqual(rep["exact_math_err"], 1e-4)
            self.assertLessEqual(rep["policy_prob_max_err"], 5e-3)
            self.assertLessEqual(rep["u_max_err"], 5e-3)
            self.assertLessEqual(rep["steps_max_err"], 0.15)
            self.assertLessEqual(rep["aux_max_err"], 5e-3)

            # Corrupting decoded probability/value beyond 5e-3 must STILL fail verification
            with torch.no_grad():
                model.policy_head.bias[-1] += 0.5
            with self.assertRaises(AssertionError):
                verify_against_pytorch(p16, model, num_samples=16, seed=99)


if __name__ == "__main__":
    unittest.main()
