"""Focused CKKS integration and identity regressions."""

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
from flint import acb, arb

import ren
from ren.bigfloat import BigFloat
from ren.ckks import CKKSKeySet, CKKSLevel, CKKSParams, Ciphertext, MultipartyParams, encode, encrypt, focused, keygen
from ren.ckks import encoding
from ren.ckks.errors import InvalidParameterError, ParameterMismatchError
from ren.ckks.utils import select_moduli
from ren.dtype import dtypes
from tests.ckks.params import non_prefix_params, small_params


@pytest.fixture(scope="module")
def keys() -> CKKSKeySet:
    # Keep FLINT integration tests small even when a native backend is selected.
    ren.random.seed(42)
    return keygen(small_params()).realize()


@pytest.fixture(scope="module")
def codec_params() -> CKKSParams:
    # Deliberately insecure small ring for numerical tests, with a 100-bit scale.
    n = 64
    moduli = select_moduli(n=n, num_primes=5, bit_length=30)
    return CKKSParams.from_levels(
        n=n,
        dtype=dtypes.uint32,
        levels=(CKKSLevel(moduli=moduli, scale=BigFloat(2) ** 100),),
        ks_primes=select_moduli(n=n, num_primes=1, bit_length=30, exclude=set(moduli)),
        ks_digit_sizes=(len(moduli),),
        log_range=0,
        security=None,
    )


@pytest.mark.parametrize("profile", [focused.Profile.identity(), focused.Profile.half(8), focused.Profile.quarter(2)])
def test_focused_precise_codec(codec_params, profile):
    with encoding.flint_precision(256):
        values = [acb(1 + arb(2) ** -80, arb(2) ** -90), acb(-0.25, 0.5)]
        with codec_params.context(encoding_precision_bits=256):
            pt = focused.encode(values, profile=profile, msg_bound=2)
            decoded = focused.decode_acb(pt)
            physical = focused._decode_physical(pt)
            expected = values + [acb(0)] * (profile.capacity(codec_params.n) - len(values))
            assert all(abs(actual - target) < arb(2) ** -90 for actual, target in zip(decoded, expected, strict=True))
            assert abs(decoded[0] - acb(1, arb(2) ** -90)) > arb(2) ** -81
            assert all(abs(value) < arb(2) ** -70 for i, value in enumerate(physical) if i % profile.period not in profile.active)


def test_identity_encoding_exact(keys: CKKSKeySet):
    with keys.context(encoding_precision_bits=128):
        for values in (0.125 + 0.25j, [0.125, 0.25j, -0.5]):
            ordinary = encode(values, msg_bound=1)
            shaped = focused.encode(values, profile=focused.Profile.identity(), msg_bound=1)
            assert ordinary.m.equals(shaped.m)
            assert ordinary.noise_info == shaped.noise_info


def _as_focused(ct: Ciphertext) -> focused.Ciphertext:
    # Same RLWE pair, not independently randomized encryptions.
    from ren.ckks._rlwe import RLWECiphertext

    return focused.Ciphertext(RLWECiphertext(a=ct.a, b=ct.b, noise_info=ct.noise_info), focused.Profile.identity())


def _assert_same(ordinary: Ciphertext, shaped: focused.Ciphertext) -> None:
    assert ordinary.a.equals(shaped.rlwe.a)
    assert ordinary.b.equals(shaped.rlwe.b)


def test_identity_arithmetic_exact(keys: CKKSKeySet):
    with keys.context(encoding_precision_bits=128):
        ordinary_x = encrypt(encode([0.125, 0.25, 0.5], msg_bound=1)).realize()
        ordinary_y = encrypt(encode([0.25j, -0.125, 0.5], msg_bound=1)).realize()
        x, y = _as_focused(ordinary_x), _as_focused(ordinary_y)
        _assert_same(ordinary_x + ordinary_y, x + y)
        _assert_same(ordinary_x - ordinary_y, x - y)
        _assert_same(-ordinary_x, -x)
        _assert_same(ordinary_x * ordinary_y, x * y)
        _assert_same(ordinary_x * ordinary_x + ordinary_x, x * x + x)
        _assert_same(ordinary_x.to_level(x.level - 2), x.to_level(x.level - 2))


@pytest.mark.parametrize("profile", [focused.Profile.identity(), focused.Profile.half(8), focused.Profile.quarter(1)])
def test_focused_arithmetic(keys: CKKSKeySet, profile):
    values = [0.125, 0.25 + 0.25j, 0.5]
    other = [0.25j, -0.125, 0.5]
    with keys.context(encoding_precision_bits=128):
        x = focused.encode(values, profile=profile, msg_bound=1).encrypt().realize()
        y = focused.encode(other, profile=profile, msg_bound=1).encrypt().realize()
        assert x.realize() is x
        assert len(x.polys()) == 2
        assert focused.decode(focused.decrypt(x), length=3) == pytest.approx(values, abs=1e-7)
        cases = [
            (x + y, [a + b for a, b in zip(values, other, strict=True)], x.level),
            (x - y, [a - b for a, b in zip(values, other, strict=True)], x.level),
            (-x, [-a for a in values], x.level),
            (x * y, [a * b for a, b in zip(values, other, strict=True)], x.level - 1),
            (x * x + x, [a * a + a for a in values], x.level - 1),
            ((x * x) * (y * y), [a * a * b * b for a, b in zip(values, other, strict=True)], x.level - 2),
        ]
        for result, expected, level in cases:
            assert result.profile == profile
            assert result.level == level
            assert focused.decode(focused.decrypt(result), length=3) == pytest.approx(expected, abs=1e-7)


def test_shared_fresh_error_is_shaped(keys: CKKSKeySet):
    profile = focused.Profile.half(8)
    with keys.context(encoding_precision_bits=256), encoding.flint_precision(256):
        baseline = focused.encode([0.125, 0.25], profile=focused.Profile.identity(), msg_bound=1)
        shaped = focused.encode([0.125, 0.25], profile=profile, msg_bound=1)
        ren.random.seed(919)
        a = baseline.encrypt().realize()
        ren.random.seed(919)
        b = shaped.encrypt().realize()
        a_phase = focused.decrypt(a).m
        b_phase = focused.decrypt(b).m
        error = a_phase - baseline.m
        assert error.equals(b_phase - shaped.m)
        original = encoding._decode(error, scale=baseline.scale, prec=256)
        restored = encoding._decode(error * profile.factor(shaped.ring), scale=shaped.scale, prec=256)
        f = profile.evaluations(256)
        assert all(abs(y - x * f[i % 2]) < arb(2) ** -190 for i, (x, y) in enumerate(zip(original, restored, strict=True)))


def test_restore_after_stored_wrap(keys: CKKSKeySet):
    # Broadcast makes the stored representative live in the degree-four
    # subring. Its ideal coefficients exceed Q/2 by many orders of magnitude.
    profile = focused.Profile.half(32)
    with keys.context(encoding_precision_bits=256), encoding.flint_precision(256):
        pt = focused.encode(0.5, profile=profile, msg_bound=1, level=0)
        ideal_stored_slot = acb(0.5) / profile.evaluations(256)[0]
        centered_slots = encoding._decode(pt.m, scale=pt.scale, prec=256)
        assert abs(centered_slots[0] - ideal_stored_slot) > 1
        decoded = focused.decode_acb(pt)
        assert all(abs(value - 0.5) < arb(2) ** -65 for value in decoded)


def test_focused_nonprefix_alignment():
    params = non_prefix_params()
    ren.random.seed(82)
    keys = keygen(params).realize()
    with keys.context(encoding_precision_bits=128):
        profile = focused.Profile.half(4)
        x = focused.encode([0.125, 0.25], profile=profile, msg_bound=1, level=3).encrypt()
        y = focused.encode([0.25, -0.5j], profile=profile, msg_bound=1, level=2).encrypt()
        # 3 -> 2 has non-prefix bases.
        assert not params.ring_at(2).is_quotient_of(params.ring_at(3))
        for result, expected in (
            (x + y, [0.375, 0.25 - 0.5j]),
            (x * y, [0.03125, -0.125j]),
            (x * x + x, [0.140625, 0.3125]),
        ):
            assert focused.decode(focused.decrypt(result), length=2) == pytest.approx(expected, abs=1e-6)


def test_focused_rejects_invalid_operations(keys: CKKSKeySet):
    with keys.context(encoding_precision_bits=128):
        profile = focused.Profile.half(4)
        x = focused.encode(0.125, profile=profile, msg_bound=1).encrypt()
        y = focused.encode(0.125, profile=focused.Profile.half(8), msg_bound=1).encrypt()
        ordinary = encrypt(encode(0.125, msg_bound=1))
        with pytest.raises(TypeError, match="raw RLWE pair"):
            focused.Ciphertext(ordinary, profile)
        for op in (lambda: x + y, lambda: x - y, lambda: x * y):
            with pytest.raises(ParameterMismatchError, match="profiles"):
                op()
        with pytest.raises(TypeError, match="focused ciphertexts"):
            x + cast(Any, ordinary)
        with pytest.raises(TypeError, match="focused ciphertexts"):
            x * cast(Any, 2)
        with pytest.raises(InvalidParameterError):
            x.to_level(-1)
        with pytest.raises(InvalidParameterError):
            x.to_level(x.level + 1)
        with pytest.raises(InvalidParameterError, match="level 0"):
            at_zero = x.to_level(0)
            at_zero * at_zero
        with pytest.raises(InvalidParameterError, match="precision"):
            focused.encode(0.25, profile=profile, msg_bound=1, prec=53)
        with pytest.raises(InvalidParameterError, match="too many slots"):
            focused.encode([0] * (profile.capacity(x.ring.n) + 1), profile=profile, msg_bound=1)

    with replace(keys, rlk=None).context(encoding_precision_bits=128):
        with pytest.raises(RuntimeError, match="relinearization"):
            x * x
    with keys.params.context():
        with pytest.raises(RuntimeError, match="secret key"):
            focused.encode(0.125, profile=profile, msg_bound=1).encrypt()
        with pytest.raises(RuntimeError, match="secret key"):
            focused.decrypt(x)
    with CKKSKeySet(params=keys.params, multiparty=MultipartyParams(num_parties=2)).context():
        with pytest.raises(InvalidParameterError, match="multiparty"):
            focused.encode(0.125, profile=profile, msg_bound=1)
    for options in ({"strict_noise_bounds": True}, {"track_plaintext_values": True}):
        with keys.context(**options):
            with pytest.raises(InvalidParameterError, match="strict noise bounds or plaintext value tracking"):
                focused.encode(0.125, profile=profile, msg_bound=1)


def test_focused_numpy_scalars(codec_params):
    with codec_params.context(encoding_precision_bits=128):
        profile = focused.Profile.half(2)
        values = [np.int64(1), np.float32(0.25), np.complex64(0.5j)]
        pt = focused.encode(cast(Any, values), profile=profile, msg_bound=1)
        assert focused.decode(pt, length=3) == pytest.approx([1, 0.25, 0.5j])
