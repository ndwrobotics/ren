"""Exact unit algebra, embedding order and logical/physical slot layout."""

import math
from dataclasses import FrozenInstanceError
from fractions import Fraction

import numpy as np
import pytest
from flint import acb, arb

from ren.bigfloat import BigFloat
from ren.ckks import encoding
from ren.ckks._focus_profile import Profile
from ren.ckks.errors import InvalidParameterError
from ren.ring import RingSpec


def _unit_determinant(coefficients: tuple[int, ...]) -> Fraction:
    """Exact determinant of multiplication by U, using rational elimination."""
    d = len(coefficients)
    # Column j is the image of Y^j under multiplication by U.
    matrix = [[Fraction(coefficients[(i - j) % d] * (1 if i >= j else -1)) for j in range(d)] for i in range(d)]
    determinant = Fraction(1)
    for k in range(d):
        pivot = next((i for i in range(k, d) if matrix[i][k]), None)
        if pivot is None:
            return Fraction(0)
        if pivot != k:
            matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
            determinant = -determinant
        determinant *= matrix[k][k]
        for i in range(k + 1, d):
            ratio = matrix[i][k] / matrix[k][k]
            for j in range(k + 1, d):
                matrix[i][j] -= ratio * matrix[k][j]
    return determinant


@pytest.mark.parametrize("profile", [Profile.identity(), Profile.half(), Profile.half(16), Profile.quarter(), Profile.quarter(3)])
def test_profile_real_unit(profile: Profile):
    coefficients = profile.coefficients
    assert _unit_determinant(coefficients) == 1
    assert all(coefficients[-k] == -coefficients[k] for k in range(1, len(coefficients)))
    with encoding.flint_precision(256):
        evaluations = profile.evaluations(256)
        assert len(evaluations) == profile.period
        assert all(value.imag == 0 for value in evaluations)
        product = math.prod((abs(value) for value in evaluations), start=arb(1))
        assert abs(product - 1) < arb(2) ** -128


@pytest.mark.parametrize("power", [1, 2, 4, 8, 16])
def test_half_evaluations_closed_form(power):
    with encoding.flint_precision(256):
        data, guard = Profile.half(power).evaluations(256)
        root = arb(2).sqrt()
        assert (data - (root - 1) ** power).abs_upper() < arb(2) ** -128
        assert (guard - (-root - 1) ** power).abs_upper() < arb(2) ** -128
        assert data.real > 0
        assert guard.real * (-1) ** power > 0


def test_quarter_evaluation_order_and_signs():
    with encoding.flint_precision(128):
        values = Profile.quarter().evaluations(128)
        assert [math.log2(float(abs(value))) for value in values] == pytest.approx([-10.1142, 1.9584, 5.0280, 3.1278], abs=1e-4)
        # Independent real closed form for the polynomial using cosines.
        for i, value in enumerate(values):
            theta = math.pi * pow(5, i, 16) / 8
            expected = 5 - 16 * math.cos(theta) + 16 * math.cos(2 * theta) - 4 * math.cos(3 * theta)
            assert float(value.real) == pytest.approx(expected, abs=1e-13)


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("base,powered", [(Profile.half(), Profile.half(5)), (Profile.quarter(), Profile.quarter(5))])
def test_factor_lift_and_powers(n, base, powered):
    ring = RingSpec(n, (257, 65537))
    factor = powered.factor(ring)
    expected = [0] * n
    expected[:: n // len(powered.coefficients)] = powered.coefficients
    assert factor.tolist() == [c % ring.q for c in expected]
    base_factor = base.factor(ring)
    repeated = base_factor
    for _ in range(4):
        repeated = repeated * base_factor
    assert factor.equals(repeated)


@pytest.mark.parametrize("n", [8, 16, 32])
@pytest.mark.parametrize("profile", [Profile.identity(), Profile.half(3), Profile.quarter(3)])
def test_factor_evaluations_match_ren_order(n, profile):
    ring = RingSpec(n, (257, 65537))
    # Compare the actual lifted integer polynomial, decoded using Ren's
    # canonical embedding, to the periodic small-ring evaluations.
    with encoding.flint_precision(128):
        slots = encoding._decode(profile.factor(ring), scale=BigFloat(1), prec=128)
        evaluations = profile.evaluations(128)
        for i, value in enumerate(slots):
            assert (value - evaluations[i % profile.period]).abs_upper() < arb(2) ** -85


@pytest.mark.parametrize(
    "profile,expected",
    [
        (Profile.identity(), [1, 2, 3, 0, 0, 0, 0, 0]),
        (Profile.half(), [1, 0, 2, 0, 3, 0, 0, 0]),
        (Profile.quarter(), [1, 0, 0, 0, 2, 0, 0, 0]),
    ],
)
def test_profile_layout(profile, expected):
    logical = [1, 2, 3][: profile.capacity(16)]
    packed = profile.pack(logical, 16)
    assert packed.tolist() == expected
    assert profile.unpack(packed) == logical + [0] * (profile.capacity(16) - len(logical))
    broadcast = profile.pack(1 + 2j, 16)
    assert profile.unpack(broadcast) == [1 + 2j] * profile.capacity(16)
    assert all(value == 0 for i, value in enumerate(broadcast) if i % profile.period not in profile.active)
    with encoding.flint_precision(128):
        precise = acb(arb(1) + arb(2) ** -80, arb(2) ** -90)
        assert profile.unpack(profile.pack([precise], 16))[0] is precise
    with pytest.raises(InvalidParameterError, match="too many slots"):
        profile.pack([0] * (profile.capacity(16) + 1), 16)
    with pytest.raises(InvalidParameterError, match="one-dimensional"):
        profile.pack(np.ones((1, 1)), 16)


def test_profile_validation():
    with pytest.raises(TypeError):
        Profile()
    for power in (0, -1):
        with pytest.raises(InvalidParameterError, match="positive integer"):
            Profile.half(power)
    profile = Profile.quarter()
    for active in ((), (0, 0), (-1,), (profile.period,)):
        with pytest.raises(InvalidParameterError, match="active classes"):
            Profile._create(profile.coefficients, active)
    with pytest.raises(FrozenInstanceError):
        setattr(profile, "active", (1,))
    for n in (2, 4, 12):
        with pytest.raises(InvalidParameterError, match="ring dimension"):
            profile.capacity(n)
    with pytest.raises(InvalidParameterError, match="one-dimensional"):
        profile.unpack([[0] * 4])
    with pytest.raises(InvalidParameterError, match="ring dimension"):
        profile.unpack([0] * 3)
    with pytest.raises(InvalidParameterError, match="precision"):
        profile.evaluations(0)
    with pytest.raises(InvalidParameterError, match="increase prec"):
        Profile.half(64).evaluations(53)
    assert Profile.half(4) == Profile.half(4)
    assert hash(Profile.half(4)) == hash(Profile.half(4))
    assert Profile.half(4) != Profile.half(5)
