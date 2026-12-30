"""Independent numerical checks, without using profile code as an oracle."""

from dataclasses import replace
from math import inf

from flint import acb, arb
import pytest

from ren.bigfloat import BigFloat
from ren.ckks import CKKSLevel, CKKSParams, focused
from ren.ckks.encoding import flint_precision
from ren.ckks.utils import select_moduli
from ren.dtype import dtypes
from ren.poly import Poly
from tests.ckks.focused_precision import WORK_PRECISION, diagnostics, direct_embedding, half_evaluations, reference_product, seeded_inputs


def test_precision_diagnostics_resolve_sub_binary64_errors():
    with flint_precision(WORK_PRECISION):
        reference = [acb(1), acb(1), acb(1)]
        physical = [acb(1 + arb(2) ** -80), acb(1) / 32, acb(1 + arb(2) ** -100), acb(0), acb(1), acb(0), acb(0), acb(0)]
        result = diagnostics(physical, reference, period=2)
        assert result.data_error == pytest.approx(2**-80, abs=0)
        assert result.worst_bits == pytest.approx(80)
        assert result.median_bits == pytest.approx(100)
        assert result.exact_zero_count == 1
        assert result.guard_max == pytest.approx(1 / 32)
        assert result.unused_data_max == 0

        exact = diagnostics(reference, reference, period=1)
        assert exact.worst_bits == exact.median_bits == inf
        assert exact.exact_zero_count == 3
        assert exact.guard_max is None
        assert exact.unused_data_max is None

        predicted_product = [acb(1), acb(1) / 64, acb(1), acb(0), acb(1), acb(0), acb(0), acb(0)]
        product = diagnostics(physical, reference, period=2, predicted_product=predicted_product)
        assert product.data_product_residual == pytest.approx(2**-80, abs=0)
        assert product.guard_product_residual == pytest.approx(1 / 64)


def test_seeded_reference_is_reproducible_and_exact_for_small_products():
    a, b = seeded_inputs(17, 4, 2)
    a2, b2 = seeded_inputs(17, 4, 2)
    with flint_precision(WORK_PRECISION):
        assert all((x - y).abs_upper() == 0 for x, y in zip(a + b, a2 + b2, strict=True))
        assert all(arb(93) / 100 < abs(z) <= 1 for z in a + b)
        expected = acb(arb(3) / 16, arb(1) / 4)
        assert (reference_product([acb(arb(1) / 2, arb(1) / 4)], [acb(arb(1) / 2, arb(1) / 4)])[0] - expected).abs_upper() == 0


@pytest.fixture
def tiny_params() -> CKKSParams:
    n = 16
    q = select_moduli(n=n, num_primes=2, bit_length=30)
    p = select_moduli(n=n, num_primes=2, bit_length=30, exclude=set(q))
    return CKKSParams.from_levels(
        n=n,
        dtype=dtypes.uint32,
        levels=(CKKSLevel(moduli=q, scale=BigFloat(2) ** 40),),
        ks_primes=p,
        ks_digit_sizes=(len(q),),
        log_range=0,
        security=None,
    )


def _round_half_encode_reference(values: list[acb], n: int, scale: int, power: int) -> list[int]:
    """Direct real-projection formula for the inverse canonical embedding."""
    with flint_precision(WORK_PRECISION):
        slots = [acb(0)] * (n // 2)
        factor, _ = half_evaluations(power)
        slots[: 2 * len(values) : 2] = [z / factor for z in values]
        coeffs = []
        for k in range(n):
            total = arb(0)
            for i, z in enumerate(slots):
                exponent = -(pow(5, i, 2 * n) * k) % (2 * n)
                root = acb(arb(exponent) / n).exp_pi_i()
                total += (z * root).real
            scaled = total * (2 * scale) / n
            # Fixture deliberately avoids exact half-unit ties.
            rounded = (scaled - arb(1) / 2).ceil() if scaled < 0 else (scaled + arb(1) / 2).floor()
            integer = rounded.unique_fmpz()
            assert integer is not None
            coeffs.append(int(integer))
        return coeffs


@pytest.mark.parametrize("power", [1, 3, 8])
def test_half_encoding_and_error_shape_against_direct_embedding(tiny_params, power):
    """Check divide-before-rounding, Ren slot order, and signed restoration.

    Construct an independent integer coefficient oracle and inject the exact
    same deterministic error into every profile. These tiny fixtures are well
    within the modulus, so direct unmodded restoration is a valid oracle.
    """
    with tiny_params.context(encoding_precision_bits=WORK_PRECISION), flint_precision(WORK_PRECISION):
        values = [acb(arb(7) / 16, -arb(3) / 8), acb(-arb(5) / 16, arb(1) / 32), acb(arb(9) / 16)]
        scale = int(tiny_params.scale(0))
        pt = focused.encode(values, profile=focused.Profile.half(power=power), msg_bound=1)
        coeffs = _round_half_encode_reference(values, tiny_params.n, scale, power)
        assert pt.m.to_centered_list() == coeffs

        factors = half_evaluations(power)
        expected = [z * factors[i % 2] / scale for i, z in enumerate(direct_embedding(coeffs))]
        actual = focused._decode_physical(pt, prec=WORK_PRECISION)
        assert all((a - b).abs_upper() < arb(2) ** -120 for a, b in zip(actual, expected, strict=True))

        error = [3, -2, 0, 1] + [0] * (tiny_params.n - 4)
        perturbed = replace(pt, m=pt.m + Poly(error, pt.ring))
        recovered = focused._decode_physical(perturbed, prec=WORK_PRECISION)
        reference_error = [z * factors[i % 2] / scale for i, z in enumerate(direct_embedding(error))]
        assert all((new - old - delta).abs_upper() < arb(2) ** -120 for new, old, delta in zip(recovered, actual, reference_error, strict=True))


def test_restore_before_centering_even_when_stored_phase_wraps(tiny_params):
    with tiny_params.context(encoding_precision_bits=WORK_PRECISION), flint_precision(WORK_PRECISION):
        power = 32
        values = [acb(arb(7) / 16, -arb(3) / 8), acb(arb(2) / 3)]
        scale = int(tiny_params.scale(0))
        coeffs = _round_half_encode_reference(values, tiny_params.n, scale, power)
        pt = focused.encode(values, profile=focused.Profile.half(power=power), msg_bound=1)
        # The stored polynomial itself cannot be centered to the original
        # integer lift, but its restored phase still fits the modulus.
        assert max(map(abs, coeffs)) > pt.ring.q // 2
        assert pt.m.to_centered_list() != coeffs
        factors = half_evaluations(power)
        expected = [z * factors[i % 2] / scale for i, z in enumerate(direct_embedding(coeffs))]
        actual = focused._decode_physical(pt, prec=WORK_PRECISION)
        assert all((a - b).abs_upper() < arb(2) ** -120 for a, b in zip(actual, expected, strict=True))
