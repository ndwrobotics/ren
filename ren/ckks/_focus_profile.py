"""Small real cyclotomic units and their periodic focused-slot layouts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from flint import acb, arb

from ren.ckks import encoding
from ren.ckks.encoding import RawSlots
from ren.ckks.errors import InvalidParameterError
from ren.poly import Poly
from ren.ring import RingSpec


def _negacyclic_product(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    """Multiply in the small integer ring Z[Y]/(Y^d + 1), without reduction modulo q."""
    d = len(left)
    result = [0] * d
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            k = i + j
            result[k % d] += a * b if k < d else -a * b
    return tuple(result)


def _power(base: tuple[int, ...], power: int) -> tuple[int, ...]:
    if not isinstance(power, int) or isinstance(power, bool) or power <= 0:
        raise InvalidParameterError("profile power must be a positive integer")
    result = (1,) + (0,) * (len(base) - 1)
    while power:
        if power & 1:
            result = _negacyclic_product(result, base)
        power >>= 1
        if power:
            base = _negacyclic_product(base, base)
    return result


@dataclass(frozen=True, slots=True, init=False)
class Profile:
    """A public unit in a small cyclotomic subring and its active slot classes.

    Construct a profile via identity(), half() or quarter(). Arbitrary units
    and allocations are not supported. Its lift to degree N substitutes
    Y = X^(N/d) in its coefficients (d = len(coefficients)).
    """

    coefficients: tuple[int, ...]
    active: tuple[int, ...]

    def __init__(self) -> None:
        raise TypeError("use Profile.identity(), Profile.half() or Profile.quarter()")

    @classmethod
    def _create(cls, coefficients: tuple[int, ...], active: tuple[int, ...]) -> Profile:
        # Only the known real units (or their positive powers) use this factory.
        d = len(coefficients)
        if d < 2 or d & (d - 1):
            raise InvalidParameterError("profile degree must be a power of two at least 2")
        if not active or len(set(active)) != len(active) or any(not 0 <= i < d // 2 for i in active):
            raise InvalidParameterError("profile active classes must be unique indices within the period")
        if any(coefficients[d - k] != -coefficients[k] for k in range(1, d)):
            raise InvalidParameterError("profile factor must be real (conjugation invariant)")
        profile = object.__new__(cls)
        object.__setattr__(profile, "coefficients", coefficients)
        object.__setattr__(profile, "active", active)
        return profile

    @classmethod
    def identity(cls) -> Profile:
        """Ordinary CKKS, with every slot active and factor F = 1."""
        return cls._create((1, 0), (0,))

    @classmethod
    def half(cls, power: int = 1) -> Profile:
        """Use every other slot, with ideal gain power * log2(1 + sqrt(2))."""
        return cls._create(_power((-1, 1, 0, -1), power), (0,))

    @classmethod
    def quarter(cls, power: int = 1) -> Profile:
        """Use every fourth slot, with ideal gain about 10.1142 * power bits."""
        return cls._create(_power((5, -8, 8, -2, 0, 2, -8, 8), power), (0,))

    @property
    def period(self) -> int:
        # For conjugation-invariant factors, the powers-of-five embedding
        # repeats after d/2 slots in any ring containing this subring.
        return len(self.coefficients) // 2

    def capacity(self, n: int) -> int:
        """Number of logical complex slots in a degree-n ring."""
        d = len(self.coefficients)
        if n < d or n & (n - 1):
            raise InvalidParameterError(f"profile of degree {d} requires a power-of-two ring dimension >= {d}")
        return n // d * len(self.active)

    def factor(self, ring: RingSpec) -> Poly:
        """Lift the exact unit into the current polynomial ring."""
        self.capacity(ring.n)
        if self.period == 1:
            return Poly.const(1, ring)
        stride = ring.n // len(self.coefficients)
        coefficients = [0] * ring.n
        coefficients[::stride] = self.coefficients
        return Poly(coefficients, ring)

    def evaluations(self, prec: int) -> tuple[acb, ...]:
        """Evaluate one period in Ren's powers-of-five order.

        Real symmetry permits discarding the imaginary enclosure. The sign
        matters: encoding divides by these values, not their magnitudes.
        Cancellation can be severe for powers of the units, so fail if a
        factor enclosure includes zero at the requested precision.
        """
        if prec <= 0:
            raise InvalidParameterError("profile evaluation precision must be positive")
        if self.period == 1:
            return (acb(1),)
        d = len(self.coefficients)
        result: list[acb] = []
        with encoding.flint_precision(prec):
            exponent = 1
            for _ in range(self.period):
                root = acb(arb(exponent) / d).exp_pi_i()
                value = acb(0)
                for coefficient in reversed(self.coefficients):
                    value = value * root + coefficient
                value = acb(value.real)
                if not value.abs_lower() > 0:
                    raise InvalidParameterError("cannot certify nonzero profile factor; increase prec")
                result.append(value)
                exponent = (5 * exponent) % (2 * d)
        return tuple(result)

    def pack(self, values: RawSlots, n: int) -> np.ndarray:
        """Broadcast or zero-pad logical slots and insert zero guard slots."""
        logical = encoding.slot_array(values, self.capacity(n), dtype=object)
        if self.period == 1:
            return logical
        physical = np.zeros((n // (2 * self.period), self.period), dtype=object)
        physical[:, self.active] = logical.reshape(-1, len(self.active))
        return physical.ravel()

    def unpack(self, physical: Sequence[Any] | np.ndarray) -> list[Any]:
        """Select the active classes from a whole physical slot vector."""
        raw = np.asarray(physical, dtype=object)
        if raw.ndim != 1:
            raise InvalidParameterError(f"physical slots must be one-dimensional, got shape {raw.shape}")
        self.capacity(2 * raw.size)
        return raw.reshape(-1, self.period)[:, self.active].ravel().tolist()
