"""Experimental focused CKKS: a public cyclotomic unit shapes stored-phase error.

A value with profile F represents the ordinary slots of F * (b + a*s)
modulo Q, decoded at the scheduled scale. Guards target zero; no guard
stability or overflow certificate is provided in this milestone.
"""

from dataclasses import dataclass, replace
from math import inf
from operator import index

import numpy as np
from flint import acb

from ren.bigfloat import BigFloat, FloatLike
from ren.container import PolyContainer
from ren.poly import Poly
from ren.ring import RingSpec

from . import encoding
from ._focus_profile import Profile
from ._rlwe import RLWECiphertext, _fresh_encryption_noise
from .ckks import _keyswitch, _tensor_product
from .context import CKKSContext, context
from .encoding import RawSlots
from .errors import InvalidParameterError, ParameterMismatchError
from .metadata import CKKSNoiseInfo

__all__ = ["Profile", "Plaintext", "Ciphertext", "encode", "encrypt", "decrypt", "decode", "decode_acb"]


def _context() -> CKKSContext:
    ctx = context()
    if ctx.strict_noise_bounds or ctx.track_plaintext_values:
        raise InvalidParameterError("focused CKKS does not support strict noise bounds or plaintext value tracking")
    if ctx.multiparty is not None:
        raise InvalidParameterError("focused CKKS does not support multiparty contexts")
    return ctx


def _level(ring: RingSpec) -> int:
    params = _context().params
    level = params.level_of_ring(ring)
    if level > params.default_level:
        raise InvalidParameterError("focused CKKS does not support reserved bootstrapping levels")
    return level


def _after_rounding(info: CKKSNoiseInfo) -> CKKSNoiseInfo:
    # Ren's rescale and transition bounds exclude error from rounding the RLWE
    # components. Retain the formal scaled message bound, not an accuracy bound.
    return CKKSNoiseInfo(msg_bound=info.msg_bound, noise_bound=inf, noise_heuristic_bound=inf)


@dataclass(frozen=True, slots=True)
class Plaintext(PolyContainer):
    """Stored polynomial, not the restored message; metadata is in stored units."""

    m: Poly
    profile: Profile
    noise_info: CKKSNoiseInfo

    def __post_init__(self) -> None:
        if not isinstance(self.profile, Profile) or not isinstance(self.m, Poly):
            raise TypeError("focused plaintext requires a stored polynomial and a profile")
        self.profile.capacity(self.ring.n)

    @property
    def ring(self) -> RingSpec:
        return self.m.ring

    @property
    def device(self) -> str | None:
        return self.m.device

    @property
    def level(self) -> int:
        return _level(self.ring)

    @property
    def scale(self) -> BigFloat:
        return _context().params.scale(self.level)

    def encrypt(self) -> Ciphertext:
        return encrypt(self)


@dataclass(frozen=True, slots=True)
class Ciphertext(PolyContainer):
    """An RLWE pair in the stored coordinate system with its immutable profile."""

    rlwe: RLWECiphertext
    profile: Profile

    def __post_init__(self) -> None:
        # Ordinary Ciphertext subclasses RLWECiphertext but adds ordinary slot
        # arithmetic and overflow checks; do not accidentally dispatch to it.
        if type(self.rlwe) is not RLWECiphertext or not isinstance(self.profile, Profile):
            raise TypeError("focused ciphertext requires a raw RLWE pair and a profile")
        self.profile.capacity(self.ring.n)

    @property
    def ring(self) -> RingSpec:
        return self.rlwe.ring

    @property
    def device(self) -> str | None:
        return self.rlwe.device

    @property
    def level(self) -> int:
        return _level(self.ring)

    @property
    def scale(self) -> BigFloat:
        return _context().params.scale(self.level)

    @property
    def noise_info(self) -> CKKSNoiseInfo:
        """Stored-domain bounds, possibly unbounded after rounded operations."""
        return self.rlwe.noise_info

    def __bool__(self) -> bool:
        raise TypeError("A ciphertext has no Python truth value")

    def to_level(self, level: int) -> Ciphertext:
        """Align to a lower computation level using Ren's scheduled transition."""
        level = index(level)
        if not 0 <= level <= self.level:
            raise InvalidParameterError(f"cannot change focused ciphertext from level {self.level} to {level}")
        if level == self.level:
            return self
        transition = _context().params.transition(self.level, level)
        rlwe = self.rlwe.map_polys(transition.apply)
        return Ciphertext(rlwe.replace(noise_info=_after_rounding(self.noise_info * transition.poly_ratio)), self.profile)

    def _align(self, other: Ciphertext) -> tuple[Ciphertext, Ciphertext]:
        if not isinstance(other, Ciphertext):
            raise TypeError("focused arithmetic requires two focused ciphertexts")
        if self.profile != other.profile:
            raise ParameterMismatchError("focused ciphertext profiles do not match")
        level = min(self.level, other.level)
        return self.to_level(level), other.to_level(level)

    def __add__(self, other: Ciphertext) -> Ciphertext:
        left, right = self._align(other)
        return Ciphertext(left.rlwe + right.rlwe, self.profile)

    def __neg__(self) -> Ciphertext:
        _ = self.level
        return Ciphertext(self.rlwe.map_polys(lambda poly: -poly), self.profile)

    def __sub__(self, other: Ciphertext) -> Ciphertext:
        left, right = self._align(other)
        return Ciphertext(left.rlwe + right.rlwe.map_polys(lambda poly: -poly), self.profile)

    def __mul__(self, other: Ciphertext) -> Ciphertext:
        left, right = self._align(other)
        level = left.level
        if level == 0:
            raise InvalidParameterError("cannot multiply ciphertext at level 0")
        ctx = _context()
        rlk = ctx.keyset.rlk
        if rlk is None:
            raise RuntimeError("no relinearization key available")

        c0, c1, c2 = _tensor_product(left.rlwe, right.rlwe)
        noise = left.noise_info * right.noise_info
        # Correct the extra inverse factor *before* key switching, so the
        # switching error is itself shaped on restoration. F is an exact
        # integer polynomial, not a scaled CKKS plaintext.
        if self.profile.period != 1:
            factor = self.profile.factor(left.ring)
            c0, c1, c2 = c0 * factor, c1 * factor, c2 * factor
            noise *= sum(abs(c) for c in self.profile.coefficients)
        correction = _keyswitch(c2, rlk)
        # The switching payload is already included in the tensor message.
        correction = correction.replace(noise_info=replace(correction.noise_info, msg_bound=0))
        product = RLWECiphertext(a=c1, b=c0, noise_info=noise) + correction
        output = product._rescale(ctx.params.ring_at(level - 1).moduli)
        return Ciphertext(output.replace(noise_info=_after_rounding(output.noise_info)), self.profile)


def encode(values: RawSlots, *, profile: Profile, msg_bound: FloatLike, level: int | None = None, prec: int | None = None) -> Plaintext:
    """Encode logical slots at the scheduled scale, dividing by F before rounding.

    msg_bound is a public logical-slot magnitude bound, never inferred from
    values. Nonidentity profiles use FLINT and require unique coefficient
    rounding. Use higher precision for larger powers or scales.
    """
    if not isinstance(profile, Profile):
        raise TypeError("focused encoding requires a profile")
    ctx = _context()
    ring = ctx.params.ring_at(ctx.default_level if level is None else index(level))
    _level(ring)
    profile.capacity(ring.n)
    scale = ctx.params.scale(ring)
    bound = BigFloat(msg_bound)
    if bound < 0:
        raise InvalidParameterError("msg_bound must be nonnegative")
    if profile.period == 1:
        # Exactly ordinary preparation, including the scalar broadcast path.
        prec = ctx.encoding_precision_bits if prec is None else prec
        m, noise = encoding._encode(values, ring, scale=scale, msg_bound=bound, prec=prec)
    else:
        prec = max(128, ctx._slot_prec) if prec is None else prec
        if prec <= encoding.FLOAT_PRECISION_BITS:
            raise InvalidParameterError("nonidentity focused encoding requires FLINT precision above 53 bits")
        with encoding.flint_precision(prec):
            evaluations = profile.evaluations(prec)
            inverses = [1 / f for f in evaluations]
            packed = profile.pack(values, ring.n)
            stored = np.array([acb(encoding._native(value)) * inverses[i % profile.period] for i, value in enumerate(packed)], dtype=object)
            # The maximum is over public factor evaluations, not secret data.
            # max_abs rounds the upper enclosure outwards to binary64.
            inverse_bound = encoding.max_abs([inverses[i] for i in profile.active], prec=prec)
            stored_bound = bound * inverse_bound if bound else BigFloat(0)
            m, noise = encoding._encode(stored, ring, scale=scale, msg_bound=stored_bound, prec=prec)
    return Plaintext(m, profile, noise)


def encrypt(pt: Plaintext) -> Ciphertext:
    """Encrypt the stored phase using the active single-party secret key."""
    if not isinstance(pt, Plaintext):
        raise TypeError("focused encryption requires a focused plaintext")
    ctx = _context()
    _ = pt.level
    secret = ctx.keyset.sk
    if secret is None:
        raise RuntimeError("focused encryption requires a single-party secret key")
    noise = _fresh_encryption_noise(pt.ring.n, ctx.params.noise_dist) + pt.noise_info
    return Ciphertext(RLWECiphertext._encrypt(pt.m, secret=secret, error_dist=ctx.params.noise_dist, output_noise_info=noise), pt.profile)


def decrypt(ct: Ciphertext) -> Plaintext:
    """Recover the stored phase. Restoration is performed only by decoding."""
    if not isinstance(ct, Ciphertext):
        raise TypeError("focused decryption requires a focused ciphertext")
    ctx = _context()
    _ = ct.level
    secret = ctx.keyset.sk
    if secret is None:
        raise RuntimeError("focused decryption requires a single-party secret key")
    return Plaintext(ct.rlwe._decrypt(secret), ct.profile, ct.noise_info)


def _decode_physical(pt: Plaintext, *, prec: int | None = None) -> np.ndarray:
    """All restored slots, including guards, as FLINT values for diagnostics."""
    if not isinstance(pt, Plaintext):
        raise TypeError("focused decoding requires a focused plaintext")
    ctx = _context()
    if prec is None:
        prec = ctx._slot_prec if pt.profile.period == 1 else max(128, ctx._slot_prec)
    else:
        prec = max(encoding._normalize_precision(prec), encoding.FLOAT_PRECISION_BITS + 1)
    # Work modulo Q before centered reconstruction; the stored phase may wrap.
    restored = pt.m if pt.profile.period == 1 else pt.m * pt.profile.factor(pt.ring)
    return encoding._decode(restored, scale=pt.scale, prec=prec)


def decode_acb(pt: Plaintext, length: int | None = None, *, prec: int | None = None) -> list[acb]:
    """Restore and select active slots without narrowing to binary64."""
    physical = _decode_physical(pt, prec=prec)
    return pt.profile.unpack(physical)[:length]


def decode(pt: Plaintext, length: int | None = None, *, prec: int | None = None) -> list[complex]:
    """Restore and select active slots, returning ordinary Python complex values."""
    return [complex(float(value.real), float(value.imag)) for value in decode_acb(pt, length, prec=prec)]
