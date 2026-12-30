"""Seeded focused-CKKS experiments (not production/security benchmarks).

Run with DEV=python via uv run python -m tests.ckks.focused_precision.
The default n=1024 parameters are intentionally insecure. Every profile at
a given scale and seed shares one keyset, the exact same logical inputs and
the same RNG stream for fresh encryptions, for experimental comparisons only.
"""

import argparse
import csv
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from math import inf, isfinite, log2, prod
from pathlib import Path
from random import Random
from statistics import median
from typing import TYPE_CHECKING

from flint import acb, arb

import ren
from ren.ckks import CKKSParams, CKKSKeySet, Ciphertext, decrypt, encode, keygen
from ren.ckks.encoding import flint_precision
from ren.device import Device
from ren.dtype import dtypes

if TYPE_CHECKING:
    from ren.ckks.focused import Ciphertext as FocusedCiphertext


WORK_PRECISION = 256
TARGET_BITS = 38  # Fixed in advance for the reduced-scale comparison.
DEPTH = 3


def seeded_inputs(seed: int, length: int, count: int) -> list[list[acb]]:
    """Exact dyadic complex inputs in the annulus 0.93 <= |z| <= 1.

    Sampling, packing, and reference multiplication are independent of Ren's
    encoder, FFT, cyclotomic unit code and ciphertext arithmetic.
    """
    rng = Random(seed)
    denominator = 2**16
    vectors = []
    with flint_precision(WORK_PRECISION):
        for _ in range(count):
            values = []
            while len(values) < length:
                x, y = (rng.randint(-denominator, denominator) for _ in range(2))
                norm_sq = x * x + y * y
                if (93 * denominator) ** 2 <= 100**2 * norm_sq <= (100 * denominator) ** 2:
                    values.append(acb(arb(x) / denominator, arb(y) / denominator))
            vectors.append(values)
    return vectors


def reference_product(left: Sequence[acb], right: Sequence[acb]) -> list[acb]:
    """Pointwise cleartext oracle, with no float intermediate sums/products."""
    with flint_precision(WORK_PRECISION):
        return [a * b for a, b in zip(left, right, strict=True)]


def half_evaluations(power: int) -> tuple[arb, arb]:
    """Independent signed half factors, directly from sqrt(2), in slot order."""
    with flint_precision(WORK_PRECISION):
        root = arb(2).sqrt()
        return (root - 1) ** power, (-root - 1) ** power


def direct_embedding(coeffs: Sequence[int]) -> list[acb]:
    """Tiny-fixture embedding by Horner evaluation, without Ren's FFT."""
    n = len(coeffs)
    with flint_precision(WORK_PRECISION):
        result = []
        for i in range(n // 2):
            root = acb(arb(pow(5, i, 2 * n)) / n).exp_pi_i()
            value = acb(0)
            for c in reversed(coeffs):
                value = value * root + c
            result.append(value)
        return result


@dataclass(frozen=True, slots=True)
class Diagnostics:
    data_error: float
    worst_bits: float
    median_bits: float
    exact_zero_count: int
    guard_max: float | None
    unused_data_max: float | None
    data_product_residual: float | None = None
    guard_product_residual: float | None = None


def diagnostics(physical: Sequence[acb], reference: Sequence[acb], period: int, *, predicted_product: Sequence[acb] | None = None) -> Diagnostics:
    """Certified magnitude uppers and corresponding precision lower estimates.

    Use independently specified active class 0; compare only the same logical
    inputs across layouts. Separately record errors in padded active slots and
    the maximum guard magnitude. Converting to float happens *after* taking
    the high-precision difference (or logarithm). If the decoded slotwise
    product of the operands is supplied, measure the additional residual
    during multiplication. It captures injected noise or modular wrap-around,
    not necessarily noise alone.
    """
    if not reference or period < 1 or len(physical) % period or len(reference) > len(physical) // period:
        raise ValueError("invalid precision comparison layout")
    if predicted_product is not None and len(predicted_product) != len(physical):
        raise ValueError("predicted product must contain every physical slot")
    with flint_precision(WORK_PRECISION):
        data = physical[::period]
        errors = [(value - target).abs_upper() for value, target in zip(data[: len(reference)], reference, strict=True)]
        precision = [inf if error == 0 else -float(error.log_base(2)) for error in errors]
        guards = [float(value.abs_upper()) for i, value in enumerate(physical) if i % period]
        unused = [float(value.abs_upper()) for value in data[len(reference) :]]
        residuals = (
            [float((value - predicted).abs_upper()) for value, predicted in zip(physical, predicted_product, strict=True)]
            if predicted_product is not None
            else []
        )
        return Diagnostics(
            data_error=float(max(errors)),
            worst_bits=min(precision),
            median_bits=median(precision),
            exact_zero_count=sum(error == 0 for error in errors),
            guard_max=max(guards, default=None),
            unused_data_max=max(unused, default=None),
            data_product_residual=max(residuals[::period][: len(reference)], default=None),
            guard_product_residual=max((value for i, value in enumerate(residuals) if i % period), default=None),
        )


@dataclass(frozen=True, slots=True)
class Configuration:
    name: str
    scale_bits: int
    period: int
    power: int = 1


ORDINARY = Configuration("ordinary", 50, 1)
FIXED = (
    ORDINARY,
    Configuration("identity", 50, 1),
    *(Configuration(f"half-{t}", 50, 2, t) for t in (4, 8, 16)),
    *(Configuration(f"quarter-{t}", 50, 4, t) for t in (1, 2, 3)),
)
REDUCED = (
    ORDINARY,
    Configuration("ordinary", 40, 1),
    Configuration("half-8", 40, 2, 8),
    Configuration("quarter-1", 40, 4),
    Configuration("ordinary", 30, 1),
    Configuration("half-16", 30, 2, 16),
    Configuration("quarter-2", 30, 4, 2),
)
STRESS = (ORDINARY, Configuration("half-32", 30, 2, 32))


@dataclass(frozen=True, slots=True)
class Measurement:
    seed: int
    profile: str
    nominal_scale: int
    circuit: str
    step: int
    level: int
    n: int
    logical_count: int
    capacity: int
    log_q: float | None
    log_p: float | None
    log_scale: float | None
    working_precision: int
    result: Diagnostics | None
    failure: str | None = None


def _fresh(config: Configuration, values: list[acb], level: int) -> Ciphertext | FocusedCiphertext:
    if config.name == "ordinary":
        return encode(values, msg_bound=1, level=level).encrypt().realize()

    from ren.ckks import focused

    if config.period == 1:
        profile = focused.Profile.identity()
    elif config.period == 2:
        profile = focused.Profile.half(power=config.power)
    else:
        profile = focused.Profile.quarter(power=config.power)
    return focused.encode(values, profile=profile, msg_bound=1, level=level).encrypt().realize()


def _physical(ct: Ciphertext | FocusedCiphertext) -> list[acb]:
    if isinstance(ct, Ciphertext):
        from ren.ckks import decode_acb

        return decode_acb(decrypt(ct), prec=WORK_PRECISION)

    from ren.ckks import focused

    return list(focused._decode_physical(focused.decrypt(ct), prec=WORK_PRECISION))


def _product(left: Ciphertext | FocusedCiphertext, right: Ciphertext | FocusedCiphertext) -> Ciphertext | FocusedCiphertext:
    if isinstance(left, Ciphertext):
        assert isinstance(right, Ciphertext)
        return (left * right).realize()
    assert not isinstance(right, Ciphertext)
    return (left * right).realize()


def trial(keys: CKKSKeySet, seed: int, config: Configuration, inputs: list[list[acb]]) -> Iterator[Measurement]:
    """Measure initial encryption, then both fresh-operand and squaring circuits."""
    params = keys.params

    def record(circuit: str, step: int, result: Diagnostics | None = None, failure: str | None = None) -> Measurement:
        level = params.default_level - step
        ring = params.ring_at(level)
        return Measurement(
            seed,
            config.name,
            config.scale_bits,
            circuit,
            step,
            level,
            ring.n,
            len(inputs[0]),
            ring.n // (2 * config.period),
            log2(ring.q),
            log2(prod(params.ks_primes)),
            float(params.scale(level).log2()),
            WORK_PRECISION,
            result,
            failure,
        )

    # Reset the encryption stream for each configuration. Do not do this in
    # application code: using shared masks is only useful for paired tests.
    ren.random.seed(100_000 + seed)
    with keys.context(encoding_precision_bits=WORK_PRECISION):
        try:
            initial = _fresh(config, inputs[0], params.default_level)
            initial_physical = _physical(initial)
            yield record("fresh", 0, diagnostics(initial_physical, inputs[0], config.period))
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            yield record("fresh", 0, failure=reason)
            for circuit in ("sequential", "square"):
                for step in range(1, DEPTH + 1):
                    yield record(circuit, step, failure="not run: initial encryption or measurement failed")
            return

        for circuit in ("sequential", "square"):
            ct = initial
            physical = initial_physical
            reference = inputs[0]
            for step in range(1, DEPTH + 1):
                try:
                    if circuit == "sequential":
                        # Encrypt each fresh operand at the current level;
                        # isolate multiplication from level-alignment effects.
                        operand = _fresh(config, inputs[step], ct.level)
                        right_physical = _physical(operand)
                        reference = reference_product(reference, inputs[step])
                    else:
                        operand = ct
                        right_physical = physical
                        reference = reference_product(reference, reference)
                    predicted_product = reference_product(physical, right_physical)
                    ct = _product(ct, operand)
                    assert ct.level == params.default_level - step
                    physical = _physical(ct)
                    yield record(circuit, step, diagnostics(physical, reference, config.period, predicted_product=predicted_product))
                except Exception as exc:
                    yield record(circuit, step, failure=f"{type(exc).__name__}: {exc}")
                    for skipped in range(step + 1, DEPTH + 1):
                        yield record(circuit, skipped, failure="not run: earlier multiplication or measurement failed")
                    break


def run(configurations: Sequence[Configuration], seeds: Sequence[int], log_n: int) -> list[Measurement]:
    """Only change schedules between nominal scales; reuse keys within a scale."""
    params_by_scale: dict[int, CKKSParams | str] = {}
    for scale in sorted({config.scale_bits for config in configurations}, reverse=True):
        try:
            # The largest prime must be below the square of the smallest.
            # At the 30-bit scale use shorter P primes rather than the default
            # 60-bit ones; keep this P policy identical across all schedules.
            params_by_scale[scale] = CKKSParams.generate_prefix(
                log_n=log_n,
                depth=DEPTH,
                log_precision=scale,
                log_range=10,
                dtype=dtypes.uint64,
                p_prime_count=3,
                p_prime_bit_length=44,
                ks_digit_size=2,
                security=None,
            )
        except Exception as exc:
            params_by_scale[scale] = f"parameter generation: {type(exc).__name__}: {exc}"

    measurements: list[Measurement] = []

    def failed_setup(seed: int, config: Configuration, reason: str, params: CKKSParams | None) -> None:
        print(f"seed={seed} scale={config.scale_bits} profile={config.name} failure: {reason}", flush=True)
        stages = [("fresh", 0)] + [(circuit, step) for circuit in ("sequential", "square") for step in range(1, DEPTH + 1)]
        for circuit, step in stages:
            level = DEPTH - step
            measurements.append(
                Measurement(
                    seed=seed,
                    profile=config.name,
                    nominal_scale=config.scale_bits,
                    circuit=circuit,
                    step=step,
                    level=level,
                    n=2**log_n,
                    logical_count=2 ** (log_n - 3),
                    capacity=2 ** (log_n - 1) // config.period,
                    log_q=log2(params.ring_at(level).q) if params is not None else None,
                    log_p=log2(prod(params.ks_primes)) if params is not None else None,
                    log_scale=float(params.scale(level).log2()) if params is not None else None,
                    working_precision=WORK_PRECISION,
                    result=None,
                    failure=reason,
                )
            )

    for seed in seeds:
        inputs = seeded_inputs(seed, 2 ** (log_n - 3), DEPTH + 1)
        for scale, params in params_by_scale.items():
            group = [config for config in configurations if config.scale_bits == scale]
            if isinstance(params, str):
                for config in group:
                    failed_setup(seed, config, params, None)
                continue
            try:
                ren.random.seed(seed)
                keys = keygen(params).realize()
            except Exception as exc:
                for config in group:
                    failed_setup(seed, config, f"key generation: {type(exc).__name__}: {exc}", params)
                continue
            for config in group:
                print(f"seed={seed} scale={scale} profile={config.name}", flush=True)
                for result in trial(keys, seed, config, inputs):
                    if result.failure is not None:
                        print(f"  failure: {result.circuit} step {result.step}: {result.failure}", flush=True)
                    measurements.append(result)
    return measurements


def summarize(measurements: Sequence[Measurement]) -> None:
    """Summarize all levels, with seed-paired gain relative to ordinary/50."""
    baseline = {
        (row.seed, row.circuit, row.step): row.result.worst_bits
        for row in measurements
        if row.profile == "ordinary" and row.nominal_scale == 50 and row.result is not None
    }
    groups: dict[tuple[int, str, int, str], list[Measurement]] = {}
    for row in measurements:
        groups.setdefault((row.nominal_scale, row.profile, row.step, row.circuit), []).append(row)
    print(f"\nTarget: worst-slot precision >= {TARGET_BITS} bits; gain is paired against ordinary/50.")
    print("scale/profile | stage | log2(Q) | worst median [min,max] | slot median | paired gain | max guard | guard residual | target | failures")
    for (scale, name, step, circuit), rows in sorted(groups.items(), key=lambda pair: (-pair[0][0], *pair[0][1:])):
        successful = [row for row in rows if row.result is not None]
        results = [row.result for row in successful if row.result is not None]
        errors = [result.worst_bits for result in results]
        gains = [
            row.result.worst_bits - baseline[row.seed, circuit, step]
            for row in successful
            if row.result is not None
            and (row.seed, circuit, step) in baseline
            and isfinite(row.result.worst_bits)
            and isfinite(baseline[row.seed, circuit, step])
        ]
        guards = [result.guard_max for result in results if result.guard_max is not None]
        guard_residuals = [result.guard_product_residual for result in results if result.guard_product_residual is not None]
        hits = sum(bits >= TARGET_BITS for bits in errors)
        summary = f"{median(errors):.2f} [{min(errors):.2f},{max(errors):.2f}]" if errors else "n/a"
        median_slot = f"{median([r.median_bits for r in results]):.2f}" if results else "n/a"
        gain = f"{median(gains):+.2f} [{min(gains):+.2f},{max(gains):+.2f}]" if gains else "n/a"
        guard = f"{max(guards):.3e}" if guards else "n/a"
        guard_residual = f"{max(guard_residuals):.3e}" if guard_residuals else "n/a"
        q_bits = f"{rows[0].log_q:.2f}" if rows[0].log_q is not None else "n/a"
        print(
            f"{scale}/{name} | {circuit} {step} | {q_bits} | {summary} | {median_slot} | "
            f"{gain} | {guard} | {guard_residual} | {hits}/{len(rows)} | {len(rows) - len(results)}"
        )


def write_csv(path: Path, measurements: Sequence[Measurement]) -> None:
    """Save every seed/step, including failures and exact-zero counts."""
    columns = [field.name for field in fields(Measurement) if field.name != "result"] + [field.name for field in fields(Diagnostics)]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in measurements:
            values = asdict(row)
            values.pop("result")
            writer.writerow(values | (asdict(row.result) if row.result is not None else {}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ordinary", "fixed", "reduced", "stress", "all"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 91])
    parser.add_argument("--log-n", type=int, default=10)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    configs = {
        "ordinary": (ORDINARY,),
        "fixed": FIXED,
        "reduced": REDUCED,
        "stress": STRESS,
        "all": tuple(dict.fromkeys(FIXED + REDUCED + STRESS)),
    }[args.mode]
    print(f"device={Device.DEFAULT} N={2**args.log_n} depth={DEPTH} seeds={args.seeds} work_precision={WORK_PRECISION}")
    measurements = run(configs, args.seeds, args.log_n)
    summarize(measurements)
    if args.csv is not None:
        write_csv(args.csv, measurements)


if __name__ == "__main__":
    main()
