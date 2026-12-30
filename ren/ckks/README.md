# CKKS

Ren implements CKKS using its polynomial engine. Import scheme operations from `ren.ckks`.

- [params.py](params.py) defines parameter sets, level schedules, rescaling, and bootstrapping parameters.
- [keys.py](keys.py) generates keys and groups them in a `CKKSKeySet`.
- [context.py](context.py) selects the active keys and device and caches transform plans.
- [ckks.py](ckks.py) defines `Plaintext`, `Ciphertext`, encoding, encryption, decryption, and ciphertext arithmetic.
- [arithmetic_ops.py](arithmetic_ops.py) implements ciphertext sums and dot products.
- [bootstrap.py](bootstrap.py) implements bootstrapping.
- [multiparty.py](multiparty.py) implements distributed key generation and partial decryption.
- [errors.py](errors.py) defines CKKS exceptions.

## Experimental focused CKKS (milestone 1)

The separate `ren.ckks.focused` API trades logical slot capacity for precision.
It uses the same CKKS parameters, keys, and underlying RLWE operations, but
associates an exact, public cyclotomic unit **F** with each value.

```python
from ren.ckks import CKKSParams, focused, keygen

params = CKKSParams.default(depth=5, log_precision=40, boot_params=None)
keys = keygen(params)
profile = focused.Profile.half(power=8)

with keys.context(encoding_precision_bits=128):
    x = focused.encode([0.125, 0.25, 0.5], profile=profile, msg_bound=1).encrypt()
    y = x * x + x
    result = focused.decode_acb(focused.decrypt(y), length=3)
    # Expected logical values: [0.140625, 0.3125, 0.75]
```

### Representation and precision

In the current ring R_Q = Z_Q[X]/(X^N + 1), a ciphertext is an ordinary
RLWE pair (b, a) with stored phase b + a*s. Physical slots represent the
canonical embedding of **center(F * (b + a*s) mod Q) / Delta**, where Delta is
the current scheduled scale. Restoration must occur in the ring *before*
centered reconstruction. The stored phase itself need not be small modulo Q.

Each profile is a frozen value with small exact integer coefficients and
active classes in powers-of-five slot order. For a degree-d unit, substitute
Y = X^(N/d); unused physical slots (guards) start with zero target messages.

| Profile | Logical capacity | Ideal useful-slot gain |
| --- | ---: | ---: |
| `Profile.identity()` | N/2 | 0 bits |
| `Profile.half(power=t)` | N/4 | 1.27155 t bits |
| `Profile.quarter(power=t)` | N/8 | 10.11419 t bits |

The gains describe error shaping, not guaranteed circuit accuracy. Half
packing assigns useful slots 0, 2, 4, ...; quarter packing assigns slots
0, 4, 8, ... . Short logical vectors are zero-padded; scalar inputs broadcast
only to useful slots. The signed real embeddings of F are used to divide
the input *before* coefficient rounding. A stored-phase error e contributes
F*e on restoration. Because F is a unit, the product of its embedding
magnitudes is one: smaller useful errors come with larger guard errors.

Multiplication computes the ordinary degree-two tensor product, multiplies
**all three** components by the exact F (not an encoded, scaled plaintext),
relinearizes, and rescales once. This corrects the two inverse factors in
the inputs while also shaping new relinearization and rescale errors.
Addition, subtraction and negation operate on stored components; mixed
levels use the existing scheduled transition. Its rounded multiplier can
introduce a logical scale bias that error shaping does not remove.

This follows the isolated-factor GCKKS convention (Ma et al., 2026/2524,
section 4), whose encoding is equivalent to the focused rounding discussed by
Cheon and Lee (2026/2531, sections 3-4). See also Dumezy (2026/2513, section 4)
for the guard stability analysis: guard errors multiply, and repeated
squaring can amplify them even when the useful slots initially improve.

### API and limitations

- `focused.encode(values, *, profile, msg_bound, level=None, prec=None)`
  produces a stored-domain plaintext; `focused.encrypt(pt)` or
  `pt.encrypt()` requires a single-party secret key.
- `focused.decrypt(ct)` recovers the **stored** plaintext; do not treat its
  polynomial as an ordinary CKKS plaintext.
- `focused.decode_acb(pt, length=None, *, prec=None)` restores and unpacks to
  FLINT complex balls. `focused.decode` returns Python complex values.
  Ordinary CKKS also exposes `ren.ckks.decode_acb`.
- Ciphertexts support `+`, `-`, unary `-`, `*`, `to_level`, and ordinary
  PolyContainer realization and device movement. Binary arithmetic requires
  an equal profile. Callers must use the matching keyset and schedule, just
  as with ordinary CKKS; no key identity is stored in the profile.
- Nonidentity encoders default to at least 128 working bits, or may take an
  explicit precision greater than 53. Higher unit powers and scales can
  need more bits to certify coefficient rounding. Likewise decoding needs
  enough precision to resolve useful values in the presence of large
  restored guards. Use a high explicit precision (e.g. 256) for experiments
  and `encoding.flint_precision` for subsequent FLINT calculations.
- `msg_bound` is public metadata for logical inputs. Fresh noise and message
  metadata pertain to the **stored** phase, and are not a restored-phase
  overflow certificate. Rounded operations mark error bounds unbounded
  because the underlying rescale metadata excludes rounding; a formal
  scaled message bound may survive initially but subsequent operations may
  discard it too. Ordinary CKKS's strict checks are unchanged. Focused
  operations reject strict-noise-bound mode and plaintext tracking.
- Guard instability, restored-phase overflow, very large unit powers, and
  finite numerical working precision can all invalidate results. There is
  no predictive guard bound or automatic tuning yet. Do not use this
  experimental API as a production correctness guarantee. The private
  all-slot decoder is for test-key diagnostics only; do not release guard
  values from a real decryption.
- Public-key/multiparty encryption, rotations, scalar arithmetic,
  conversions, reserved bootstrapping levels, and bootstrapping itself are
  outside this milestone.

### Reproducing the precision experiments

From the repository root, with the locked development environment installed:

```powershell
$env:DEV = "python"
uv run python -m tests.ckks.focused_precision --mode all --seeds 17 42 91 --csv tmp/focused-results.csv
just test tests/ckks/test_focus_profile.py tests/ckks/test_focused.py tests/ckks/test_focused_precision.py
```

The experiment uses deliberately insecure small parameters (N = 1024 by
default), 256-bit numerical working precision, and depth three. It reuses
the same keys and logical inputs within a modulus schedule and pairs the
random encryption streams solely for measurement. Do not reuse encryption
randomness in applications. It records fresh encryption and three sequential
products and squarings, compares ordinary and identity/half/quarter profiles,
and tests reduced 40- and 30-bit schedules against a 50-bit baseline, including
a guard-stress configuration. It reports actual remaining Q and P bits,
worst/median useful precision, guard and padded-slot magnitude, and failures
by seed and level, including residuals relative to the products of the actual
decoded operands (not a wraparound certificate). The cleartext reference is
evaluated independently of the profile implementation. The CSV contains the
per-trial data; the console summary reports paired differences.

### Initial measured results

The Python reference backend, N = 1024, three seeds (17, 42, 91), and
256-bit encoding/decoding produced the following medians of worst-useful-slot
precision (bits). These are actual Ren encrypted computations, including
Method-II relinearization and RNS rescaling, not a cleartext simulation.

| Profile | Nominal scale | Fresh | 3 products | 3 squarings |
| --- | ---: | ---: | ---: | ---: |
| Ordinary / identity | 50 | 41.73 | 40.00 | 38.54 |
| Half-4 | 50 | 46.80 | 44.78 | 43.55 |
| Half-8 | 50 | 51.97 | 49.85 | 48.59 |
| Half-16 | 50 | 62.14 | 60.18 | 58.98 |
| Quarter-1 | 50 | 52.13 | 50.05 | 48.56 |
| Quarter-2 | 50 | 62.28 | 60.28 | 58.42 |
| Quarter-3 | 50 | 72.33 | 69.98 | 68.87 |
| Ordinary | 40 | 31.78 | 29.72 | 28.27 |
| Half-8 | 40 | 41.96 | 39.79 | 38.85 |
| Quarter-1 | 40 | 42.13 | 39.78 | 38.66 |
| Ordinary | 30 | 21.72 | 19.69 | 18.11 |
| Half-16 | 30 | 42.04 | 40.27 | 38.64 |
| Quarter-2 | 30 | 42.16 | 40.05 | 38.73 |
| Half-32 (stress) | 30 | 62.46 | -15.29 | -15.37 |

The 50-, 40-, and 30-bit schedules respectively start with approximately
211, 171, and 131 bits of Q, and end with 61, 51, and 41 bits. All use the
same 132-bit P basis. All four reduced-scale focused configurations attained
at least 38 useful bits at every measured stage in all three seeds. The
identity run matched ordinary CKKS on the paired trials.

Guard behavior distinguishes the profiles even when active-slot precision is
similar. At the 30-bit scale, Half-16 reached a maximum guard magnitude of
about 1.38, versus 0.0010 for Quarter-2. Half-32 started with a maximum guard
magnitude of about 513,500 and reached about 2.64e11 after one squaring; the
second squaring already corrupted the useful slots. Negative precision means
an absolute error larger than one. These are small, insecure test parameters
and short circuits, not evidence for arbitrary-depth guard stability or
security-preserving parameter reductions. The complete per-seed measurements
are produced by the experiment command above.

As a larger-ring check, `--mode reduced --log-n 14 --seeds 17 42 91`
with the same schedules gave the following results at N = 16384:

| Profile | Nominal scale | 3 products | 3 squarings | Max guard (square 3) |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 50 | 35.37 | 34.01 | n/a |
| Half-8 | 40 | 35.63 | 34.25 | 1.95e-5 |
| Quarter-1 | 40 | 35.34 | 34.32 | 4.69e-7 |
| Half-16 | 30 | 35.46 | 34.62 | 1.96e5 |
| Quarter-2 | 30 | 35.64 | 34.19 | 1.82e-2 |

Here the absolute 38-bit target was not met even by the 50-bit baseline,
but the reduced schedules again matched its median useful-slot precision.
The enormous Half-16 guard after repeated squaring (despite accurate useful
slots at depth three) makes the quarter profile a more promising choice for
deeper circuits at this scale. These measurements are not a security analysis.

Numerical precision can also mask the gain. For one additional Quarter-3
trial (N = 1024, seed 17, nominal scale 50, three squarings, encoding at
256 bits), decoding the *same* final plaintext at 54, 64, 80, 100, 128 and
256 working bits gave respectively 46.22, 56.23, 68.47, 68.54, 68.54 and
68.54 worst-useful-slot bits. The FLINT ball radii are included in the error
measurement. Increasing working precision beyond 100 bits did not improve
this trial; a near-binary64 decoder substantially understated the gain.
