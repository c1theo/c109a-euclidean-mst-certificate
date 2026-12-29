# Certified Upper Bound for the Planar Euclidean Minimum Spanning Tree Constant (C_109a)

This repository contains a self-contained, zero-float computer-assisted proof and dual independent integer verifiers certifying a new upper bound on the planar Euclidean minimum spanning tree constant (Steele's constant, `C_109a` in `teorth/optimizationproblems`):

$$C_{109a} \le \frac{328447}{500000} = 0.656894.$$

This improves the previous best upper bound `0.6573556*` (`[Gup2026-109a-upper2]`) by `-0.0004616`, crossing the `0.657` barrier.

Canonical Spec Parity: VERIFIED against `teorth/optimizationproblems` `constants/109a.md` (`C_109a = lim_{n -> infinity} L_n / sqrt(n)` for i.i.d. uniform points in `[0, 1]^2`).

## Mathematical Overview

Full proof details are given in [PROOF.md](PROOF.md). Starting from the local Palm reduction of Gilbert (1965), Eriksson (`[Eri2026-109a]`), and Gupta (`[Gup2026-109a]`), we prove $C(r) \le e^{-\pi r^2 / 2} W(r^2)^2$ and integrate via the trapezoidal rule with an explicit positive-mixture Poisson-summation error bound on a finer mesh (`N = 56`, `S = 5`, `H = 280`, `XN = 112`, `MOVES = 8`, `inv_h = 26`, `n_nodes = 85`) incorporating four structural improvements:

1. **Compact zero-float deterministic ordering tables:** Instead of storing multi-hundred-megabyte explicit permutation lists, the certificate (`c109a_certificate.json`, ~394 KB) stores fixed integer score tables (`U1`, `Um`, `wf`, `d_proxy`) independent of the radius `r`, deterministically defining every fixed scan ordering across all moves.
2. **Monotone downward E-bucket quantization (`E_buckets = [0, 25, 39, 47, 51, 54, 56]`, `NB = 7`):** Collapses Moves `3..8` into a unified `O(N^3 * NB)` state space while strictly tightening both probe barriers and freshness constraints, paired with exact Euclidean circle freshness `i^2 + (E_hat + j)^2 >= N^2` at Move 3.
3. **Move-1 dead-end backup seed (`p_1'`):** On the exact Move-2 empty event (all Move-2 cells lie strictly outside `disk(o, 1)`), scans the remaining unscanned fine Move-1 cells inside `disk(o, 1)` against the certified envelope of `D_o union disk(p_1, 1)` with zero increase to the Poisson-summation degree (`2 * MOVES = 16`) or exponent bound `A`.
4. **Exact final-move probe sorting:** At Move `m = 8`, drops zero-probe relay cells (`i >= N`) and orders surviving cells by decreasing exact integer probe area `F[i * N + j]`.

## Dual Independent Zero-Float Verification

Two completely independent programs (zero shared non-`main` functions, zero floating-point types, zero `<math.h>`/`<cmath>`, zero external libraries) replay the exact same JSON certificate `c109a_certificate.json` using strictly upward-rounded integer arithmetic:

| Verifier | Language & Build | Arithmetic & Algorithm | Certified `T_hi` | `sqrt(2)*Q_hi` | `tail_hi` | Certified `C_hi` | Target `328447/500000` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `verify_c109a_v1.c` | Pure C99 (`gcc -O3 -march=native -fopenmp -std=c99 -Wall -Wextra -Werror`) | 31-bit (`2^31`) values, exact 64-bit forward prefix-power row sum, 62-bit (`2^62`) quadrature, bit-by-bit `isqrt64`, difference-array probe tables, 22-term binary `exp(-x)` (`y <= 1/4`), 17-digit `pi`/`sqrt(2)`, flat `(c, d)` OpenMP, batch 16 | `0.656893687482` | `0.000000000215` | `0.000000004014` | `0.656893691709` (`raw62 = 3029387453647223380`) | PASS (`<= 0.656894`) |
| `verify_c109a_v2.cpp` | Pure C++20 (`g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror`) | 30-bit (`2^30`) values, backward 32-cell Blocked-Horner 64-bit accumulation, 54-bit (`2^54`) quadrature, binary-search `bs_root64`, direct active-strip chord sum (no difference arrays), 18-term decimal `10^18` `exp(-x)` (`y <= 1/8`), 18-digit `pi`/`sqrt(2)`, `c`-outer OpenMP, batch 13 | `0.656893926453` | `0.000000000215` | `0.000000004014` | `0.656893930681` (`raw54 = 11833549045729813`) | PASS (`<= 0.656894`) |

Cross-verification results:
- **100-digit `mpmath` cross-check (`crosscheck_mpmath_100.py`):** Verifies all `281` chord brackets `L_l <= 128 H sqrt(1 - (l/H)^2) <= U_l`, quadrature constants `A = 60.86352592`, `z_1 = 109.6198828`, `sqrt(2) Q = 2.14075e-10`, `tail = 4.01349e-9`, and re-integrates all `85` nodes from V1 (`C1_mp = 0.65689369170893`) and V2 (`C2_mp = 0.656893930680014`), confirming `max_q |W_V1[q] - W_V2[q]| = 7.66013e-7` (at node 27).
- **Static AST & hygiene audit (`audit_verifiers_ast.py`):** `0` floating-point types/literals/calls, `0` `<math.h>`/`<cmath>` headers, `0` shared non-`main` definitions between V1 and V2, `0` floats in all JSON certificates.
- **Negative & positive control suite (`test_negative_controls.py`):**
  - Positive controls pass on both V1 and V2: `toy_n12_certificate.json` (`<= 66700/100000`) and Eriksson-regime `pos_ctrl_eri_n24_certificate.json` (`N = 24, MOVES = 5`, `<= 66387/100000`).
  - OpenMP thread invariance: bit-exact `1T == 4T` equality on both V1 and V2.
  - Hostile mutations: `28/28` adversarial certificate corruptions (tight claims, bad grid/H/XN/MOVES, unsorted or non-anchored E-buckets, invalid `inv_h`/`n_nodes`, violated Poisson condition, truncated/corrupted `U1`/`Um` tables, floating-point values, missing/duplicate/unknown JSON keys, malformed syntax) rejected by BOTH V1 and V2.

## Quickstart Reproduction

```bash
# 1. Build both independent zero-float verifiers (0 warnings under -Werror)
gcc -O3 -march=native -fopenmp -std=c99 -Wall -Wextra -Werror verify_c109a_v1.c -o verify_c109a_v1
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror verify_c109a_v2.cpp -o verify_c109a_v2

# 2. Run static AST / zero-float / zero-shared-code audit and 28/28 negative + positive controls
python3 -B audit_verifiers_ast.py
python3 -B test_negative_controls.py

# 3. Verify the full champion certificate with BOTH independent verifiers
./verify_c109a_v1 --cert c109a_certificate.json --dump-w v1_w_nodes.csv
./verify_c109a_v2 --cert c109a_certificate.json --dump-w v2_w_nodes.csv

# 4. Run 100-digit mpmath independent cross-check across all 85 quadrature nodes
python3 -B crosscheck_mpmath_100.py --cert c109a_certificate.json --v1-csv v1_w_nodes.csv --v2-csv v2_w_nodes.csv --max-row 4755

# 5. Verify file integrity
sha256sum -c SHA256SUMS.txt
```

## Repository Contents

- `PROOF.md`: Complete self-contained mathematical proof of the upper bound, freshness invariants, three-term probe barrier, backup seed, and Poisson-summation quadrature error bound.
- `c109a_certificate.json`: Production zero-float integer certificate certifying `C_109a <= 328447/500000`.
- `verify_c109a_v1.c`: Independent zero-float C99 verifier (31-bit/62-bit forward prefix-power + difference arrays).
- `verify_c109a_v2.cpp`: Independent zero-float C++20 verifier (30-bit/54-bit backward Blocked-Horner + direct active-strip chord sum).
- `toy_n12_certificate.json`: Fast `N = 12` positive-control certificate (`<= 66700/100000`).
- `pos_ctrl_eri_n24_certificate.json`: Eriksson-regime `N = 24, MOVES = 5` positive-control certificate (`<= 66387/100000`).
- `audit_verifiers_ast.py`: Static zero-float, zero-math-header, zero-shared-function, and hygiene auditor.
- `test_negative_controls.py`: Positive controls, `1T == 4T` OpenMP determinism, and `28/28` hostile mutation suite.
- `crosscheck_mpmath_100.py`: Independent 100-digit `mpmath` cross-checker over all `85` nodes.
- `SHA256SUMS.txt`: SHA-256 checksum manifest for all repository files.
- `CITATION.cff`, `LICENSE`: Citation metadata and MIT License.
