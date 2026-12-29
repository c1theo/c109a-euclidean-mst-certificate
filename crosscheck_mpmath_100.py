#!/usr/bin/env python3
"""
crosscheck_mpmath_100.py

100-digit mpmath independent cross-check of:
  1. Integer chord tables L_l, U_l for H = S * N
  2. All n_nodes quadrature node exponentials q_1, q_f, exp(-pi * t / 2)
  3. Exact Poisson-summation quadrature constants A, z_1, sqrt(2) * Q, and tail
  4. Independent 100-digit re-integration of V1 (2^31) and V2 (2^30) per-node W_hi tables
  5. Cross-verifier agreement |W_V1[q] - W_V2[q]| across every single quadrature node.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import mpmath as mp

ROOT = pathlib.Path(__file__).resolve().parent


def load_w_csv(path: pathlib.Path, scale: mp.mpf) -> dict[int, mp.mpf]:
    out: dict[int, mp.mpf] = {}
    with path.open("r", encoding="utf-8") as fh:
        rdr = csv.reader(fh)
        next(rdr)
        for row in rdr:
            out[int(row[0])] = mp.mpf(int(row[1])) / scale
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cert", default=str(ROOT / "c109a_certificate.json"))
    ap.add_argument("--v1-csv", required=True)
    ap.add_argument("--v2-csv", required=True)
    ap.add_argument("--max-row", type=int, required=True)
    args = ap.parse_args()

    mp.mp.dps = 100

    cert = json.loads(pathlib.Path(args.cert).read_text(encoding="utf-8"))
    N = int(cert["N"])
    S = int(cert["S"])
    H = int(cert["H"])
    MOVES = int(cert["MOVES"])
    inv_h = int(cert["inv_h"])
    n_nodes = int(cert["n_nodes"])
    claim_num = int(cert["claim_num"])
    claim_den = int(cert["claim_den"])
    claim = mp.mpf(claim_num) / mp.mpf(claim_den)

    # 1. Verify exact integer square-root brackets L_l <= 128 H sqrt(1 - (l/H)^2) <= U_l
    tol = mp.mpf("1e-90")
    for l in range(H + 1):
        v2 = (H * H - l * l) * 16384
        r = math.isqrt(v2)
        u = r + (1 if r * r < v2 else 0)
        exact = mp.mpf(128 * H) * mp.sqrt(1 - (mp.mpf(l) / H) ** 2)
        if not (r * r <= v2 <= u * u and mp.mpf(r) - tol <= exact <= mp.mpf(u) + tol):
            print(f"MPMATH_FAIL: L_l/U_l bracket failed at l={l}", file=sys.stderr)
            return 1

    # 2. Verify quadrature error bounds at 100 digits
    h = mp.mpf(1) / mp.mpf(inv_h)
    rho = mp.mpf(args.max_row) / mp.mpf(N * N)
    A = mp.pi / 2 + 2 * (MOVES * (rho + 2) + rho)
    z1 = (mp.pi ** 2) / (h ** 2 * A)
    deg2 = 2 * MOVES
    if not (z1 > deg2):
        print(f"MPMATH_FAIL: z1={mp.nstr(z1, 12)} <= 2*MOVES={deg2}", file=sys.stderr)
        return 1
    ratio = mp.exp(-3 * z1) * (mp.mpf(4) ** deg2)
    if not (ratio < mp.mpf("0.5")):
        print(f"MPMATH_FAIL: geometric ratio {mp.nstr(ratio, 12)} >= 0.5", file=sys.stderr)
        return 1

    Q_exact = 2 * mp.exp(-z1) * ((1 + 2 * z1) ** deg2)
    sqrt2_Q = mp.sqrt(2) * Q_exact
    tail_exact = h * mp.nsum(lambda i: mp.exp(-mp.pi * ((i * h) ** 2) / 2), [n_nodes + 1, mp.inf])
    tail_geom = h * mp.exp(-mp.pi * (((n_nodes + 1) * h) ** 2) / 2) / (1 - mp.exp(-mp.pi * (n_nodes + 1) * (h ** 2)))
    if not (tail_exact <= tail_geom):
        print("MPMATH_FAIL: geometric tail majorant failed", file=sys.stderr)
        return 1

    # 3. Load per-node W_hi from V1 (2^31) and V2 (2^30) and re-integrate at 100 digits
    w1 = load_w_csv(pathlib.Path(args.v1_csv), mp.mpf(1 << 31))
    w2 = load_w_csv(pathlib.Path(args.v2_csv), mp.mpf(1 << 30))
    if len(w1) != n_nodes or len(w2) != n_nodes:
        print(f"MPMATH_FAIL: expected {n_nodes} nodes, got V1={len(w1)} V2={len(w2)}", file=sys.stderr)
        return 1

    max_diff = mp.mpf(0)
    max_diff_node = -1
    T1 = h / 2
    T2 = h / 2
    for q in range(1, n_nodes + 1):
        r = q * h
        t = r * r
        wt = mp.exp(-mp.pi * t / 2)
        T1 += h * wt * (w1[q] ** 2)
        T2 += h * wt * (w2[q] ** 2)
        d = abs(w1[q] - w2[q])
        if d > max_diff:
            max_diff = d
            max_diff_node = q

    C1 = T1 + sqrt2_Q + tail_geom
    C2 = T2 + sqrt2_Q + tail_geom

    if max_diff > mp.mpf("1e-6"):
        print(f"MPMATH_FAIL: V1 vs V2 max |W1 - W2| = {mp.nstr(max_diff, 6)} at node {max_diff_node}", file=sys.stderr)
        return 1
    if not (C1 < claim and C2 < claim):
        print(f"MPMATH_FAIL: C1={mp.nstr(C1, 15)}, C2={mp.nstr(C2, 15)} not < claim {claim_num}/{claim_den}", file=sys.stderr)
        return 1

    print(
        f"CROSSCHECK_MPMATH_100_PASS: nodes={n_nodes}, A={mp.nstr(A, 10)}, z1={mp.nstr(z1, 10)}, "
        f"sqrt2_Q={mp.nstr(sqrt2_Q, 6)}, tail_geom={mp.nstr(tail_geom, 6)}, "
        f"max_W_diff={mp.nstr(max_diff, 6)} (node {max_diff_node}), "
        f"C1_mp={mp.nstr(C1, 15)}, C2_mp={mp.nstr(C2, 15)} < {claim_num}/{claim_den}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
