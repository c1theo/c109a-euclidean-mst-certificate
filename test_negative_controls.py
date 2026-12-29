#!/usr/bin/env python3
"""
test_negative_controls.py

Hostile negative-control, positive-control, and 1T==4T OpenMP determinism suite
for verify_c109a_v1 and verify_c109a_v2.

Runs:
  - 28 distinct hostile certificate mutations (BOTH V1 and V2 must exit nonzero)
  - Positive control 1: toy N=12 certificate passes BOTH V1 and V2
  - Positive control 2: N=24 5-move baseline passes BOTH V1 and V2 (< 66387/100000)
  - Bit-exact OpenMP thread-count invariance: 1T == 4T on BOTH V1 and V2.
"""

from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent


def find_bin(stem: str) -> pathlib.Path:
    for cand in (ROOT / f"{stem}.exe", ROOT / stem):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Missing compiled binary for {stem}; compile V1 and V2 first.")


def run_verifier(exe: pathlib.Path, cert: pathlib.Path, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [str(exe), "--cert", str(cert)]
    if extra:
        cmd.extend(extra)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180)


def main() -> int:
    v1 = find_bin("verify_c109a_v1")
    v2 = find_bin("verify_c109a_v2")
    toy_path = ROOT / "toy_n12_certificate.json"
    pos_path = ROOT / "pos_ctrl_eri_n24_certificate.json"

    # 1. Positive controls
    for label, cpath in [("POS_TOY_N12", toy_path), ("POS_CTRL_ERI_N24", pos_path)]:
        r1 = run_verifier(v1, cpath, ["--threads", "4"])
        r2 = run_verifier(v2, cpath, ["--threads", "4"])
        if r1.returncode != 0 or r2.returncode != 0:
            print(f"FAIL {label}: V1 rc={r1.returncode} V2 rc={r2.returncode}", file=sys.stderr)
            print(r1.stderr, r2.stderr, file=sys.stderr)
            return 1
        print(f"PASS {label}: V1 + V2 both certified")

    # 2. Bit-exact 1T == 4T OpenMP determinism on BOTH V1 and V2
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for name, exe in [("V1", v1), ("V2", v2)]:
            w1t = tdp / f"{name}_1t.csv"
            w4t = tdp / f"{name}_4t.csv"
            r1 = run_verifier(exe, toy_path, ["--threads", "1", "--dump-w", str(w1t)])
            r4 = run_verifier(exe, toy_path, ["--threads", "4", "--dump-w", str(w4t)])
            if r1.returncode != 0 or r4.returncode != 0:
                print(f"FAIL {name} determinism run", file=sys.stderr)
                return 1
            if w1t.read_bytes() != w4t.read_bytes():
                print(f"FAIL {name} 1T != 4T output mismatch", file=sys.stderr)
                return 1
            print(f"PASS {name}_OMP_BIT_EXACT: 1T == 4T identical byte-for-byte")

    # 3. 28 Hostile Negative Controls (BOTH V1 and V2 MUST REJECT!)
    base = json.loads(toy_path.read_text(encoding="utf-8"))

    mutations: list[tuple[str, object]] = []

    def add_dict_mut(tag: str, fn) -> None:
        d = copy.deepcopy(base)
        fn(d)
        mutations.append((tag, d))

    add_dict_mut("NC01_claim_too_tight", lambda d: d.__setitem__("claim_num", 66600))
    add_dict_mut("NC02_claim_below_bound_by_1", lambda d: d.__setitem__("claim_num", 66680))
    add_dict_mut("NC03_claim_zero", lambda d: d.__setitem__("claim_num", 0))
    add_dict_mut("NC04_claim_neg_den", lambda d: d.__setitem__("claim_den", -100000))
    add_dict_mut("NC05_wrong_schema", lambda d: d.__setitem__("schema", "c109a-upper-bound-v2"))
    add_dict_mut("NC06_wrong_constant", lambda d: d.__setitem__("constant", "C_109b"))
    add_dict_mut("NC07_H_mismatch_SN", lambda d: d.__setitem__("H", d["H"] + 1))
    add_dict_mut("NC08_XN_lt_N", lambda d: d.__setitem__("XN", d["N"] - 1))
    add_dict_mut("NC09_MOVES_lt_2", lambda d: d.__setitem__("MOVES", 1))
    add_dict_mut("NC10_N_lt_2", lambda d: d.__setitem__("N", 1))
    add_dict_mut("NC11_S_zero", lambda d: d.__setitem__("S", 0))
    add_dict_mut("NC12_d_proxy_oob", lambda d: d.__setitem__("d_proxy", d["N"]))
    add_dict_mut("NC13_d_proxy_neg", lambda d: d.__setitem__("d_proxy", -1))
    add_dict_mut("NC14_E_buckets_start_nonzero", lambda d: d["E_buckets"].__setitem__(0, 1))
    add_dict_mut("NC15_E_buckets_end_not_N", lambda d: d["E_buckets"].__setitem__(-1, d["N"] - 1))
    add_dict_mut("NC16_E_buckets_non_increasing", lambda d: d.__setitem__("E_buckets", [0, 8, 4, 10, 12]))
    add_dict_mut("NC17_E_buckets_duplicate", lambda d: d.__setitem__("E_buckets", [0, 4, 4, 10, 12]))
    add_dict_mut("NC18_E_buckets_too_short", lambda d: d.__setitem__("E_buckets", [0]))
    add_dict_mut("NC19_inv_h_too_coarse_z1_fail", lambda d: d.__setitem__("inv_h", 4))
    add_dict_mut("NC20_n_nodes_1_tail_blowup", lambda d: d.__setitem__("n_nodes", 1))
    add_dict_mut("NC21_bad_flag_m1_backup", lambda d: d.__setitem__("enable_m1_backup", 2))
    add_dict_mut("NC22_bad_flag_m3_circle", lambda d: d.__setitem__("enable_m3_circle", -1))
    add_dict_mut("NC23_bad_flag_mlast", lambda d: d.__setitem__("enable_mlast_sort", 3))
    add_dict_mut("NC24_wf_negative", lambda d: d.__setitem__("wf", -5))
    add_dict_mut("NC25_U1_truncated", lambda d: d["U1"].pop())
    add_dict_mut("NC26_Um_missing_move", lambda d: d["Um"].pop("3"))
    add_dict_mut("NC27_Um_truncated", lambda d: d["Um"]["2"].pop())
    add_dict_mut("NC28_json_float_injection", lambda d: d.__setitem__("wf", 62500.5))

    passed = 0
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for tag, obj in mutations:
            mp = tdp / f"{tag}.json"
            mp.write_text(json.dumps(obj), encoding="utf-8")
            r1 = run_verifier(v1, mp, ["--threads", "4"])
            r2 = run_verifier(v2, mp, ["--threads", "4"])
            if r1.returncode == 0 or r2.returncode == 0:
                print(
                    f"FAIL {tag}: expected BOTH nonzero, got V1={r1.returncode}, V2={r2.returncode}",
                    file=sys.stderr,
                )
                return 1
            passed += 1

    print(f"NEGATIVE_CONTROLS_PASS: {passed}/{len(mutations)} hostile mutations rejected by BOTH V1 and V2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
