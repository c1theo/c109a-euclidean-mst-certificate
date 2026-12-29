#!/usr/bin/env python3
"""
audit_verifiers_ast.py

Generic structural, zero-float, algorithmic-independence, and hygiene audit
for verify_c109a_v1.c, verify_c109a_v2.cpp, c109a_certificate.json, and
all repository text artifacts.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent

C_FLOAT_TOKEN_RE = re.compile(r"\b(float|double)\b")
MATH_HEADER_RE = re.compile(r"#\s*include\s*[<\"](?:math\.h|cmath|tgmath\.h|fenv\.h)[>\"]")
MATH_CALL_RE = re.compile(r"\b(?:sqrt|sqrtf|sqrtl|exp|expf|expl|log|logf|logl|pow|powf|powl|sin|cos|tan|atan|fabs|floor|ceil|round|llround)\s*\(")
FLOAT_LIT_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+\.\d+|\d+[eE][+-]?\d+)[fFlL]?\b")

# Match C/C++ function definitions at top level or namespace scope
FUNC_DEF_RE = re.compile(
    r"^[ \t]*(?:static\s+)?(?:inline\s+)?(?:const\s+)?(?:unsigned\s+)?"
    r"(?:void|int|int64_t|uint32_t|uint64_t|size_t|bool|std::string)\s*\*?\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{",
    re.MULTILINE,
)

# Strictly generic hygiene patterns (no specific internal tokens)
LOCAL_PATH_RE = re.compile(r"(?:[A-Za-z]:\\U[s]ers\\|/U[s]ers/|/h[o]me/[a-z0-9_-]+/)", re.IGNORECASE)
HANDLE_RE = re.compile(r"(?:^|[\s(\[`'\"])@[A-Za-z0-9_-]+")


def strip_c_comments_and_strings(src: str) -> str:
    """Remove C/C++ comments and string literals before scanning code tokens."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif c == '"' or c == "'":
            q = c
            out.append(" ")
            i += 1
            while i < n and src[i] != q:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def audit_c_source(path: pathlib.Path) -> tuple[set[str], list[str]]:
    errors: list[str] = []
    raw = path.read_text(encoding="utf-8")
    code = strip_c_comments_and_strings(raw)

    if C_FLOAT_TOKEN_RE.search(code):
        errors.append(f"{path.name}: forbidden floating-point type token found")
    if MATH_HEADER_RE.search(raw):
        errors.append(f"{path.name}: forbidden math/fenv header included")
    if MATH_CALL_RE.search(code):
        errors.append(f"{path.name}: forbidden libm math call found")
    if FLOAT_LIT_RE.search(code):
        errors.append(f"{path.name}: forbidden floating-point numeric literal found")

    defs = {m.group(1) for m in FUNC_DEF_RE.finditer(code)}
    defs.discard("main")
    defs.discard("if")
    defs.discard("for")
    defs.discard("while")
    defs.discard("switch")
    return defs, errors


def check_json_no_floats(obj: object, ctx: str, errors: list[str]) -> None:
    if isinstance(obj, float):
        errors.append(f"{ctx}: float value {obj!r} found in certificate JSON")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_json_no_floats(v, f"{ctx}.{k}", errors)
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            if isinstance(v, float):
                errors.append(f"{ctx}[{idx}]: float value {v!r} found")
                return


def audit_text_hygiene(paths: list[pathlib.Path]) -> tuple[int, list[str]]:
    errors: list[str] = []
    clean = 0
    for p in paths:
        data = p.read_bytes()
        if b"\r" in data:
            errors.append(f"{p.name}: contains CR (CRLF line endings)")
            continue
        text = data.decode("utf-8")
        if "\u2014" in text or "\u2013" in text:
            errors.append(f"{p.name}: contains Unicode em/en dash")
            continue
        if LOCAL_PATH_RE.search(text):
            errors.append(f"{p.name}: contains local filesystem path")
            continue
        if p.suffix in {".md", ".cff", ".txt", ".json", ".c", ".cpp"} and p.name != "CITATION.cff":
            if HANDLE_RE.search(text):
                errors.append(f"{p.name}: contains handle/mention token")
                continue
        clean += 1
    return clean, errors


def main() -> int:
    errors: list[str] = []
    v1_path = ROOT / "verify_c109a_v1.c"
    v2_path = ROOT / "verify_c109a_v2.cpp"
    cert_path = ROOT / "c109a_certificate.json"

    v1_defs, e1 = audit_c_source(v1_path)
    v2_defs, e2 = audit_c_source(v2_path)
    errors.extend(e1)
    errors.extend(e2)

    shared = sorted(v1_defs & v2_defs)
    if shared:
        errors.append(f"shared non-main functions between V1 and V2: {shared}")

    if len(v1_defs) < 8 or len(v2_defs) < 8:
        errors.append(f"unexpectedly low function count: V1={len(v1_defs)}, V2={len(v2_defs)}")

    cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
    check_json_no_floats(cert_obj, cert_path.name, errors)

    text_files = sorted(
        p for p in ROOT.iterdir()
        if p.is_file() and p.suffix in {".c", ".cpp", ".py", ".md", ".json", ".cff", ".txt"} or p.name in {"LICENSE", ".gitignore"}
    )
    clean_count, eh = audit_text_hygiene(text_files)
    errors.extend(eh)

    if errors:
        for e in errors:
            print(f"AUDIT_FAIL: {e}", file=sys.stderr)
        return 1

    print(
        f"AUDIT_PASS: V1_defs={len(v1_defs)}, V2_defs={len(v2_defs)}, "
        f"shared_non_main=0, floats=0, math_headers=0, math_calls=0, "
        f"json_floats=0, hygiene_files_clean={clean_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
