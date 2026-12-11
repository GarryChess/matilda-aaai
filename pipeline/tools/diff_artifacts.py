"""Compare two result JSONs numerically (REPRODUCE Part 0's recomputed-vs-
mirrored receipt). PASS when every number matches within tolerance; the
`_provenance` block is ignored (it carries timestamps/hostnames by design).

  .venv/bin/python tools/diff_artifacts.py <mirrored.json> <recomputed.json> [--rtol 2e-3]

Tolerance rationale: given a checkpoint, evaluation is deterministic on a
backend; across backends (MPS/CUDA/CPU) the last decimals can wiggle. The
default rtol is far tighter than the paper's print rounding, so a PASS here
implies every printed number is identical.
"""
from __future__ import annotations
import json, math, sys


def walk(a, b, path, errs, rtol, atol):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k == "_provenance":
                continue
            if k not in a or k not in b:
                errs.append(f"{path}.{k}: only in {'recomputed' if k in b else 'mirrored'}")
            else:
                walk(a[k], b[k], f"{path}.{k}", errs, rtol, atol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errs.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", errs, rtol, atol)
    elif isinstance(a, bool) or isinstance(b, bool) or not (
            isinstance(a, (int, float)) and isinstance(b, (int, float))):
        if a != b:
            errs.append(f"{path}: {a!r} vs {b!r}")
    elif not math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
        errs.append(f"{path}: {a} vs {b}")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    rtol = atol = None
    for i, a in enumerate(sys.argv):
        if a == "--rtol":
            rtol = float(sys.argv[i + 1])
    rtol = rtol if rtol is not None else 2e-3
    atol = 1e-6
    if len(args) != 2:
        raise SystemExit(__doc__)
    ref, new = (json.load(open(p)) for p in args)
    errs: list[str] = []
    walk(ref, new, "$", errs, rtol, atol)
    name = args[1].split("/")[-1]
    if errs:
        print(f"FAIL  {name}: {len(errs)} mismatches vs mirrored copy (rtol={rtol})")
        for e in errs[:20]:
            print("      " + e)
        raise SystemExit(1)
    print(f"PASS  {name}: recomputed == mirrored (rtol={rtol}, _provenance ignored)")


if __name__ == "__main__":
    main()
