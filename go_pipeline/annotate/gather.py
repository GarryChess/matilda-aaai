"""Stage 3c: gather annotated shards and verify completeness against the task
manifest, then assemble the per-band annotation cache (the chess sf_sidecar
analog) the trainer joins on (game_id, ply, cand_vocab).

Completeness is the fault-tolerance check: every task_<nnnn> in the manifest
must have a corresponding out/<band>/task_<nnnn>.parquet. Missing shards are
listed (re-run just those task indices); the gather refuses to assemble a
partial cache silently.

  python annotate/gather.py --band claim --out-dir data/annotate
  python annotate/gather.py --band claim --bucket gs://... [pulls out/ first]
Run from go_pipeline/.
"""
from __future__ import annotations
import argparse, glob, json, subprocess, sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", required=True)
    ap.add_argument("--out-dir", default="data/annotate")
    ap.add_argument("--bucket", default=None, help="if set, gsutil-sync out/<band>/ first")
    args = ap.parse_args()

    out = Path(args.out_dir)
    man = json.load(open(out / "tasks_manifest.json"))
    n_tasks = man["bands"][args.band]["n_tasks"]

    outdir = out / "out" / args.band
    if args.bucket:
        outdir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gsutil", "-m", "cp", f"{args.bucket}/out/{args.band}/*.parquet",
                        str(outdir)], check=False)

    present = {int(Path(p).stem.split("_")[1])
               for p in glob.glob(f"{outdir}/task_*.parquet")}
    missing = [i for i in range(n_tasks) if i not in present]
    print(f"band {args.band}: {len(present)}/{n_tasks} shards present")
    if missing:
        print(f"  MISSING {len(missing)} shards (re-run these task indices): "
              f"{missing[:30]}{' ...' if len(missing) > 30 else ''}", file=sys.stderr)
        print("  refusing to assemble a partial cache.", file=sys.stderr)
        sys.exit(1)

    df = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{outdir}/task_*.parquet"))],
                   ignore_index=True)
    cache = out / f"annotation_{args.band}.parquet"
    df.to_parquet(cache, index=False)
    print(f"  assembled {len(df):,} candidate rows over "
          f"{df.groupby(['game_id','ply']).ngroups:,} positions -> {cache}")


if __name__ == "__main__":
    main()
