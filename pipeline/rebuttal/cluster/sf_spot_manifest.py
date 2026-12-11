"""Spot-runner manifest (manip_pipeline.hpc.spot) for wave-7 Stockfish annotation:
one 1-CPU task per task parquet; `done` = the output parquet (the worker skips finished
files and writes atomically, so a requeued task simply redoes its one file).

  python rebuttal/cluster/sf_spot_manifest.py data/sf_tasks/wave7 data/sf_out/wave7 \
      <engine binary> [splits in priority order] > sf_wave7.jsonl
"""
import glob, json, os, sys

tasks_dir, out_dir, engine = sys.argv[1], sys.argv[2], sys.argv[3]
splits = sys.argv[4].split(",") if len(sys.argv) > 4 else sorted(
    d for d in os.listdir(tasks_dir) if os.path.isdir(f"{tasks_dir}/{d}"))
code = os.path.abspath(".")
py = os.path.abspath("../env/venv/bin/python")
for s in splits:
    for t in sorted(glob.glob(f"{tasks_dir}/{s}/task_*.parquet")):
        name = os.path.basename(t)[:-8]
        out = os.path.abspath(f"{out_dir}/{s}/{name}.parquet")
        print(json.dumps({
            "id": f"sf7_{s}_{name}",
            "command": f"cd {code} && {py} rebuttal/cluster/sf_file_worker.py {os.path.abspath(t)} {out}",
            "env": {"ENGINE_CMD": engine, "DEPTH": "14", "TIMEOUT_S": "10", "NO_DUAL": "1",
                    "STOCKFISH_HASH_MB": "192", "STOCKFISH_THREADS": "1", "LOG_EVERY": "100000"},
            "cpus": 1, "mem_gb": 2, "time": "02:30:00", "max_attempts": 5,
            "done": out, "tags": {"split": s}}))
