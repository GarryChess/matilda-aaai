"""Cluster spot-runner manifest for the full-scale sa56 depth annotation (manip_pipeline.hpc.spot).

  d21      one 1-CPU task per 500-row chunk (about 18-25 s per position: 3-4 h; 30 s cap per search)
  d6, d10  one 1-CPU task per GROUP chunks, both depths in sequence (well under a second per position)

Every task is idempotent: sf_file_worker.py skips an output that exists and writes atomically, so a
preempted task simply redoes its unfinished chunk(s); `done` is the task's last output file.

  ../env/venv/bin/python rebuttal/searchalloc/sa56_spot_manifest.py <engine> > $RUN_ROOT/spot/sa56.jsonl
  (from code/), then from manip-pipeline:
  uv run mp hpc spot --netid $CLUSTER_USER submit --manifest sa56.jsonl --run sa56_depths --spot-only --driver --every 300
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, json, os, sys

engine = sys.argv[1]
GROUP = int(os.environ.get("GROUP", "40"))
code, py = os.path.abspath("."), os.path.abspath("../env/venv/bin/python")
env = lambda D, cap: {"ENGINE_CMD": engine, "DEPTH": str(D), "TIMEOUT_S": cap, "NO_DUAL": "1",
                      "STOCKFISH_HASH_MB": "192", "STOCKFISH_THREADS": "1", "LOG_EVERY": "100000"}
chunks = sorted(glob.glob(f"data/sa56/scale_tasks/*/*/{os.environ.get('PREFIX', 'chunk')}_*.parquet"))
out = lambda D, c: os.path.abspath(c.replace("scale_tasks", f"scale_out/d{D}"))
W = "rebuttal/cluster/sf_file_worker.py"
# eval first: the benchmark answer does not wait on the training side
chunks.sort(key=lambda c: (0 if "/eval/" in c else 1, c))
for c in chunks:
    tag = c.split("scale_tasks/")[1][:-8].replace("/", "_")
    print(json.dumps({"id": f"sa56_d21_{tag}", "command": f"cd {code} && mkdir -p {os.path.dirname(out(21, c))} && "
                      f"{py} {W} {os.path.abspath(c)} {out(21, c)}",
                      "env": env(21, "30"), "cpus": 1, "mem_gb": 2, "time": "05:00:00", "max_attempts": 8,
                      "done": out(21, c), "tags": {"depth": 21}}))
for i in range(0, len(chunks), GROUP):
    grp = chunks[i:i + GROUP]
    cmds = []
    for D in (6, 10):
        for c in grp:
            cmds.append(f"mkdir -p {os.path.dirname(out(D, c))} && DEPTH={D} {py} {W} {os.path.abspath(c)} {out(D, c)}")
    print(json.dumps({"id": f"sa56_d6d10_{os.environ.get('PREFIX', 'chunk')}_{i // GROUP:05d}", "command": f"cd {code} && " + " && ".join(cmds),
                      "env": env(6, "10"), "cpus": 1, "mem_gb": 2, "time": "02:00:00", "max_attempts": 8,
                      "done": out(10, grp[-1]), "tags": {"depth": "6+10"}}))
