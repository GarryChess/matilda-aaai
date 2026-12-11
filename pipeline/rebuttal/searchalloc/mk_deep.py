"""sa56 deep tier, step 1: sample 300 eval positions (150 with ply <= 30) from the multi-depth
sample and write the timing manifest ($RUN_ROOT/spot/sa56_deeptime.jsonl; time_deep.py at d21/24/26/28).
Outputs: data/sa56/deep_time/sample.parquet. Run from code/ on the cluster.
Feeds: supplement search-allocation section (depth ladder / end-to-end); numbers.json `search_depth`.
"""
import glob, json, os
import pandas as pd, chess
t = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/sa56/tasks/*/*.parquet"))], ignore_index=True)
r = pd.read_parquet("data/sa56/rows.parquet", columns=["src", "row", "side"])
t = t.merge(r, on=["src", "row"]); t = t[t.side == "eval"]
t["ply"] = [chess.Board(f).ply() for f in t.fen]
op = t[t.ply <= 30].sample(150, random_state=0); rest = t[t.ply > 30].sample(150, random_state=0)
s = pd.concat([op, rest]).reset_index(drop=True)[["src", "row", "fen", "cands"]]
os.makedirs("data/sa56/deep_time", exist_ok=True); s.to_parquet("data/sa56/deep_time/sample.parquet", index=False)
code = os.path.abspath("."); py = os.path.abspath("../env/venv/bin/python")
eng = os.environ.get("RUN_ROOT", ".") + "/env/sf/17-1/usr/games/stockfish"
with open(os.environ.get("RUN_ROOT", ".") + "/spot/sa56_deeptime.jsonl", "w") as f:
    for i in range(0, 300, 5):
        out = os.path.abspath(f"data/sa56/deep_time/t_{i:03d}.json")
        f.write(json.dumps({"id": f"sa56_deeptime_{i:03d}", "command": f"cd {code} && {py} rebuttal/searchalloc/time_deep.py "
            f"{os.path.abspath('data/sa56/deep_time/sample.parquet')} {i} 5 21,24,26,28 900 {out}",
            "env": {"ENGINE_CMD": eng}, "cpus": 1, "mem_gb": 2, "time": "06:00:00", "max_attempts": 6, "done": out}) + "\n")
print(len(s), "positions; manifest written")
