"""Pull the rebuttal working set from the public review mirror onto cluster scratch.

Reads a manifest {relative path under pipeline/: size} written on the laptop (only the
splits the rebuttal runs read; data/rebuttal/cluster_manifest.json) and downloads every
file whose local size differs, 32 in parallel. Stdlib only. Re-run to resume; the last
line reports any file still missing or mis-sized (exit 1 if any).

  python3 rebuttal/cluster/fetch_needed.py data/rebuttal/cluster_manifest.json [threads]
"""
import json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

BUCKET = "matilda-aaai-submission-2027"
man = json.load(open(sys.argv[1]))
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 32


def bucket_name(p):
    # data/movehead_cache/checkpoints/... -> checkpoints/...; data/X/... -> X/...
    if p.startswith("data/movehead_cache/checkpoints/"):
        return p[len("data/movehead_cache/"):]
    return p[len("data/"):]


def get(item):
    p, size = item
    if os.path.exists(p) and os.path.getsize(p) == size:
        return 0
    os.makedirs(os.path.dirname(p), exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.request.quote(bucket_name(p))}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(p + ".part", "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            os.replace(p + ".part", p)
            return size
        except Exception as e:
            time.sleep(2 ** attempt)
            err = e
    print(f"FAILED {p}: {err}", flush=True)
    return 0


t0 = time.time(); got = 0
with ThreadPoolExecutor(threads) as ex:
    for i, n in enumerate(ex.map(get, sorted(man.items())), 1):
        got += n
        if i % 500 == 0:
            print(f"{i:,}/{len(man):,} files; {got/1e9:.1f} GB in {time.time()-t0:.0f}s", flush=True)
bad = [p for p, s in man.items() if not (os.path.exists(p) and os.path.getsize(p) == s)]
print(f"done: {got/1e9:.1f} GB fetched in {time.time()-t0:.0f}s; {len(bad)} missing/mis-sized", flush=True)
for p in bad[:20]:
    print("  ", p)
sys.exit(1 if bad else 0)
