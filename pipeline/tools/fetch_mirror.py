"""Download the public review mirror WITHOUT any Google account or SDK —
pure standard library over HTTPS (the bucket is world-readable, including
its listing API). Resumable: existing files with matching size are skipped,
so re-running after an interruption continues where it left off.

  python3 tools/fetch_mirror.py positions checkpoints movehead_cache sf_out manifests
  python3 tools/fetch_mirror.py positions            # any subset of prefixes
  python3 tools/fetch_mirror.py eval                 # Part 0 bundle (~50 GB):
                                                     # checkpoints + manifests +
                                                     # eval-split caches/positions
                                                     # + all small top-level
                                                     # artifacts (REPRODUCE Part 0)
  python3 tools/fetch_mirror.py eval --dry-run       # list what would download

Layout matches PIPELINE/REPRODUCE expectations:
  positions/       -> data/positions/
  checkpoints/     -> data/movehead_cache/checkpoints/
  movehead_cache/  -> data/movehead_cache/          (~240 GB; optional)
  sf_out/          -> data/sf_out/
  manifests/       -> data/positions/
"""
from __future__ import annotations
import json, os, sys, time, urllib.request

BUCKET = "matilda-aaai-submission-2027"
DEST = {"positions": "data", "checkpoints": "data/movehead_cache",
        "movehead_cache": "data", "sf_out": "data", "manifests": "data/positions"}

# --- the `eval` bundle (REPRODUCE Part 0): everything the evaluation +
# verification stages read, nothing training-only. Support caches, all_m3,
# base_extra, loelo_train and the raw sf_out dumps stay on the mirror.
EVAL_CACHE_DIRS = {"style_query", "style_heldout", "hi2800_query", "hi2800_heldout",
                   "hi3k_query", "hi3k_heldout", "lostyle_query", "lostyle_heldout",
                   "loelo_eval", "sf_sidecar", "sf_sidecar_lc0", "exclusion_masks"}
EVAL_POS_DIRS = {"style_query_tc", "style_heldout_tc", "hi2800_query", "hi2800_heldout",
                 "hi3k_query", "hi3k_heldout", "lostyle_query", "lostyle_heldout",
                 "loelo_eval"}


def _eval_keep(name):
    """Object filter for the `eval` bundle (name is bucket-relative)."""
    parts = name.split("/")
    if parts[0] == "movehead_cache":
        if len(parts) == 2:                      # top-level artifacts (result
            return parts[1] != "checkpoints.zip"  # JSONs, masks, parquets)
        return parts[1] in EVAL_CACHE_DIRS
    if parts[0] == "positions":
        if len(parts) == 2:                      # manifests / player selections
            return True
        return parts[1] in EVAL_POS_DIRS
    return True                                   # checkpoints, manifests


def list_objects(prefix):
    url = (f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
           f"?prefix={prefix}/&maxResults=1000&fields=items(name,size,md5Hash),nextPageToken")
    token = ""
    while True:
        with urllib.request.urlopen(url + (f"&pageToken={token}" if token else "")) as r:
            d = json.load(r)
        yield from d.get("items", [])
        token = d.get("nextPageToken")
        if not token:
            return


def _hash_verified(name):
    """Files whose bytes can legitimately differ at identical size get md5
    verification against the bucket: checkpoints (a locally RETRAINED .pt has
    the same size as the released one -- size-skip left Part 2 checkpoints in
    place and Part 0 then diffed the retrained model against the released
    mirror), manifests, and the small top-level artifacts (result JSONs get
    overwritten by local recomputes). The multi-GB immutable cache shards
    stay size-checked -- hashing 240 GB per fetch is not worth it."""
    parts = name.split("/")
    return (parts[0] in ("checkpoints", "manifests")
            or (parts[0] in ("movehead_cache", "positions") and len(parts) == 2))


def _md5_b64(path):
    import base64, hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def fetch(name, size, dest_root, flatten=None, md5=None):
    rel = name if flatten is None else os.path.join(flatten, os.path.basename(name))
    dst = os.path.join(dest_root, rel)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        if not (md5 and _hash_verified(name)):
            return "skip"
        if _md5_b64(dst) == md5:
            return "skip"
        print(f"  refetch (local bytes differ from mirror): {name}", flush=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.request.quote(name)}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url) as r, open(dst + ".part", "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(dst + ".part", dst)
            return "ok"
        except Exception as e:
            time.sleep(2 ** attempt)
            err = e
    raise SystemExit(f"failed after retries: {name}: {err}")


def main():
    args = sys.argv[1:]
    dry = "--dry-run" in args
    prefixes = [a for a in args if a != "--dry-run"] or ["positions", "checkpoints", "sf_out", "manifests"]
    if "eval" in prefixes:
        if len(prefixes) > 1:
            raise SystemExit("`eval` is a complete bundle; pass it alone")
        jobs = [("checkpoints", None), ("manifests", None),
                ("positions", _eval_keep), ("movehead_cache", _eval_keep)]
    else:
        jobs = [(p, None) for p in prefixes]
    for p, keep in jobs:
        if p not in DEST:
            raise SystemExit(f"unknown prefix {p}; choose from {sorted(DEST)} or `eval`")
        n = done = skipped = 0
        total = 0
        for obj in list_objects(p):
            if keep is not None and not keep(obj["name"]):
                continue
            n += 1
            total += int(obj["size"])
            if dry:
                print(f"{int(obj['size'])/1e6:>10.1f} MB  {obj['name']}")
                continue
            flatten = "" if p == "manifests" else None
            r = fetch(obj["name"], int(obj["size"]), DEST[p], flatten=flatten, md5=obj.get("md5Hash"))
            done += r == "ok"; skipped += r == "skip"
            if n % 200 == 0:
                print(f"[{p}] {n} objects ({total/1e9:.1f} GB seen; {done} fetched, {skipped} present)", flush=True)
        verb = "would download" if dry else f"({done} fetched, {skipped} already present)"
        print(f"[{p}] DONE: {n} objects, {total/1e9:.1f} GB {verb}", flush=True)


if __name__ == "__main__":
    main()
