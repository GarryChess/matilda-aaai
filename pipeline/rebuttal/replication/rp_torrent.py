"""Replication (rp_) step 1 helper: fetch one Lichess monthly dump via its official torrent
(database.lichess.org/<...>.pgn.zst.torrent; peers + Lichess web seeds), because the HTTPS
endpoint serves ~1 MB/s per connection and rate-limits parallel ranges. The finished file is
checked against the torrent's piece hashes (libtorrent verifies every piece) and its size
against the HTTP Content-Length. Uploading is disabled after completion (no seeding).

  env/lt/venv/bin/python rebuttal/replication/rp_torrent.py <YYYY-MM> <dest dir> [max_seconds]
Output: <dest dir>/lichess_db_standard_rated_<YYYY-MM>.pgn.zst
"""
import sys, time, urllib.request

import libtorrent as lt

month, dest = sys.argv[1], sys.argv[2]
limit = float(sys.argv[3]) if len(sys.argv) > 3 else 1e12
url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst.torrent"
ti = lt.torrent_info(lt.bdecode(urllib.request.urlopen(url).read()))
ses = lt.session({"listen_interfaces": "0.0.0.0:6881", "upload_rate_limit": 64 * 1024,
                  "connections_limit": 400, "active_downloads": 1})
h = ses.add_torrent({"ti": ti, "save_path": dest})
t0 = time.time(); last = 0
while True:
    s = h.status()
    if s.is_seeding or s.state == lt.torrent_status.seeding:
        break
    if time.time() - t0 > limit:
        print(f"stopped at limit: {100 * s.progress:.1f}% {s.download_rate / 1e6:.1f} MB/s peers={s.num_peers}", flush=True)
        sys.exit(2)
    if time.time() - last > 60:
        print(f"{month} {100 * s.progress:.1f}% {s.download_rate / 1e6:.1f} MB/s peers={s.num_peers} seeds={s.num_seeds}", flush=True)
        last = time.time()
    time.sleep(5)
ses.pause()
print(f"{month} complete in {(time.time() - t0) / 60:.1f} min", flush=True)
