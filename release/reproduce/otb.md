# Over-the-board games  (run prefix: otb_)

**Paper:** supplement subsection "Over-the-board games" (and a main-text sentence if the
authors promote it); numbers.json section `otb` (macros `\NOtb...`), including `otb.conversion`
for the FIDE-to-Lichess rating map. Status: complete (2026-12-09).

**Inputs:**
- Lichess broadcast database, monthly PGN dumps 2024-01 .. 2026-11,
  `https://database.lichess.org/broadcast/lichess_db_broadcast_YYYY-MM.pgn.zst` (fetched
  2026-12-08 to the cluster `$RUN_ROOT/otb/raw/`; checksums in
  `raw/SHA256SUMS`).
- FIDE official rating lists, `https://ratings.fide.com/download/{rapid,blitz}_<mon><yy>frl_xml.zip`
  for every month 2024-01 .. 2026-12, and the combined current list `players_list_xml.zip`
  (2026-12; names, federation, title, birth year). Checksums in `otb/fide/SHA256SUMS`.
- Lichess accounts for the rating map: the camera-ready account re-query
  (`pipeline/data/rebuttal/lichess_users_2026-10-25.json`, FIDE-titled accounts) plus the Lichess
  blitz/bullet top-200 leaderboards; profiles via `POST https://lichess.org/api/users` (snapshot
  with fetch date in `otb/linkage/profiles.json`).
- Linkage source per pair is recorded (`pairs.parquet:source`). Lichess publishes no FIDE-ID ->
  account mapping (its FIDE player pages and broadcast player lists carry no account links), so
  the only source used is `profile`: the account holder's stated real name matches the FIDE name,
  the Lichess-verified title equals the FIDE title, and any stated FIDE rating is within 100 of
  the FIDE standard rating; ambiguous names are dropped.
- Frozen camera-ready checkpoints `runs/e1w_W_s{0,1,2}/base_3k.pt`, the no-engine model, Maia-3 23M.

**Steps (exact commands, in order; all on the cluster):**
1. Fetch dumps (login node, ~15 min, network only):
   `cd $RUN_ROOT/otb/raw && for m in 2024-01 ... 2026-11; do curl -sfO https://database.lichess.org/broadcast/lichess_db_broadcast_$m.pgn.zst; done; sha256sum *.zst > SHA256SUMS`
2. FIDE lists and rating map (login node, network; ~20 min):
   `P=$RUN_ROOT/env/venv/bin/python; cd $RUN_ROOT/otb && $P code/otb_fide.py . && $P code/otb_linkage.py .`
3. Game selection ($PARTITION, 1 job, < 1 CPU-hour):
   `sbatch --account=$SLURM_ACCOUNT -p $PARTITION --comment="$PREEMPT_COMMENT" --requeue -c 2 --mem=16G -t 2:00:00 --wrap "$P code/otb_filter.py ."`
4. Decision rows ($PARTITION, 1 job, ~15 min): `sbatch ... -c 1 --mem=32G -t 3:00:00 --wrap "$P code/otb_positions.py . $RUN_ROOT/code"`
   -> `code/data/positions/otb_{blitz,rapid}_{m200,m100,0,p100,p200}/`. Movers FIDE >= 2400 from
   ply 2 on; ratings = the game month's official FIDE rapid or blitz list mapped by the fitted
   linear conversion (`linkage/conversion.json`), plus the offset. Offset 0 keeps every game; the
   +/-100, +/-200 offsets use a fixed 25% of games (md5(game_id) % 4 == 0), flagged `sens`.
5. Phase B chain (from `code/` on the cluster): `bash otb/otb_chain.sh feat` -- Maia-3 23M featurization
   (`rebuttal/cluster/feat_array.sbatch`, `rebuttal/featurize_fix.py`), then one dependent job that
   writes the vocabulary masks and Stockfish tasks (`otb/otb_tasks.py masks|tasks`) and submits:
   depth-14 Stockfish 17.1 annotation (`rebuttal/cluster/sf_array.sbatch`, DEPTH=14 TIMEOUT_S=10,
   the camera-ready v8 settings), the sidecar join (`annotate/join_sf_sidecars.py --src
   'data/sf_out/otb/*' --out otb_sidecar_v8`), scoring of the frozen checkpoints e1w_{W,N}_s{0,1,2}
   (`rebuttal/cluster/cpu.sbatch otb/otb_runs.txt`, train_rb.py MODE=eval) and the summary
   (`otb/otb_summarize.py`). Job ids in `otb/chain_jobs.txt`. Cost as run: featurization 1,137 shards of 5,000 rows
   (~10 min wall on 72 x 16 CPUs); annotation 11,330 tasks of 500 rows at ~17 min each
   (~3,200 CPU-hours; two array elements hit the 2 h limit and their 52 tasks were rerun with
   `-t 8:00:00` from `lists/sf_missing.txt`, the unfinished lines of `lists/sf.txt`); scoring
   6 runs x 10 sets (minutes each); summary one 4-CPU job.
6. Pull the summary (only file that leaves the cluster): `otb/otb_summary.json` ->
   `pipeline/data/camera/analysis/otb.json`; `linkage/conversion.json` -> `analysis/otb_conversion.json`;
   `filt/filter_summary.json` + `positions_summary.json` -> `analysis/otb_data.json`.

**Outputs:** `otb/filt/games.parquet` + `filter_summary.json`; `otb/fide/*.parquet`;
`otb/linkage/{profiles.json,pairs.parquet,conversion.json}`; the summaries in git,
`pipeline/data/camera/analysis/otb.json`, `otb_conversion.json` and `otb_data.json`, which are all
the paper uses. Per-row parquets (`perrow/otb_*.parquet`) were never produced. The Stockfish
sidecar is in the release bucket as `pipeline/data/movehead_cache/otb_sidecar_v8.tar`.

**Regenerate the paper numbers:** `cd pipeline && .venv/bin/python camera/make_numbers.py otb`
(`sec_otb` reads the three analysis JSONs into numbers.json `otb`).

**Checks:** dumps and FIDE archives are checksummed; duplicate broadcasts of the same game are
dropped; each kept game has a clock on every ply; time-control class from the clocks (base +
40 x increment, blitz < 480 s, rapid <= 1800 s). Minors (FIDE birth year >= 2009) appear in no
artifact by name or username. Linear-fit CIs are bootstrap (2,000 resamples, seed 23).
