#!/bin/bash
# Replication (rp_) step 1: one Lichess monthly dump (2026-06..2026-11; array index -> month).
# database.lichess.org serves ~1 MB/s per connection and answers 429 to many parallel
# connections, so the dump is fetched as 32 byte ranges, 4 at a time (resumable, with backoff), into a temporary staging dir on scratch (size checked against Content-Length),
# then the parts are concatenated in order through a named pipe into
# extract/extract_style_players.py, and the staging dir is deleted -- no dump is kept.
# Extraction keeps rated blitz/rapid games with BOTH players >= 2500 and every mover row,
# cap 3000 rows/player/month (the GM tranche's cap; the 2500+ pool's 250 cap is emulated in
# rp_select.py). Output: data/positions/rp_raw/<month>/part-*.parquet + _DONE (re-runs skip
# finished months; finished range parts are reused after a preemption).
# Feeds: supplement "Replication on later games" (numbers.json section `replication`).
#   sbatch --account=$SLURM_ACCOUNT -p $PARTITION --requeue \
#     --comment="$PREEMPT_COMMENT" \
#     --array=0-5%2 rebuttal/replication/rp_extract.sbatch
#SBATCH --job-name=rp_extract
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/rp/%x-%A_%a.out
set -uo pipefail
# order: months already partly staged first; run with %2 so two months share the bandwidth
MONTHS=(2026-07 2026-09 2026-06 2026-08 2026-10 2026-11)
# Content-Length of each dump as served on 2026-12-09 (a HEAD request can itself be answered 429)
declare -A SIZES=([2026-06]=28241946492 [2026-07]=29051046504 [2026-08]=30145862359 [2026-09]=29224520887 [2026-10]=30982323881 [2026-11]=30885485643)
M=${MONTHS[$SLURM_ARRAY_TASK_ID]}
cd $RUN_ROOT/code
[ -f data/positions/rp_raw/$M/_DONE ] && { echo "$M done"; exit 0; }
U=https://database.lichess.org/standard/lichess_db_standard_rated_$M.pgn.zst
STAGE=$RUN_ROOT/rp_stage/$M; mkdir -p $STAGE
SIZE=${SIZES[$M]}
LIVE=$(curl -fsIL $U | awk 'tolower($1)=="content-length:"{v=$2} END{print v+0}')
[ "${LIVE:-0}" -gt 0 ] && [ "$LIVE" != "$SIZE" ] && { echo "FAILED month=$M served size $LIVE != recorded $SIZE"; exit 1; }
NP=32; CH=$(( (SIZE + NP - 1) / NP ))
echo "$M size=$SIZE parts=$NP start $(date)"
seq 0 $((NP-1)) | xargs -P 4 -I{} bash -c '
  i={}; s=$(( i * '$CH' )); e=$(( s + '$CH' - 1 )); [ $e -ge '$SIZE' ] && e=$(( '$SIZE' - 1 ))
  f='$STAGE'/part_$(printf %03d $i); want=$(( e - s + 1 ))
  for t in $(seq 1 60); do
    [ -f $f ] && [ $(stat -c %s $f) -eq $want ] && exit 0
    rm -f $f
    have=0; [ -f $f.tmp ] && have=$(stat -c %s $f.tmp)
    [ $have -ge $want ] && { rm -f $f.tmp; have=0; }
    # -f: an HTTP error (e.g. 429) is a failure, never saved as data; resume the partial range
    curl -fsS -r $(( s + have ))-$e '$U' >> $f.tmp && [ $(stat -c %s $f.tmp) -eq $want ] && mv $f.tmp $f && exit 0
    sleep $(( 30 + RANDOM % 60 ))
  done
  echo "range $i failed"; exit 1'
GOT=$(cat $STAGE/part_* | wc -c)
[ "$GOT" = "$SIZE" ] || { echo "FAILED month=$M bytes $GOT != $SIZE"; exit 1; }
echo "$M downloaded $(date)"
rm -rf data/positions/rp_raw/$M
mkdir -p data/lichess
F=data/lichess/lichess_db_standard_rated_$M.pgn.zst
FIFO=/tmp/rp_${M}_$$.fifo
rm -f "$F" "$FIFO"; mkfifo "$FIFO"; ln -s "$FIFO" "$F"
cat $STAGE/part_* > "$FIFO" &
CATP=$!
../env/venv/bin/python extract/extract_style_players.py --month $M --out-name rp_raw \
    --min-elo 2500 --mover-min-elo 2500 --cap-per-player 3000
RC=$?
wait $CATP
rm -f "$F" "$FIFO"
if [ $RC -ne 0 ]; then echo "FAILED month=$M extract_rc=$RC"; rm -f data/positions/rp_raw/$M/_DONE; exit 1; fi
rm -rf $STAGE
echo "month $M done at $(date)"
