# <Experiment name>  (run prefix: <xx_>)

**Paper:** where it appears (main text section / table / figure; supplement subsection) and the
`numbers.json` section(s) whose macros it feeds (e.g. `search_alloc` -> `\NSearchAlloc...`).

**Inputs:** data it reads (paths on the cluster scratch and/or the release bundle), checkpoints, external
downloads (URL + date fetched), with checksums where they exist.

**Steps (exact commands, in order):**
1. `<command>`  -- where it runs (the cluster $PARTITION via spot runner / sbatch flags / laptop for paper
   builds only), approximate CPU-hours and wall time, run names.
2. ...

**Outputs:** files written (paths), what is pulled into `pipeline/data/camera/` (per-row parquets
registered in `perrow/models.json`, small JSONs in `analysis/`), what is archived.

**Regenerate the paper numbers:** `make_numbers.py <section>`, `make_tables.py`, figure script.

**Checks:** assertions / reproduction tests the scripts run, and known nondeterminism
(e.g. Stockfish multi-thread search; seeds).
