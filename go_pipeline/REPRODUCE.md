# Reproducing the Go results

The full guide is `release/reproduce/go.md`. In short, from `go_pipeline/`:

```
bash reproduce.sh verify    # download released per-move results, recompute and check the metrics,
                            # rebuild the paper's Go tables and figure (no engine, minutes)
bash reproduce.sh retrain   # re-train the KGS models from the released caches, then verify
bash reproduce.sh scratch   # everything, engine included: run_kgs_hist.sh and run_hist.sh
```

Released files are listed with checksums at
https://matilda-aaai27-release.s3.amazonaws.com/index.html (Go section). Professional game records
are GoGoD-licensed and not redistributed; see `release/DATA_AVAILABILITY.md`.
