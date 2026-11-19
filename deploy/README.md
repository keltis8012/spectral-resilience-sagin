# Many-core deployment package

The manuscript numbers come from the workstation run of the scripts at the
repository root. This package exists so that the full matrix can be rerun
unchanged on a larger host:

```
full matrix = 19 constellations x 96 epochs x 2 link thresholds
            + 53-degree Starlink 1584-node shell x 96 epochs
            = 3744 independent profile evaluations
```

## Contents

```
requirements.txt     environment for the shard runner
setup.sh             one-command environment setup (Linux)
run_matrix.py        evaluates one shard of the task list
run_all.sh           launches N shards in parallel, waits, then merges
merge_results.py     merges and validates the shards into one CSV
```

## Target host

Any Linux instance with at least 32 vCPU and 32 GB of RAM; no GPU is needed.
A measured constellation task takes about 0.4 s and a 1584-node shell epoch
about 22 s on a contended laptop core, so the matrix is roughly one core-hour;
on 32 vCPU expect 5 to 10 minutes of wall time and less than 200 MB of disk.

## Run

```bash
cd deploy
bash setup.sh                 # installs requirements.txt
bash run_all.sh 32            # 32 shards, results in deploy/results/
python merge_results.py --indir results --outdir results
```

The merged `results/full_matrix.csv` uses the same column layout as the CSVs
under `outputs/`, so the scripts at the repository root read it without change.

## Scope

`run_matrix.py` imports `scripts/` from the repository root, so the package is a
thin layer over the same code that produced the manuscript. It is a reproduction
artefact: no number reported in the paper is taken from a run of this package.
