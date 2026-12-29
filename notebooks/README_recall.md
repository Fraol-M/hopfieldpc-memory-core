# Run frozen-memory recall from the fork

To replace the bundled smoke model with a full 55,000-image training run, follow
[SERVER_SETUP.md](SERVER_SETUP.md) first. The server launcher trains the baseline,
builds all four banks, and exports both classifier and recall inputs.

This branch includes the standalone notebook, embedded/readable runtime, server
launcher, dependencies, tests, and the available frozen MNIST smoke exports for
K-means, Herding, K-center, and K-medoids.

**The included data has 320 training embeddings and four 80-vector banks.**
It came from the saved five-epoch `smoke_v2` run. It is an execution check, not evidence
for the full 55,000-vector experiment. Original files and checksums are recorded
in `recall_assets/smoke_seed_0/provenance.json`.

## Server: clone and run

```bash
git clone --branch frozen-memory-recall --single-branch https://github.com/Fraol-M/hopfieldpc-memory-core.git
cd hopfieldpc-memory-core
python -m pip install -r notebooks/requirements-recall.txt
python notebooks/run_frozen_recall.py
```

Use an environment with a PyTorch build compatible with the server's GPU. The
launcher automatically uses CUDA when available and CPU otherwise. It runs a
pilot, then the bundled smoke sweep. Results and resume checkpoints are under
`outputs/frozen_memory_recall/bundled_smoke/`. No images are downloaded and no
CNN is retrained.

For a pilot only:

```bash
python notebooks/run_frozen_recall.py --pilot-only
```

For a notebook interface:

```bash
python -m jupyter lab notebooks/frozen_memory_recall.ipynb
```

Run the cells in order. The default `bundled_smoke` profile locates the included
files from either the repository root or `notebooks/`. Choose persistent storage
by setting `OUTPUT_ROOT` in the config cell. The notebook embeds its runtime, so
it can also be copied separately with an appropriate numeric export.

## Full experiment with your frozen exports

The 55,000-row export is not available in this checkout. Copy your full saved
`seed_0` folder to the server with this layout:

```text
seed_0/
  embeddings.npz
  banks/
    kmeans_k8.npz
    herding_k8.npz
    kcenter_k8.npz
    kmedoids_k8.npz
```

Then run:

```bash
python notebooks/run_frozen_recall.py --profile full --source /path/to/full/seed_0 --output /persistent/results/recall_full
```

In the notebook instead, change `PROFILE` to `'full'`, `SOURCE_DIR` to the full
export, and `OUTPUT_ROOT` to a new persistent folder. Full mode stops if fewer
than 55,000 embeddings are available. Keep the original model, split and run
metadata with the exports for provenance. Numeric file checks do not independently
prove the claimed training history.

## Protocol and results

The full original-vector sweep uses nested banks up to 55,000 rows, beta
0.5/2/10/50/100/200, relative Gaussian-direction noise 0/0.15/0.35, and 1-3 reads.
Noisy tests use N=1,000/10,000/55,000 and beta=100/200. Every stored row is queried
in batches. The bundled smoke profile explicitly uses N=10/40/100/256/320, with
noisy tests at N=100/320. The four saved K=8 banks are tested separately at their
actual size, normally 80. Representatives are reused exactly, not rebuilt.

Retrieval defaults to our centered-cosine scoring and averages original memory
values. The full-pool center stays fixed. Noise has exact relative L2 magnitude
sigma, using seeded Gaussian directions. Confirm this definition before claiming
replication of another experiment's relative Gaussian noise.

Metrics distinguish stored-row attention argmax, target attention, relative L2
reconstruction, cosine alignment, approximate reconstruction tolerance, entropy,
and optional label diagnostics. Self-recall of synthetic centroids and selected
exemplars tests different stored sets; it is not paired recovery of the same
original training examples. These results do not measure CNN-head classification
accuracy.

Rerun the same command/configuration to resume. Completed query batches are
preserved. Use one process per output directory. Changed input files, settings,
runtime code, software versions, or execution device require a new output folder.
`summary.csv` reports each condition/read and its completion status. The notebook
can also plot the saved results.

## Development

Rebuild the embedded runtime after editing `runtime/frozen_recall.py`:

```bash
python notebooks/_build_analysis/build_recall_notebook.py
```

Download-free verification executes every notebook cell on a small synthetic
export, checks the real bundled exports through the launcher, and verifies reads,
batching, nested memory ordering and restart behavior:

```bash
python -m pytest notebooks/tests/test_frozen_recall.py -q
```
