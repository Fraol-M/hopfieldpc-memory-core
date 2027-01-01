# Train on the server, query on your PC

**For the three-layer comparison, follow [Phase 1](PHASE1.md).** It reuses the
existing MNIST and Fashion-MNIST ZIPs and adds KMNIST. The rest of this page
describes the original single-layer workflow.

The server trains, exports features, constructs memory banks and evaluates them.
Your PC imports a ZIP and runs frozen CPU inference without a server connection,
training or dataset downloads. The prototype comparison notebook supported MNIST
only; this workflow adds Fashion-MNIST explicitly. No other dataset loaders were
present in that notebook. RGB datasets need another model/preprocessing contract.

## Server setup

In VS Code Remote SSH or JupyterLab, clone your fork:

```bash
git clone --branch frozen-memory-recall --single-branch https://github.com/Fraol-M/hopfieldpc-memory-core.git
cd hopfieldpc-memory-core
```

For an existing checkout of your fork: `git pull --ff-only origin frozen-memory-recall`.
Here `origin` means your fork. Reuse the server's working CUDA PyTorch environment:

```bash
python -m venv --system-site-packages .venv-full
source .venv-full/bin/activate
python -m pip install -r requirements-server.txt
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA')"
```

Requirements do not force an upgrade of working PyTorch. PyTorch and torchvision
must be compatible. The normal command requires CUDA; CPU needs `--device cpu`.

## Train, freeze and export

Open [server_training_and_export.ipynb](server_training_and_export.ipynb) in this
environment, or run:

```bash
python -u notebooks/prepare_full_experiment.py --datasets mnist fashion-mnist --epochs 20 --seeds 0 1 2 --device cuda
```

To survive terminal disconnection, launch the same job once with:

```bash
nohup python -u notebooks/prepare_full_experiment.py --datasets mnist fashion-mnist --epochs 20 --seeds 0 1 2 --device cuda > full_training.log 2>&1 &
tail -f full_training.log
```

Use either notebook or terminal job per output root. Datasets/seeds run sequentially;
downloads happen on the server on first use.

| Setting | Value |
|---|---|
| Datasets | MNIST, Fashion-MNIST |
| Split per dataset/seed | 55,000 train / 5,000 validation / 10,000 official test |
| Training | 20 epochs; Adam 0.001; batch 128; seeds 0, 1, 2 |
| Frozen features | 55,000 x 64 per model |
| Four banks | K-means, Herding, K-center Greedy, K-medoids |
| Bank size | 8 per class = 80 vectors per bank |
| Saved main comparison | Centered cosine; beta 20; one read |
| Export gate | Final clean validation accuracy >=97% MNIST, >=85% Fashion-MNIST |

Epochs/seeds are configurable under the distinct `server_v1` profile. The original
five-epoch experiment remains identifiable. The final checkpoint is frozen; no
test score selects duration, beta or checkpoint. Validation gates check exports;
they do not promise accuracy, especially for noisy inputs. A failed gate preserves
the model but prevents query-bundle export for that run. A deliberate override is
`--min-validation-accuracy VALUE`. Resuming a completed checkpoint does not add
epochs: changed epochs require a new run. Fashion uses fixed-range normalization
(.5/.5), MNIST .1307/.3081; this metadata travels with the model.

Banks use training features only. K-medoids builds per-class distance matrices on
CPU and can use substantial RAM/time even with a GPU. Evaluation reports clean,
Gaussian .1/.35/.5, salt-and-pepper .05/.15/.3 and occlusion side 7/10/14.
Noise is paired across methods within each seed. `accuracy.csv` measures all 10,000
test images, including the direct CNN. Other capacity/beta ablations are not claimed
as completed. For a tiny installation check, use
`--smoke --output-root reports/server_smoke`; smoke artifacts are visibly marked.

## Resume

Keep the same checkout, environment, settings and output root:

```bash
python -u notebooks/prepare_full_experiment.py --datasets mnist fashion-mnist --epochs 20 --seeds 0 1 2 --device cuda --resume latest
```

Each dataset has its own `latest_run.json`. A dataset that has not started begins
fresh. Epoch checkpoints restore Adam, shuffle and RNG state. An unfinished epoch
repeats; finished models/banks are reused. Changed implementation, software or
configuration is rejected. An exact `--resume /absolute/run/path` requires one
dataset, e.g. `--datasets mnist`. Avoid pulling new code mid-experiment.

## Transfer bundles

Each dataset writes its own paths:

```text
reports/full_memory/mnist/latest_run.json
reports/full_memory/mnist/portable/*.zip
reports/full_memory/mnist/portable_bundles.json
reports/full_memory/fashion-mnist/latest_run.json
reports/full_memory/fashion-mnist/portable/*.zip
reports/full_memory/fashion-mnist/portable_bundles.json
```

The launcher prints the precise full run path. Retain full run folders on the
server for reproducibility and large recall sweeps. Only ZIPs are needed locally:
one per dataset/seed with frozen weights, four banks, feature center/pool, class
names, preprocessing, saved metrics and pixels for offline previews. File checksums
detect corruption/mismatches. Optimizer state stays on the server. Generated
artifacts are ignored by Git; the fork holds code/instructions.

Download ZIPs with VS Code Remote SSH, or in local PowerShell using your SSH alias:

```powershell
New-Item -ItemType Directory -Force artifacts
scp 'YOUR_SSH_ALIAS:~/hopfieldpc-memory-core/reports/full_memory/mnist/portable/*.zip' artifacts/
scp 'YOUR_SSH_ALIAS:~/hopfieldpc-memory-core/reports/full_memory/fashion-mnist/portable/*.zip' artifacts/
```

Package an existing completed compatible run without retraining, on the server:

```bash
python notebooks/manage_bundles.py --export-run /absolute/completed/run --seed 0 --data-dir data --output artifacts
```

Repeat per saved seed. This verifies raw pixels against the original dataset hash.

## Query on your PC

Update your local checkout from your fork and install the smaller inference environment:

```powershell
git fetch fork
git merge --ff-only fork/frozen-memory-recall
python -m pip install -r requirements-local.txt
python -m dashboard.app
```

For a fresh clone of your fork, use `origin` instead of `fork`. Tk must be available
(standard Windows Python includes it). No CUDA GPU is needed. Choose **Menu → Import model ZIP**,
select a ZIP, and switch dataset/seed with the top **Model** selector. Repeat imports
for other ZIPs. Installed bundles live under `bundles/` and are found on later launches.
Alternatively:

```powershell
python notebooks/manage_bundles.py artifacts/YOUR_BUNDLE.zip
python -m dashboard.app
```

Live query previews input/noise and compares four banks. Fashion classes appear by
name. Other portable views show saved metrics, training history, construction costs
and stored memories. Heavy views needing fresh bulk analysis are not offered.
Confidence is not dataset accuracy; nearest training-image previews are not decoded
reconstructions. A normal PC suits single queries. Preview pixels/features take a
few hundred MB plus Python/PyTorch overhead; first load is slower than warm queries.

## Optional full stored-pattern recall on the server

Example for MNIST seed 0:

```bash
RUN=$(python -c "import json; print(json.load(open('reports/full_memory/mnist/latest_run.json'))['run_dir'])")
python notebooks/run_frozen_recall.py --profile full --source "$RUN/seed_0" --output outputs/recall_mnist/seed_0
```

Change pointer/output for Fashion-MNIST, and seed folder as needed. The launcher
reads the dataset/run description from the source manifest. Use separate persistent
outputs per dataset/seed. Repeat to resume completed batches; changed inputs,
code, device or configuration require new output folders.

```bash
python notebooks/plot_recall.py outputs/recall_mnist/seed_0/full/summary.csv --output outputs/recall_mnist/seed_0/figures
```

Recall `summary.csv` measures stored-feature recovery. Classification `accuracy.csv`
measures test-image labels: these are different experiments. Large recall sweeps
belong on the server.

To view those sweeps locally, keep each `summary.csv` together with its
`manifest.json` under `<results>/<dataset>/seed_<n>/full/`. In the desktop app
select **Menu → Open recall results** and choose `<results>`. The [Recall
tab](../dashboard/README.md#recall) reads these summaries without training or
running the sweep again.
