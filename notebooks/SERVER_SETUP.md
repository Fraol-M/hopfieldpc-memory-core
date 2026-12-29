# Full-data training on your SSH / Jupyter server

The fork branch contains the current desktop UI, full training launcher, four
memory builders, restart checkpoints, frozen recall notebook/launcher, and tests.
The server trains; the native Tk desktop UI can stay on your Windows computer.

## 1. Update your server checkout

Run these commands in the **VS Code Remote SSH terminal** (or JupyterLab terminal):

```bash
cd ~/hopfieldpc-memory-core
git fetch origin
git switch frozen-memory-recall
git pull --ff-only origin frozen-memory-recall
```

For a new checkout instead:

```bash
git clone --branch frozen-memory-recall --single-branch https://github.com/Fraol-M/hopfieldpc-memory-core.git
cd hopfieldpc-memory-core
```

## 2. Use the server's CUDA Python environment

Your previous log showed a working RTX 3090 and CUDA-enabled PyTorch. Reuse that
Python environment, or create a virtual environment that can see its packages:

```bash
python -m venv --system-site-packages .venv-full
source .venv-full/bin/activate
python -m pip install -r requirements-server.txt
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device')"
```

The package file does not force an upgrade of your working PyTorch. PyTorch and
torchvision must be a compatible pair. The default training command requires
CUDA and stops if it is unavailable; CPU is an explicit `--device cpu` option.

## 3. Train the full baseline and build all four banks

```bash
python -u notebooks/prepare_full_experiment.py --device cuda 2>&1 | tee full_training.log
```

This uses the original **full_v2_5ep** research protocol:

| Setting | Value |
|---|---|
| Training images per seed | 55,000 |
| Validation images | 5,000 |
| Official test images | 10,000 |
| Seeds | 0, 1, 2 |
| Epochs | 5 per seed |
| Optimizer | Adam, learning rate 0.001 |
| Batch size | 128 |
| Stored embeddings | 55,000 x 64 per seed |
| Memory banks | K-means, Herding, K-center, K-medoids |
| Main bank size | 8 per digit = 80 vectors |
| Classification read | Centered cosine, beta 20, one read |

Five full-data epochs provide about **2,150 optimizer updates per model**, versus
about 15 in the five-epoch 320-image smoke run. We preserve the declared comparison
protocol rather than silently changing epoch count or selecting a best checkpoint
from test results. Larger training data does not guarantee any specific noisy-input
accuracy, so the script measures the direct CNN and all four memory reads.

MNIST downloads on first use through torchvision. Banks use training embeddings
only. The final CNN is frozen before building them. K-medoids computes full
per-class CPU distance matrices; it is not a GPU operation. Builder time and peak
RAM are recorded. Only the main K=8 banks are built; other capacity/beta ablations
are not claimed as completed.

At the end the script prints `READY: /exact/run/path`. It also writes
`reports/full_memory/latest_run.json`. Each run contains:

```text
manifest.json
export_manifest.json
accuracy.csv                    # 10,000-test-image classifier results
training_history.csv
construction.csv
seed_0/                         # also seed_1 and seed_2
  model.pt
  model.json
  training_history.json
  training_resume.pt
  split_ids.npz
  embeddings.npz
  embeddings.json
  banks/                        # all four K=8 .npz + metadata
  queries/                      # clean / Gaussian / salt-pepper / occlusion
```

The measured test conditions are clean, Gaussian 0.1/0.35/0.5, salt-and-pepper
0.05/0.15/0.3, and occlusion side 7/10/14 pixels. Noise streams are paired across
methods within each seed. These bulk test streams differ from resetting the live
UI's single-image noise seed for every individual image. All conditions are
reported; no test score selects beta or training duration.

## 4. Keep training through SSH disconnections, or resume

For an unattended terminal run, use a terminal session manager available on the
server, or start the same command with nohup:

```bash
nohup python -u notebooks/prepare_full_experiment.py --device cuda > full_training.log 2>&1 &
tail -f full_training.log
```

Launch either the foreground or background command once, not both. If training
stops, run this with the same checkout, environment and settings:

```bash
python -u notebooks/prepare_full_experiment.py --device cuda --resume latest 2>&1 | tee -a full_training.log
```

Training resumes after the last completed epoch, including Adam and shuffle/RNG
state. An unfinished epoch is repeated. Finished CNNs and bank builds are reused;
a builder interrupted before completion is rebuilt. The exact run path also works
with `--resume /exact/run/path`. Changing code or software versions requires a new
run. Ready status is written only after all three seeds and evaluations finish.

For a deliberately reduced installation check only, use `--smoke` and a separate
`--output-root reports/server_smoke`; the normal command never selects smoke data.

## 5. Run the full stored-pattern recall experiment

After training/building completes, from the same repository/environment:

```bash
RUN=$(python -c "import json; print(json.load(open('reports/full_memory/latest_run.json'))['run_dir'])")
python notebooks/run_frozen_recall.py --profile full --source "$RUN/seed_0" --output outputs/recall_full/seed_0
```

The recall launcher runs its pilot, then all nested-bank/noise/beta/read conditions
up to 55,000 stored rows. Each row is tested in query batches of 128. Rerun the same
command to resume completed batches. Use another source/output per additional
seed, e.g. `seed_1` and `seed_2`.

`accuracy.csv` above measures classification of test images. Recall `summary.csv`
measures recovery of stored feature vectors. They answer different questions.

Generate PNG/SVG figures and a combined PDF from a completed recall summary:

```bash
python notebooks/plot_recall.py outputs/recall_full/seed_0/full/summary.csv --output outputs/recall_full/seed_0/figures
```

## 6. Load the trained model in the Windows desktop UI

Copy the **entire generated run folder**, including all seed folders, back under
your local project's `reports/full_memory/`. Use VS Code's remote file download,
or from local PowerShell with your configured SSH host alias:

```powershell
scp -r YOUR_SSH_ALIAS:~/hopfieldpc-memory-core/reports/full_memory C:/Users/fraol/Documents/hopfiled/reports/
```

Your existing local official MNIST data can be reused. Keep the same fork checkout
up to date; the UI verifies the model, data and bank identities. Launch locally:

```powershell
python -m dashboard.app
```

Automatic discovery now prefers a valid full research run over a remembered smoke
run. You can also use **Experiment → Source run** and choose the new folder that
contains `manifest.json`. The header should say `full_v2_5ep`, **5 epochs**, and
**seeds [0,1,2]**, with no SMOKE TEST label. Live query then uses the new frozen
checkpoint and its corresponding banks. Native Tk windows need a graphical
desktop; a headless SSH/Jupyter server is sufficient for training and recall.
