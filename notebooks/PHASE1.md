# Phase 1 · Where should the CNN read from memory?

Use the server to build the banks and measure their performance. Import one
ZIP per model on the desktop. The PC runs frozen inference on the CPU.

| Dataset | Seeds | What happens on the server |
| --- | --- | --- |
| MNIST | 0, 1, 2 | Reuse all three 20-epoch checkpoints and their L8 banks |
| Fashion-MNIST | 0, 1, 2 | Reuse all three 20-epoch checkpoints and their L8 banks |
| KMNIST | 0, 1, 2 | Train three clean CNNs for 20 epochs each, freeze and build all layers |

Each seed uses 55,000 training images, 5,000 validation images and 10,000 test
images. The 12 banks for a model share its frozen weights and training split.
Each bank holds 8 prototypes per class, 80 total. Across nine models this gives
**108 banks**. The old ZIPs supply 24 banks and this run constructs 84.

## Start on the server

In the existing VS Code Remote SSH terminal, run this block once. It works
with the earlier single-branch clone. The checkout keeps the original reports,
virtual environment and data.

```bash
(
  set -e
  cd ~/hopfieldpc-memory-core
  source .venv-full/bin/activate
  branch=multi-layer-memory-experiment
  git fetch https://github.com/Fraol-M/hopfieldpc-memory-core.git "refs/heads/$branch"
  if git show-ref --verify --quiet "refs/heads/$branch"; then
    git switch "$branch"
    git merge --ff-only FETCH_HEAD
  else
    git switch -c "$branch" FETCH_HEAD
  fi
  python -m pip install -r requirements-server.txt
  bash notebooks/start_phase1.sh
  tail -f reports/phase1.log
)
```

The launcher checks CUDA and exercises all 12 paths on small synthetic inputs.
It looks for the six original ZIPs under
`reports/full_memory/<dataset>/portable/` or directly in `reports/full_memory/`.
Missing files are fetched with GitHub CLI from the fork's
[trained-memory-20261229 release](https://github.com/Fraol-M/hopfieldpc-memory-core/releases/tag/trained-memory-20261229).
It checks the release hashes, weights, splits and a feature sample. A missing or
changed checkpoint stops the run. The full workflow never retrains MNIST or
Fashion-MNIST. The KMNIST cache check uses torchvision first, with a
[checksum-verified mirror](https://huggingface.co/datasets/tanganke/kmnist)
if the original download fails.

After the launcher prints the process ID, Ctrl+C stops the log viewer. The
background job stays on the running server. Keep the Jupyter server active.
If it stops, restart in the same checkout and environment with the same GPU type.

```bash
cd ~/hopfieldpc-memory-core
source .venv-full/bin/activate
bash notebooks/start_phase1.sh
tail -f reports/phase1.log
```

The launcher checks the recorded PID to avoid starting a second job. Completed
seeds, per-class bank files and completed KMNIST epochs are reusable. The
runner checks the protocol before resuming. A new protocol needs a separate
`--output-root`. A successful full run ends with
`PHASE 1 COMPLETE | 9 models | 108 banks` and writes
`reports/phase1/complete.json`.

## What a layer comparison means

| Layer | Memory input | Values per image | Where the CNN resumes |
| --- | --- | ---: | --- |
| Early L1 | First convolution after ReLU | 25,088 | First pooling layer |
| Middle L5 | Second pooled feature map | 3,136 | First fully connected layer |
| Late L8 | Last embedding | 64 | Classification head |

```text
                         ┌─ Direct CNN ──────────────────────────── prediction
Same clean or noisy image├─ CNN to L1 → one L1 read → rest of CNN → prediction
                         ├─ CNN to L5 → one L5 read → rest of CNN → prediction
                         └─ CNN to L8 → one L8 read → head ──────→ prediction
```

Each path uses a single placement. The four builders are K-means, Herding,
K-Center Greedy and K-Medoids. Selection uses the full training pool of each
class. L1 and L5 are processed one class at a time. K-Medoids needs a square
distance matrix for one class. The full L1 and L5 activation pools stay out
of the ZIPs.

For query `q`, prototype `m_i` and layer training mean `c`, the read computes
`w = softmax(β × cosine(q − c, m_i − c))` across all 80 prototypes and
returns `Σ_i w_i m_i`. This replaces the activation at that layer. The same
frozen CNN then classifies the result.

## Read the outputs

All files below are in `reports/phase1/`. The CSVs are updated after each
finished model. Use the completion marker before sharing the full results.

| File | Contents of a complete run |
| --- | --- |
| `accuracy.csv` | 1,170 rows. Direct CNN and 12 paths, clean images and 9 matched pixel corruptions, one read with β = 20 |
| `recall.csv` | 2,916 rows. Each bank queries its own 80 rows at β = 20, 100, 200, relative Gaussian noise 0, 0.15, 0.35 and reads 1–3 |
| `construction.csv` | 108 rows. Build costs, stored bytes, extra memory and median per-image inference time |
| `training_history.csv` | Original training curves and the new KMNIST curves |
| `protocol.json`, `complete.json` | Configuration, software versions, source hashes, bundle and CSV checksums |
| `portable/phase1_<dataset>_seed<n>.zip` | Nine self-contained desktop packages |

For **classification**, use the paired change from the direct CNN at the same
seed and noise level. Gaussian levels are 0.1, 0.35 and 0.5. Salt-and-pepper
probabilities are 0.05, 0.15 and 0.3. Occlusion squares have sides 7, 10 and
14 pixels. Every method gets exactly the same corrupted pixels.

For **self-recall**, noise affects the initial vector once. Each returned
mixture becomes the next query. Top-1 counts how often the target gets the
highest attention. Relative L2 error measures how far the mixture moved from
that target. Different methods have different targets. The earlier original
55,000-vector sweep stays with its original models.

For **costs**, L8 records the original CPU build. L1 and L5 report the sum of
per-class selection times and peak extra memory above the class feature pool.
These costs depend on hardware and measurement scope. Inference times include
the CNN, with weights, input and memory already loaded. Each time is the median
of ten trials after two warm-ups.

## Bring the results back to Windows

Use VS Code Remote SSH to download the ZIPs from `reports/phase1/portable/`
to `artifacts/phase1/` in the local checkout. A single ZIP is enough to try
one model. To transfer all nine via a GitHub release instead, use this optional
command **on the server** after the full job completes. It publishes to the fork.

```bash
cd ~/hopfieldpc-memory-core
export PATH="$HOME/.local/bin:$PATH"
test -f reports/phase1/complete.json && gh release create phase1-layers-v1 \
  --repo Fraol-M/hopfieldpc-memory-core --target "$(git rev-parse HEAD)" \
  --title "Phase 1 · Three-layer memory comparison" \
  --notes "MNIST, Fashion-MNIST and KMNIST. Three seeds per dataset." \
  reports/phase1/portable/*.zip reports/phase1/*.csv \
  reports/phase1/protocol.json reports/phase1/complete.json
```

If you used the release, download it from **local PowerShell**.

```powershell
Set-Location "$HOME\Documents\hopfiled"
gh release download phase1-layers-v1 --repo Fraol-M/hopfieldpc-memory-core --dir artifacts/phase1
```

Then install the downloaded models in **local PowerShell**.

```powershell
Set-Location "$HOME\Documents\hopfiled"
python -m pip install -r requirements-local.txt
Get-ChildItem -LiteralPath .\artifacts\phase1 -Filter 'phase1_*.zip' | ForEach-Object {
    python notebooks/manage_bundles.py $_.FullName
}
python -m dashboard.app
```

Choose a model marked **3 layers**, then **Live query → All layers**. Use
**Accuracy** for test-set comparisons and **Recall** to inspect repeated reads
for one layer. Install all three ZIPs from the same experiment for a dataset to
enable three-seed averages in Recall. See the [desktop guide](../dashboard/README.md).

## Optional checks

To check only the device and existing models, use
`python notebooks/run_multilayer.py --device cuda --check-only --fetch-missing`.
For a small pipeline check, use
`python notebooks/run_multilayer.py --smoke --device cpu`. This trains
temporary one-epoch models on 320 images in `reports/phase1_smoke/`.
Use these outputs only to verify execution.
