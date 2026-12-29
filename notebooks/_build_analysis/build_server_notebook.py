"""Build a small repo-backed server training/export notebook and entry links."""
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
cells = [nbf.v4.new_markdown_cell('''# Server training → portable local queries

Run this notebook in your cloned **fork** on the external server. It trains MNIST
and Fashion-MNIST on the full training split, freezes the CNN, builds all four
prototype banks, evaluates them, and exports one offline query ZIP per dataset/seed.
The original prototype comparison supported MNIST only; Fashion-MNIST is explicitly
added here with its own labels and normalization.

First install `requirements-server.txt` in the server's working CUDA environment.
See [SERVER_SETUP.md](SERVER_SETUP.md) for SSH setup, resume and local installation.
This notebook depends on the repository; uploading it alone is insufficient.
Do not run another training job against the same output root simultaneously.'''),
nbf.v4.new_code_cell('''from pathlib import Path
import json
import subprocess
import sys

ROOT = Path.cwd().resolve()
if not (ROOT / 'notebooks/prepare_full_experiment.py').is_file():
    ROOT = ROOT.parent
if not (ROOT / 'notebooks/prepare_full_experiment.py').is_file():
    raise RuntimeError('Open this notebook from the repository root or notebooks directory.')
print('Repository:', ROOT)
print('Python:', sys.executable)
subprocess.run([sys.executable, '-c',
    "import torch; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); "
    "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"],
    cwd=ROOT, check=True)
'''),
nbf.v4.new_markdown_cell('''## Training settings

Defaults: 55,000 training / 5,000 validation / 10,000 test images per dataset,
20 epochs, seeds 0/1/2, 64-dimensional features, 8 memories per class in each of
K-means, Herding, K-center Greedy and K-medoids. Datasets/seeds run sequentially.
Export requires final clean validation accuracy ≥97% MNIST or ≥85% Fashion-MNIST;
these are checks, not guaranteed noisy-input accuracy. Test scores do not select
the checkpoint or beta. K-medoids construction uses CPU RAM even on a GPU server.

Set `RESUME=True` after interruption with identical code/environment/settings.
Epoch checkpoints restore optimizer and RNG state. A dataset not yet started begins
fresh. Changed epochs require a new run. For an installation check only, set
`SMOKE=True`; it uses a separate output directory and visibly marked tiny artifacts.'''),
nbf.v4.new_code_cell('''DATASETS = ['mnist', 'fashion-mnist']
EPOCHS = 20
SEEDS = [0, 1, 2]
DEVICE = 'cuda'
RESUME = False
SMOKE = False
RUN_TRAINING = False  # Set True when ready to start the server job.
OUTPUT_ROOT = ROOT / ('reports/server_smoke' if SMOKE else 'reports/full_memory')

command = [sys.executable, '-u', str(ROOT / 'notebooks/prepare_full_experiment.py'),
    '--datasets', *DATASETS, '--epochs', str(EPOCHS), '--seeds', *map(str, SEEDS),
    '--device', DEVICE, '--output-root', str(OUTPUT_ROOT)]
if RESUME: command += ['--resume', 'latest']
if SMOKE: command += ['--smoke']
print(' '.join(command))
'''),
nbf.v4.new_code_cell('''if RUN_TRAINING:
    # Output streams directly to Jupyter; the terminal/nohup workflow is also available.
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait():
            raise RuntimeError('Server workflow failed; inspect the log above. No failed run should be imported.')
    except BaseException:
        process.terminate()
        try: process.wait(timeout=20)
        except subprocess.TimeoutExpired: process.kill(); process.wait()
        raise
else:
    print('Review settings, set RUN_TRAINING=True, then run this cell.')
'''),
nbf.v4.new_markdown_cell('''## Download the completed ZIPs

Only completed, validation-gated runs produce query bundles. Keep full source runs
on the server; download the ZIPs below through VS Code or JupyterLab. Model weights,
four banks, preprocessing/classes, metrics and offline preview pixels are included.
Generated artifacts are transferred separately and are ignored by Git.'''),
nbf.v4.new_code_cell('''for dataset in DATASETS:
    index = OUTPUT_ROOT / dataset / 'portable_bundles.json'
    if not index.exists():
        print(dataset, ': no completed bundle index yet')
        continue
    for package in json.loads(index.read_text())['packages']:
        path = Path(package)
        print(dataset, ':', path, f'({path.stat().st_size / 1024**2:.1f} MiB)')
'''),
nbf.v4.new_markdown_cell('''## On your local Windows PC

Update your fork checkout, install `requirements-local.txt`, then launch:

```powershell
python -m pip install -r requirements-local.txt
python -m dashboard.app
```

Choose **Import model...** for each downloaded ZIP. Use **Model** to switch
dataset/seed, select a test image or upload one, preview noise, and query all banks.
No GPU, server connection or training is needed locally. Saved aggregate accuracy
and live single-image correctness are displayed separately. Confidence is not
accuracy; image previews are not reconstructions.

For full stored-feature recall, use [frozen_memory_recall.ipynb](frozen_memory_recall.ipynb)
or the server CLI in [SERVER_SETUP.md](SERVER_SETUP.md), using each saved seed's
original `embeddings.npz`. Full recall sweeps remain server work.''')]
notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name':'Python 3', 'language':'python', 'name':'python3'},
    'language_info': {'name':'python'}})
nbf.validate(notebook)
(ROOT/'notebooks/server_training_and_export.ipynb').write_text(nbf.writes(notebook), encoding='utf8')

for name in ('fixed_hopfield_prototype_comparison.ipynb','fixed_hopfield_retrieval_analysis.ipynb'):
    path = ROOT/'notebooks'/name
    original = json.loads(path.read_text(encoding='utf8'))
    if any('server-workflow-link' in c.get('metadata',{}).get('tags',[]) for c in original['cells']):
        continue
    link = nbf.v4.new_markdown_cell('''## Server training and local inference

For full-data MNIST/Fashion-MNIST training, four-bank export and offline local
queries, use [server_training_and_export.ipynb](server_training_and_export.ipynb).
See [SERVER_SETUP.md](SERVER_SETUP.md) for SSH commands and ZIP transfer.
The historical comparison cells above retain their original protocol.''',
        metadata={'tags':['server-workflow-link']})
    original['cells'].append(dict(link))
    path.write_text(json.dumps(original,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
