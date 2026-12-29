"""Build a standalone external-server recall notebook with embedded runtime."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
runtime = (ROOT/'runtime/frozen_recall.py').read_text(encoding='utf8')
nb = nbf.v4.new_notebook()
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
nb.cells = [
    md('''# Frozen-memory self-recall: nested original banks and saved representatives

Run this notebook on an external CPU/CUDA server. The fork includes the notebook, its embedded runtime, and a **320-vector smoke export** with all four saved banks. After cloning, the default `bundled_smoke` profile runs without editing paths. It is an execution check, not the 55,000-vector experiment. The `full` profile requires your full frozen export.

This extends our existing MNIST comparison using the SAME frozen features and saved K-means, Herding, K-center, and K-medoids banks. It can also read a numeric Fashion-MNIST FabricPC export. It does **not** claim to reproduce the friend's unknown scoring methods or training hyperparameters. A 5-epoch MNIST CNN export remains that experiment; it does not become a 50-epoch Fashion-MNIST PC model. To match that baseline, first export its 55,000 frozen `hidden2` states with pixels clamped and labels free.

## Declared protocol

- Original vectors: a seeded permutation of canonical source IDs, with nested prefixes N = **10, 40, 100, 256, 1,000, 4,000, 10,000, 25,000, 55,000**. No clustering is applied to these banks. Every stored row is queried.
- Exact cues: copies of stored rows; beta = **0.5, 2, 10, 50, 100, 200**. Filter out beta 0.5 when showing the friend's matched exact grid.
- Noisy cues: N = **1,000, 10,000, 55,000**, beta = **100, 200**, relative noise = **0, 0.15, 0.35**. Duplicate zero-noise tasks are run once.
- Noise convention: `q = x + sigma * ||x|| * g/||g||`, with seeded Gaussian `g`. Thus the perturbation has exactly the declared relative L2 norm. The friend's phrase “relative Gaussian noise” does not specify its scaling; confirm that definition before claiming replication.
- **1, 2, and 3 reads**: each read computes attention, mixes ORIGINAL stored values, and uses the returned vector as the next query. The memory and center never change.
- Default scores: **centered cosine**, matching our existing retrieval. Optional raw cosine and raw dot product are explicit ablations; beta has a different scale for dot product. This is not an invented matched four-way scoring comparison.
- Normalization uses epsilon 1e-8, matching our existing runtime. A query exactly at the center produces uniform attention; a degenerate stored key stops the run.
- The center is the exported full-training mean, or the full input pool mean if none was exported. It stays fixed across N. Original-bank noise directions stay fixed per source row across N, beta, score, and noise level.
- Optional four saved representative banks are evaluated separately by querying EVERY row of each bank. Their sizes are normally **80**, not 55,000. K-means cues are synthetic centroids. Comparing their self-recall to originals measures different stored sets, not a paired original-example recovery test. Noise directions across different representative sets are **not** matched examples.

This measures associative **self-recall**, not held-out classification accuracy, CNN denoising, or recovery of every training example from a compressed bank. Labels are used only for reporting class metrics. No classifier head is used.
'''),
    md('''## 1. Server setup

Use a Python environment with `torch`, `numpy`, `pandas`, and `matplotlib`. Install PyTorch appropriate to your server/CUDA driver before opening the notebook. If the other packages are missing, run `%pip install numpy pandas matplotlib` in a separate cell. The notebook does not replace your server's PyTorch installation.

Use one notebook process per output directory. Keep the runtime directory local and `OUTPUT_ROOT` on persistent storage. Interrupting a sweep is safe between completed batches; rerun with the same settings to resume. A process termination during a batch reruns only that unfinished batch. Changing inputs, configuration, code, software versions, or execution device requires a fresh output folder.
'''),
    code('''import os
# Must precede CUDA initialization for deterministic CUDA matmul.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
import sys
import numpy as np
import torch
import pandas as pd
pd.options.mode.string_storage = 'python'
import matplotlib.pyplot as plt
from IPython.display import display

print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
else:
    print('CPU selected: validate small sizes first; the full sweep can be slow.')
RUNTIME_DIR = Path.cwd() / '_frozen_recall_runtime'
RUNTIME_DIR.mkdir(exist_ok=True)
''', metadata={'tags': ['setup']}),
    code('''# Embedded source; writes only this notebook's helper, never your saved experiment.
RUNTIME_SOURCE = r\x27\x27\x27''' + runtime + '''\x27\x27\x27
runtime_path = RUNTIME_DIR / 'frozen_recall.py'
runtime_path.write_text(RUNTIME_SOURCE, encoding='utf8')
import importlib.util
spec = importlib.util.spec_from_file_location('frozen_recall', runtime_path)
recall = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recall)
print('Recall runtime ready:', runtime_path)
''', metadata={'tags': ['runtime']}),
    md('''## 2. Paths and settings — edit this cell

**Bundled test:** leave `PROFILE='bundled_smoke'` to use the included 320-row smoke export and four 80-row banks. Original-bank sizes are explicitly [10,40,100,256,320], with noisy tests at [100,320]. The saved smoke model used five epochs, as recorded in model.json. These results must be labeled smoke tests.

**Full existing run:** choose `PROFILE='full'` and set `SOURCE_DIR` to one saved `seed_0` folder containing 55,000 embeddings and the four banks. Keep model/split metadata with the export for provenance. The notebook hashes the exact numeric inputs; it does not independently prove they were generated by the claimed model.

**Other baseline:** set `SOURCE_DIR` to your export folder and `INCLUDE_SAVED_BANKS=False`. The input file must contain `embeddings`: float `[N,64]`, and unique integer `source_ids`: `[N]`. Optional `labels`: integer `[N]`, and `center`: float `[64]`. If IDs are absent, row indices are assigned, so preserve export order. Convert any framework's tensors to numeric NumPy arrays before `np.savez_compressed(...)`; pickle is never loaded.

For a direct FabricPC replication, verify 55,000 rows, the dataset, model/checkpoint identity, hidden layer, 50 epochs, seed 0, and inference settings. Record those facts in `source_description`. This notebook reuses frozen exports rather than making up missing training settings.

If a source has fewer than 55,000 vectors (e.g. a smoke run), the full sweep **stops**. Edit the size grid explicitly and label that result as a reduced experiment. N is total stored vectors; K=8 in the old comparison means 8 per class, hence 80 total.
'''),
    code('''# Runs after cloning the fork, from either repository root or notebooks/.
# For full research runs: PROFILE='full'; SOURCE_DIR=Path('/your/full/seed_0').
PROFILE = os.environ.get('FROZEN_RECALL_PROFILE', 'bundled_smoke')
if PROFILE not in ('bundled_smoke', 'full'):
    raise ValueError('Choose bundled_smoke or full explicitly')
REPO_ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                  if (p / 'notebooks' / 'recall_assets' / 'smoke_seed_0' / 'embeddings.npz').is_file()), Path.cwd())
SOURCE_DIR = Path(os.environ.get('FROZEN_RECALL_SOURCE',
                  str(REPO_ROOT / 'notebooks' / 'recall_assets' / 'smoke_seed_0')))
OUTPUT_ROOT = Path(os.environ.get('FROZEN_RECALL_OUTPUT',
                   str(REPO_ROOT / 'outputs' / 'frozen_memory_recall' / PROFILE)))
INCLUDE_SAVED_BANKS = True  # False for a standalone original-embedding export.

CONFIG = dict(
    source=str(SOURCE_DIR / 'embeddings.npz'), value_key='embeddings',
    source_description='Bundled five-epoch MNIST smoke CNN, seed 0, 320 training embeddings' if PROFILE == 'bundled_smoke'
                       else 'Existing frozen MNIST CNN training embeddings; fill in run/checkpoint identity',
    profile=PROFILE,
    expected_dim=64, seed=0, noise_seed=1729,
    sizes=[10, 40, 100, 256, 1000, 4000, 10000, 25000, 55000],
    exact_betas=[0.5, 2, 10, 50, 100, 200],
    noisy_sizes=[1000, 10000, 55000], noisy_betas=[100, 200],
    noise_levels=[0., 0.15, 0.35], reads=3,
    scores=['centered_cosine'],  # Optional ablations: 'cosine', 'dot'.
    batch_size=128, device='auto', tolerance=1e-3,
    extra_banks={},
)
if PROFILE == 'bundled_smoke':
    CONFIG.update(sizes=[10, 40, 100, 256, 320], noisy_sizes=[100, 320])
if INCLUDE_SAVED_BANKS:
    CONFIG['extra_banks'] = {
        method: dict(path=str(SOURCE_DIR / 'banks' / f'{method}_k8.npz'), value_key='values')
        for method in ('kmeans', 'herding', 'kcenter', 'kmedoids')
    }
for path in [CONFIG['source']] + [b['path'] for b in CONFIG['extra_banks'].values()]:
    if not Path(path).is_file():
        raise FileNotFoundError(f'Update paths or upload this numeric export: {path}')
print('Source:', CONFIG['source'])
print('PROFILE:', PROFILE, '| SMOKE TEST ONLY' if PROFILE == 'bundled_smoke' else '| full research sweep')
print('Persistent output:', OUTPUT_ROOT)
''', metadata={'tags': ['config']}),
    md('''## 3. Download-free correctness checks

These exercise the actual embedded read, with analytically simple vectors. They verify the weighted-original-value update, recurrent reads, target-row identity, deterministic noise, and batch invariance. They are not experimental evidence.
'''),
    code('''def check_runtime():
    memory = torch.eye(4)
    ids = torch.arange(4)
    center = torch.zeros(4)
    directions = torch.from_numpy(recall.noise_directions(4, 4, 7))
    metrics = recall.recall_batch(memory, ids, center, 'cosine', 200., memory,
                                  ids, directions, 0., 3, 1e-3)
    np.testing.assert_allclose(metrics[:, :, 0], 1.)
    np.testing.assert_allclose(metrics[:, :, 2], 0., atol=1e-6)
    low_beta = recall.recall_batch(memory, ids, center, 'cosine', 0.5, memory,
                                   ids, directions, 0.15, 3, 1e-3)
    np.testing.assert_allclose(low_beta[:, :, 8], 0.15, atol=1e-6)
    q = memory + 0.15 * directions
    expected = []
    for step in range(3):
        w = torch.softmax(0.5 * (torch.nn.functional.normalize(q, dim=1) @ memory.T), dim=1)
        q = w @ memory
        expected.append((q-memory).norm(dim=1).numpy())
    np.testing.assert_allclose(low_beta[:, :, 2], expected, atol=1e-6)
    split = np.concatenate([
        recall.recall_batch(memory, ids, center, 'cosine', 0.5, memory[i:i+2],
                            ids[i:i+2], directions[i:i+2], 0.15, 3, 1e-3)
        for i in (0, 2)], axis=1)
    np.testing.assert_allclose(low_beta, split, atol=1e-6)
    np.testing.assert_array_equal(recall.noise_directions(4, 4, 7), directions.numpy())
    print('All runtime checks passed.')

check_runtime()
''', metadata={'tags': ['correctness']}),
    md('''## 4. Inspect inputs and run a small pilot

Check the input table before interpreting results. Identical stored rows cannot be distinguished by content; top-1 row identity breaks ties toward the first row, while reconstruction may still succeed. A cosine score also cannot distinguish positive scalar multiples. The exact cue is included in its own bank intentionally; this is self-recall, not leave-one-out evaluation.

The pilot uses the same data but its own output folder. It uses N=10 and N=1,000 for the full profile, or N=320 for the bundled smoke profile, with noisy cues and two beta values. Wall time includes score normalization, computation, reporting and checkpoint I/O. Do not assume a runtime estimate from N=10 applies to N=55,000.
'''),
    code('''pool = recall.load_bank(CONFIG['source'], CONFIG['value_key'])
print('Input shape:', pool['values'].shape)
print('Labels available:', pool['labels'] is not None)
print('Identical duplicate rows:', len(pool['values']) - len(np.unique(pool['values'], axis=0)))
print('Full-pool center supplied:', pool['center'] is not None)
for name, bank_spec in CONFIG['extra_banks'].items():
    bank = recall.load_bank(bank_spec['path'], bank_spec['value_key'])
    print(name, bank['values'].shape, '| centroids' if name == 'kmeans' else '| exemplars')

from copy import deepcopy
import time
PILOT = deepcopy(CONFIG)
pilot_n = min(1000, CONFIG['sizes'][-1])
PILOT.update(sizes=sorted({min(10, pilot_n), pilot_n}), exact_betas=[2, 200], noisy_sizes=[pilot_n],
             noisy_betas=[200], extra_banks={})
started = time.perf_counter()
pilot_rows = recall.run(PILOT, OUTPUT_ROOT / 'pilot')
print(f'Pilot wall time: {time.perf_counter()-started:.1f} seconds')
display(pd.DataFrame(pilot_rows))
''', metadata={'tags': ['pilot']}),
    md('''## 5. Full sweep — resume by rerunning this cell

The memory bank is small, but the score matrix is quadratic if all cues are processed together. Query batching avoids the full N×N allocation. At N=55,000 and batch size 128, each float32 score/attention matrix is about **28 MB**; intermediate matrices and the CUDA context use additional memory. No mixed precision or TF32 is used. Lower `batch_size` if necessary and choose a new output directory when changing settings.

All rows are tested. Per-row/per-read metrics are saved in atomic compressed batch shards; summaries are rebuilt from shards, including after an interruption. A completed task is skipped on resume. Set `RUN_FULL=False` to run only the pilot. There is no automatic server shutdown, cloud upload, or permission change.
'''),
    code('''RUN_FULL = True
if RUN_FULL:
    full_rows = recall.run(CONFIG, OUTPUT_ROOT / 'full')
    table = pd.DataFrame(full_rows)
    display(table)
    print('Summary:', OUTPUT_ROOT / 'full' / 'summary.csv')
else:
    print('Pilot only. Set RUN_FULL=True when ready.')
''', metadata={'tags': ['full-sweep']}),
    md('''## 6. Results and interpretation

- `top1_row`: fraction where the target stored row had the highest attention in THAT read. This is not a nearest-neighbor decision on the returned vector.
- `target_weight`: mean attention assigned to the target row. A correct argmax can coexist with low target weight.
- `relative_l2`: `||returned - original cue target|| / ||original cue target||`. Lower is better; zero is exact reconstruction.
- `cosine_to_target`: raw cosine of returned vector and original target. Higher is better; it does not measure vector magnitude recovery.
- `within_tolerance`: fraction with relative L2 ≤ the declared `tolerance` (default 0.001). This is an approximate reconstruction threshold, not exact floating-point equality.
- `entropy`: attention entropy in natural-log units. Maximum is log(N), so compare bank sizes carefully.
- `top1_class` and `true_class_mass`: label-based diagnostics, blank when labels are absent. These are not predictions from the frozen classifier head.
- `cue_relative_l2`: measured initial noise magnitude, repeated across reads for reference.

Interpret complete tasks only. Each mean uses EVERY tested bank row equally. One seed gives descriptive results, not an uncertainty estimate. No test result is used to choose beta. The saved config identifies the score and noise convention. For the matched exact-cue beta grid, filter beta to [2,10,50,100,200].

Files: `manifest.json` records inputs/config/code hash; `nested_order.npz` records source IDs; `execution_device.json` records hardware; `tasks/<id>/task.json` describes each condition; `batch_*.npz` holds `[read, query, metric]` arrays and bank-row IDs; `summary.csv` contains means and completion flags. Metrics are ordered by `recall.METRICS`. Copy the entire output folder to preserve provenance and resume state. To reconstruct a noisy cue, use its saved source ID, `nested_order.npz`, the original numeric export, and the manifest's noise seed.
'''),
    code('''RESULT_DIR = OUTPUT_ROOT / ('full' if RUN_FULL else 'pilot')
rows = recall.summarize(RESULT_DIR)  # Can also run this after an interrupted sweep.
table = pd.DataFrame(rows)
complete = table[table['complete']].copy()
display(complete)
exact = complete[(complete.bank == 'original') & (complete.noise == 0)]
for score, group in exact.groupby('score'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for beta, curve in group[group.read == CONFIG['reads']].groupby('beta'):
        curve = curve.sort_values('n')
        axes[0].plot(curve.n, curve.top1_row, marker='o', label=f'beta={beta:g}')
        axes[1].plot(curve.n, curve.relative_l2, marker='o', label=f'beta={beta:g}')
    axes[0].set_ylabel('Correct stored-row argmax fraction')
    axes[1].set_ylabel('Mean relative L2 reconstruction error')
    for ax in axes:
        ax.set_xscale('log'); ax.set_xlabel('N stored original vectors'); ax.grid(alpha=0.25)
    axes[0].legend()
    fig.suptitle(f'{score}: exact cue after {CONFIG["reads"]} reads; seed {CONFIG["seed"]}')
    fig.tight_layout()
    fig.savefig(RESULT_DIR / f'exact_{score}.png', dpi=160)
    plt.show()
''', metadata={'tags': ['results']}),
]
nb.metadata.update(kernelspec={'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                   language_info={'name': 'python', 'version': '3.11'},
                   frozen_recall_protocol={'version': 1, 'reads': [1, 2, 3], 'training': False})
nbf.validate(nb)
target = ROOT/'frozen_memory_recall.ipynb'
nbf.write(nb, target)
print(target)
