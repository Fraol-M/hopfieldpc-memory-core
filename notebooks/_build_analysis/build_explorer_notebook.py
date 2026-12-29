"""Rebuild the read-only explorer and append its entry cells without losing outputs."""
from copy import deepcopy
from pathlib import Path
import json

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT/'fixed_hopfield_prototype_comparison.ipynb'
comparison = nbf.read(COMPARISON, as_version=4)


def md(text):
    return nbf.v4.new_markdown_cell(text, metadata={'tags': ['interactive-explorer']})


def code(text, tag):
    return nbf.v4.new_code_cell(text, metadata={'tags': ['interactive-explorer', tag]})


intro = md('''# Interactive frozen-memory research explorer

Compare **K-means, Herding, K-Center Greedy, and K-Medoids** with the **Direct CNN** after training. This notebook reads an explicitly chosen saved experiment. It never trains, rebuilds banks, selects a best setting, downloads MNIST, or modifies experiment artifacts.

Run the setup and readable module-definition cells, choose your paths below, then open the controls. You can also run the explorer section at the end of the comparison notebook after its setup cells. **Do not rerun training to open the explorer.** On Colab, mount Drive to access your saved files; after a restart use the same source and comparison paths.

Views: accuracy and robustness curves; capacity, beta, and retrieval-step comparisons; confusion matrices and paired helped/harmed counts; clean/noisy examples with predictions, class attention and top three memories; training curves; shared training-only PCA and saved geometric measurements; selection time, RAM and vector storage. The direct CNN uses the same images. Example filters include digit, helped, harmed, wrong, and both wrong.

Uncertainty is sample SD across saved seeds, not a confidence interval. Single-seed confusion/example/geometry views are labeled. Attention mass is not classifier confidence. K-means centers have no source image: their previews show the nearest same-class training example, explicitly labeled as a proxy. PCA is only a 2D projection. Missing exports or query embeddings are shown as unavailable; frozen inference may run on cached embeddings when opening example/confusion views. All controls are descriptive exploration of test results, not validation tuning.''')

dependency = code('''import importlib.util
import subprocess
import sys
if any(importlib.util.find_spec(name) is None
       for name in ('ipywidgets', 'jupyterlab_widgets', 'widgetsnbextension')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'ipywidgets>=8,<9'], check=True)
''', 'explorer-dependencies')

module = code('%%writefile "{RUNTIME_DIR}/fixed_memory_explorer.py"\n' +
              (ROOT/'runtime/fixed_memory_explorer.py').read_text(encoding='utf8'), 'explorer-module')
paths = code('''# Existing notebook/session values are used only when you already set them.
# After restarting, replace None with the exact saved folder paths.
EXPLORER_SOURCE = globals().get('SOURCE_RUN', None)
EXPLORER_DATA = globals().get('SOURCE_DATA', None)
# Optional: completed beta/noise/step comparison directory. None = original run only.
EXPLORER_COMPARISON = globals().get('SWEEP_REPORT', {}).get('root', None)

# Colab users: mount Drive first if your files are stored there:
# from google.colab import drive
# drive.mount('/content/drive')
# EXPLORER_SOURCE = '/content/drive/MyDrive/HopfieldMemory/sources/<exact-run>'
# EXPLORER_DATA = '/content/drive/MyDrive/<cached-MNIST-parent>'
# EXPLORER_COMPARISON = '/content/drive/MyDrive/HopfieldMemory/comparisons/<exact-run>'
''', 'explorer-paths')
launch = code('''import sys
sys.modules.pop('fixed_memory_explorer', None)
from fixed_memory_explorer import MemoryExplorer, launch_explorer

if EXPLORER_SOURCE is None or EXPLORER_DATA is None:
    raise ValueError('Set EXPLORER_SOURCE and EXPLORER_DATA to your saved run and local MNIST directory, then rerun this cell. No training is needed.')
EXPLORER = MemoryExplorer(EXPLORER_SOURCE, EXPLORER_DATA,
                          comparison_run=EXPLORER_COMPARISON, device='cpu')
EXPLORER_UI = launch_explorer(EXPLORER)
# CPU is portable. Use the original compatible device/runtime if exact saved
# predictions differ. The explorer stops on a mismatch rather than replacing them.
''', 'explorer-launch')

extension = [intro, dependency, module, paths, launch]
# Keep all original code and displayed results byte-for-byte at the cell level.
comparison.cells = [c for c in comparison.cells if 'interactive-explorer' not in c.metadata.get('tags', [])]
comparison.cells.extend(deepcopy(extension))
comparison.metadata['interactive_explorer'] = dict(version=1, read_only=True, automatic_training=False)
nbf.validate(comparison)
COMPARISON.write_text(nbf.writes(comparison), encoding='utf8')

# Standalone entry point: setup and definitions only, with no expensive run cells.
setup = deepcopy(next(c for c in comparison.cells if 'sweep-setup' in c.metadata.get('tags', [])))
definitions = [deepcopy(c) for c in comparison.cells if any(t in c.metadata.get('tags', []) for t in ('reference-module', 'sweep-module'))]
standalone = nbf.v4.new_notebook(cells=[deepcopy(intro), setup, *definitions, *deepcopy(extension[1:])],
    metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
              'interactive_explorer': dict(version=1, read_only=True, automatic_training=False)})
nbf.validate(standalone)
(ROOT/'fixed_hopfield_explorer.ipynb').write_text(nbf.writes(standalone), encoding='utf8')
print('Updated comparison entry cells and fixed_hopfield_explorer.ipynb; saved results preserved.')
