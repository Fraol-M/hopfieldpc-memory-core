# Frozen-memory research explorer

Open `fixed_hopfield_explorer.ipynb` in Jupyter or Colab. It compares K-means,
Herding, K-Center Greedy, and K-Medoids against the Direct CNN. There is also an
explorer section at the end of `fixed_hopfield_prototype_comparison.ipynb` for an
existing training session.

1. Run the setup and module-definition cells. Setup installs `ipywidgets` and its
   Jupyter components if needed.
2. In Colab, mount Drive if that is where you saved the experiment.
3. Set `EXPLORER_SOURCE` to the exact saved source run, and `EXPLORER_DATA` to the
   local parent of `MNIST/raw/`. Optionally set `EXPLORER_COMPARISON` to a completed
   beta/noise/step comparison folder. Do not use a ZIP or notebook path here.
4. Run the launch cell, choose a view, and press **Update view**.

Use **Examples** to inspect the clean and evaluated image, true digit, Direct CNN
prediction, all four retrieval predictions, class attention, and top three
memories. Filter by digit and whether a chosen method helped or harmed the CNN,
or still predicted the wrong digit. **Match index** starts at zero within the
filtered examples; the display reports how many matches exist.

| View | What it shows |
| --- | --- |
| Overview | Accuracy versus corruption strength, all saved seeds, sample SD, paired per-seed results |
| Confusions | Five confusion matrices at one seed and condition, shared count scale, helped/harmed counts |
| Examples | Paired images, predictions, final-step attention, top memories |
| Training | Training loss and clean validation accuracy for each seed |
| Geometry | One training-only PCA basis shared by all methods, same axes; saved main-capacity class quality if available |
| Cost | Main-capacity selection time, incremental peak RAM, vector storage; individual seed measurements |
| Capacity / Beta / Steps | Saved comparisons with other controls fixed; all saved seeds |

The seed control applies to Examples, Confusions, and Geometry. Other views
include all saved seeds. Capacity means memories **per digit**, so capacity 8
stores 80 vectors. Beta is the retrieval inverse temperature. A retrieval step
reuses the same frozen memory bank and center. Attention is routing mass, not a
class probability from the CNN head. Labels are used only for analysis/filtering
after prediction.

K-means stores synthetic vectors. Its image thumbnails are the nearest same-class
training examples in raw embedding distance, clearly labeled **center proxies**;
they are not reconstructions of the centers. The other methods show their actual
selected training examples. Two-dimensional PCA does not prove coverage in the
full embedding space. SD across seeds is descriptive, not a confidence interval.

The explorer verifies source, checkpoint, dataset, memory and query identities,
and checks exported table hashes. It uses cached query embeddings and may perform
frozen classifier/retrieval inference for Examples and Confusions. It writes no
experiment artifacts, trains no CNN, and constructs no memory banks. An unrun
setting or missing query cache is reported as unavailable. Create those query
caches using the existing comparison workflow first. No new results are silently
substituted for saved ones. A CPU/device mismatch with saved predictions stops
the view; use the original compatible runtime.

After a Colab restart, restore the same saved folders and rerun only this
standalone explorer. The notebook itself does not contain the trained weights,
MNIST data, or external result files. Source-only runs can still show training,
geometry and bank construction measurements; aggregate accuracy curves require
the original report exports or the optional completed comparison.

To rebuild the embedded helper after editing its readable Python source:

```powershell
python notebooks/_build_analysis/build_explorer_notebook.py
```

Download-free correctness tests (synthetic artifacts, not benchmark evidence):

```powershell
python -m pytest notebooks/tests/test_fixed_memory_explorer.py -q
```
