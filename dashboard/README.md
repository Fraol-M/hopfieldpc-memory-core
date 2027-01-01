# Hopfield desktop research explorer

A native **Tkinter + Matplotlib** application for offline CPU inference and saved experiments.

From the repository root, run

```powershell
python -m pip install -r requirements-local.txt
python -m dashboard.app
```

Tkinter ships with the standard Windows Python installer. For the older notebook
experiments, also install `requirements.txt` and `dashboard/requirements.txt`.

## Open a model

The app opens an installed model automatically. Use **Model** to switch datasets
or seeds. To install a server-trained ZIP, choose **Menu → Import model ZIP**.
The main tabs are **Live query**, **Memories**, **Accuracy**, **Recall**,
**Training** and **Build costs**. Narrow windows use a view selector.
Changing a tab or saved metric filter updates the chart immediately.

**Menu** also has options to save the current figure, show the Matplotlib tools
for pan and zoom, or focus on the chart. To select an older experiment manually,
choose **Menu → Open saved run**. Enter its source folder, the parent of
`MNIST/raw/`, and optionally a matching comparison directory. These runs use
**Update view** to apply filter changes. Additional views are available when
their original inputs are present.

## Three-layer models

Import a [Phase 1 ZIP](../notebooks/PHASE1.md) and select a model marked **3 layers**.
The dataset and seed stay fixed as you change the layer.

- **Live query** with **All layers** compares 12 predictions on the same image.
  Rows are layers and columns are memory builders. Each cell uses a separate read.
  Switch the display to see the top memory, attention weights or returned features.
  L1 and L5 maps average channels. L8 arranges the 64 features in a square.
- **Accuracy** compares the 12 paths to the direct CNN on one test condition.
  Select a single layer to see its noise curves. **Build costs** gives the server
  measurements for the current seed. Construction hardware differs across layers.
- **Memories** and **Recall** show one layer at a time. Every ZIP includes
  self-recall for that seed's 80 prototypes per bank. Install all three matching
  seeds for the same dataset to enable **Mean of 3 seeds**.
  To view an earlier 55,000-vector sweep, switch to its original single-layer model.

## Single-layer recall

**Recall** reads completed server summaries for the installed model. Extract the
recall results ZIP under `artifacts/recall_results_<date>/` or select the extracted
folder with **Menu → Open recall results**. The folder should contain paths like
`mnist/seed_0/full/summary.csv` and its adjacent `manifest.json`. Local runs
under `outputs/frozen_recall*/<dataset>/seed_<n>/full/` are also detected.

- Select **Original vectors** to compare reads 1–3. **Correct memory selected**
  counts how often the target row had the largest attention weight. **Vector
  error** is the mean relative L2 distance of the weighted output from its
  target, displayed as a percentage. Lower error means better reconstruction.
- Change **Embedding noise**, **Vectors per bank** and **Beta** to explore
  measured settings. Noise is applied once to the starting feature vector.
  Each output becomes the next query. The **Accuracy** tab covers the separate
  image classification experiment.
- **Prototype banks** shows all four methods. Each has its own set of 80 targets.
  This measures self-recall and cannot establish which method classifies best.
- **Results** switches between the selected model seed and the mean when all
  seeds from that training run have matching bundles, embedding checksums,
  recall protocol and measurements. Spread is the sample standard deviation.
  Missing or incompatible runs never trigger training or a recall sweep.

## Views

- **Live query:** start with a clean test image. Choose a class and sample,
  use the arrows to move through examples, or select **Open image**. Uploaded
  images are converted to grayscale and fitted into 28×28. Set a true label if
  known. **Use test images** returns to the local dataset.
  Changing image noise previews the actual CNN input. Select **Run query** to
  compare the direct CNN with all four banks on the same input. **Retrieval
  settings** includes beta, reads, noise seed and pixel inversion.
  Switch between **Top memories**, **Attention weights** and **Nearest images**
  without rerunning inference. Confidence refers to the classifier head on one
  image. K-means previews use a nearby training image for each centroid.
  Nearest images illustrate retrieved vectors and are not decoded outputs.
- **Memories** (Stored memories): Switch the K-means, Herding, K-Center
  Greedy and K-Medoids tabs to see each bank. At capacity 8, the all-digit gallery
  contains 80 memories, grouped by digit. Click any thumbnail to inspect its actual
  stored 64D vector and classifier prediction. Use the digit filter for a smaller
  gallery. This view works without query caches or exported accuracy tables.
- **Retrieval walkthrough:** choose an input condition and example, then switch
  method tabs while keeping the exact same image, noise and position. Read the
  chart from top to bottom: original/noisy input, attention across the complete
  bank, highest-weight memories, actual retrieved feature vector, nearest training
  image preview, and feature trajectory through retrieval steps. Previous/Next
  uses the same digit/outcome filter across methods. The outcome-filter method is
  independent of the displayed method tab so the selected input does not change.
- **Accuracy** (Overview): accuracy, corruption curves, and paired per-seed improvement over
  the Direct CNN. With clean input selected, the first available corruption
  family is plotted and named in the caption. Error bars show sample seed SD,
  not confidence intervals.
- **Example inspector:** clean/noisy images, five predictions, class attention,
  and the three highest-weight memories per method. Filter by digit and whether
  a selected method helped, harmed, remained wrong, or was wrong alongside the CNN.
- **Confusion matrices:** matching count scales and paired helped/harmed counts.
- **Training:** original loss and clean validation accuracy by epoch and seed.
- **Memory geometry:** shared training-only PCA with matching axes and available
  main-capacity per-class measurements. The PCA uses all class candidates; at most
  2,000 background points are displayed.
- **Build costs** (Computational cost): main-capacity selection time, incremental peak RAM and
  vector storage. Shared CNN training and feature extraction are excluded.
- **Sensitivity:** saved capacity, beta and retrieval-depth comparisons with the
  other settings fixed.

The seed control applies to examples, confusion matrices and geometry; aggregate
views use all saved seeds. Eight memories per digit means 80 vectors. Attention
is routing mass, not classifier confidence. K-means thumbnails are nearest
same-class training-image proxies, not reconstructions of centers. Other methods
show actual selected exemplars. Two-dimensional PCA does not prove 64D coverage.
The retrieved image preview is the nearest training image in raw feature distance,
searched across all digit classes after retrieval. It is not a decoded output and
its label can differ from the Hopfield prediction. Clean/noisy/retrieved heatmaps
show actual 64D features arranged in an 8×8 grid; those cells are not image pixels.

## Compatibility and saved artifacts

The older notebook workflow reuses the read-only experiment reader. It checks
source, checkpoint, dataset, bank, query and export identities and requires the
existing five-epoch/three-seed research protocol. Manually loading smoke fixtures
requires the checkbox; automatic discovery labels them clearly as execution checks.

It never trains, builds memories, downloads MNIST or writes into experiments.
Live query performs fresh frozen encoder/retrieval/head inference in memory;
the other query views continue to require their original saved inputs.
Missing or incompatible artifacts produce a message instead of replacement
results. Close the window to exit the application. Reload the experiment after
replacing any input files on disk.

Historical helper/reference code is restored to the local application cache from
matching notebook module text and the saved local Git commit. Windows line endings
are corrected only when the resulting bytes exactly match the recorded SHA256.
Every recorded source checksum remains checked; the notebooks and checkout are
never edited. This allows the existing December 10 smoke runs to open automatically.
No missing weights or memory banks are synthesized. Notebooks alone cannot restore
missing external checkpoints or banks.

Run download-free service and native UI tests:

```powershell
python -m pytest dashboard/tests -q
```

Tk UI tests need a graphical session; on Linux CI, run them under Xvfb.
