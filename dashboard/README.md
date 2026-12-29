# Hopfield desktop research explorer

A native **Tkinter + Matplotlib** application. No Streamlit, browser, web server,
Node.js or Jupyter is needed. All notebooks and their helper files are unchanged.

The compact desktop layout follows the shared reconstruction UI on
`hopfield-trainable-experiment-12`: main controls across the top, memory-method
tabs, and a large white visualization area. **Advanced filters** opens the
optional sidebar for outcomes, sensitivity axes, and accuracy zoom. **Focus plot**
hides the controls and descriptive text; **Show controls** restores the same
selections. The existing frozen-memory readers and numerical results are reused.

From the repository root, install dependencies once:

```powershell
python -m pip install -r requirements.txt -r dashboard/requirements.txt
```

Start the desktop window:

```powershell
python -m dashboard.app
```

Alternatively, double-click `dashboard/start_dashboard.bat` on Windows. Tkinter
ships with the standard Windows Python installer. If it is missing, modify that
Python installation and enable Tcl/Tk support. `python -m tkinter` checks it.

## Load your results

The app automatically finds and opens a saved experiment and MNIST data when it
starts. No folder selection is needed for results under this project. It remembers
its last automatic selection. Otherwise it prioritizes completed research runs
over smoke tests, then seed count, training epochs and the run name. If only smoke
results exist, it opens them with a persistent **SMOKE TEST** window title.

It also detects completed comparisons linked to that exact source manifest.
No compatible files means a clear message; it never starts training or downloads.
**Experiment settings → Find automatically** repeats discovery if needed.

For an optional manual selection, click **Experiment settings** and Browse:

- **Source run:** the exact saved experiment folder containing `manifest.json`
  and its `seed_0/` and other seed folders. Not a notebook or ZIP file.
- **MNIST data directory:** the local parent of `MNIST/raw/`.
- **Comparison (optional):** a completed beta/noise/step comparison from that
  same source, containing its manifest and `per_seed.csv`.

Click **Load experiment**, select settings and a view, then **Update view**.
Changing filters does not change the current chart until Update view is pressed.
The previous/next buttons navigate the currently applied example filters.
The optional sidebar and visualization area have vertical scrollbars for smaller screens
and the full image/memory gallery.
Experiment settings collapse automatically after a successful load. Use
**Focus plot** to hide the filters and descriptions and give the chart
the full available width. **Show controls** restores them without losing settings.
Update and Previous/Next stay available in the compact top bar in either mode.

The chart toolbar provides pan, zoom, reset and image export.
Loading and frozen inference run in a background
worker; controls are disabled until the operation finishes.

## Views

- **Live query:** choose any local MNIST test image using **Digit**, **Sample #**,
  and Previous/Next, or click **Open image** for a local digit image. Uploads are
  converted to grayscale and fitted into 28×28 with a black letterbox. Use
  **Invert pixels** for dark digits on a light background. Set the true digit for
  uploads if known; otherwise correctness is shown as unknown.
  Choose Gaussian noise (pixel standard deviation from 0 to 1), salt & pepper
  (pixel replacement probability from 0 to 1), square occlusion (integer side
  length from 0 to 28 pixels), or None. **Preview noise** displays the actual
  pixels; **Query all banks** encodes that same reproducible noisy image and
  compares all four banks side by side. All bank capacities come from saved
  artifacts; beta and 1–3 reads can be explored without saved query caches.
  Each column shows its prediction and Correct/Wrong, classifier-head softmax
  confidence, most-attended memory, attention across the full bank, and nearest
  training-image preview of the returned vector. Confidence is not accuracy or
  a calibrated probability. Single-query correctness is not dataset accuracy.
  K-means thumbnails are center proxies; retrieved previews are not decoded
  reconstructions. Live queries use the existing frozen model and never train,
  change banks, save query caches, or modify the original result files.
  The workspace is split into two resizable halves: image/noise/read controls
  and the actual original/noisy input previews on the left, four result cards
  in a 2×2 grid on the right. The top home bar keeps navigation available. Use
  **Home** to return to stored memories. The results selector switches between
  most-attended memories, attention plots, and retrieved-vector image previews
  without rerunning inference or changing the query. Only the left controls
  scroll; the right cards fit the available canvas height.
  Compact Image and Noise cards keep the main controls at natural widths.
  The noise slider and amount entry stay synchronized; occlusion snaps to whole
  pixels. **More options** reveals memory capacity, beta, read count, model seed,
  noise seed, and inversion without clearing the selected values. The true-digit
  field appears only for uploads. Preview and Query actions stay pinned at the
  bottom of the left panel so scrolling does not hide them.
- **Stored memories:** the default view. Switch the K-means, Herding, K-Center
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
- **Overview:** accuracy, corruption curves, and paired per-seed improvement over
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
- **Computational cost:** main-capacity selection time, incremental peak RAM and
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

The application reuses the existing read-only experiment reader. It checks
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
