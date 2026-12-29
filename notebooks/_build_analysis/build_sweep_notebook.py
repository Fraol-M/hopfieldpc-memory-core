"""Update the user's completed notebook with a complete descriptive comparison."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import nbformat as nbf

HERE=Path(__file__).resolve().parent
RUNTIME=HERE.parent/'runtime'
TARGET=HERE.parent/'fixed_hopfield_prototype_comparison.ipynb'
if len(sys.argv)>1:
    SOURCE=Path(sys.argv[1]);original=json.loads(SOURCE.read_text(encoding='utf8'))
    original_sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
else:
    SOURCE=HERE.parent/'fixed_hopfield_retrieval_analysis.ipynb'
    archive=json.loads(SOURCE.read_text(encoding='utf8'))
    original=deepcopy(archive);original['cells']=archive['cells'][1:35]
    original_sha=archive['metadata']['fixed_hopfield_analysis']['original_notebook_sha256']
    original['metadata'].pop('fixed_hopfield_analysis',None)
if len(original['cells'])!=34:raise ValueError('Expected the preserved 34-cell original comparison')
notebook=deepcopy(original)
runtime={}
for cell in original['cells']:
    s=''.join(cell.get('source',[]))
    if s.startswith('%%writefile'):
        first,body=s.split('\n',1);runtime[first.split('/')[-1].strip('"')]=body
setup=''.join(original['cells'][2]['source'])+"\nfor _name in ('fixed_memory_sweep','fixed_memory_analysis','fixed_run_storage','stepwise_recovery'):\n    sys.modules.pop(_name, None)\n"
def md(s):return dict(nbf.v4.new_markdown_cell(s))
def code(s,tags=()):return dict(nbf.v4.new_code_cell(s,metadata={'tags':list(tags)}))

notebook['cells'].insert(0,md('''# Updated comparison: beta × Gaussian noise × retrieval steps

This file uses your uploaded **completed original notebook** as its base. All 34 original cells and their saved results are preserved below. Their displayed numbers are historical results, not results of the new comparison.

**To run the requested comparison, jump to “Beta, Gaussian Noise, and Multi-Step Retrieval: Full Comparison” near the bottom and run only that section's cells, in order. Do not use Runtime → Run all:** the original training and construction cells are still preserved above it.

The new section compares **all** beta values `[5,20,50,100]`, Gaussian noise strengths `[0.1,0.3,0.5,0.8]`, and retrieval depths `[1,2,3,4]` for all four methods. Clean inputs are also included as a control. It does not choose one best setting or discard combinations that perform poorly.

It reuses saved five-epoch CNNs and eight-per-digit banks for seeds 0, 1, and 2. A downloaded notebook alone does not contain those external files. If no saved run is available, the optional **Prepare a new source run** cell below can train new CNNs and construct the four banks once; it runs only when you set `CREATE_NEW_SOURCE = True`. Those are new models, not recovery of the old saved weights. All beta/noise/depth combinations then share the same frozen models and banks.'''))
extension=[md('''# Beta, Gaussian Noise, and Multi-Step Retrieval: Full Comparison

**Question:** How does each fixed-memory method perform at every requested noise strength, beta, and number of retrieval updates?

**Protocol:** K-Means, K-Medoids, Herding, and K-Center Greedy; the same frozen CNN/checkpoint/center within each seed; 8 memories per digit; seeds 0, 1, 2. Reuse the original saved run when available. If you explicitly prepare a fresh run below, it uses the same five-epoch training settings and all methods share those newly trained models. The beta grid remains the original `[5,20,50,100]`. At each Gaussian sigma in `[0.1,0.3,0.5,0.8]`, compare steps 1, 2, 3, and 4. The direct CNN sees exactly the same noisy images and is independent of beta/depth. Also evaluate clean inputs at sigma 0.

There are **256 noisy combinations** (4 methods × 4 betas × 4 depths × 4 noise strengths), each evaluated with all three seeds. Including clean controls gives 320 summary rows and 960 per-seed rows.

This is a **descriptive test-set comparison**, not validation tuning or a search that selects a winner. We report every combination. The earlier 0.5-percentage-point clean-loss preference is a reported flag only; it does not filter results. Three seeds provide descriptive uncertainty, not proof of a universal winner. This new section evaluates Gaussian noise only; the original salt-and-pepper/occlusion results remain above it.

**Multi-step definition:** retrieve the raw weighted memory mixture, use that as the next query, and repeat. At every step subtract the same frozen center and normalize only for attention scoring. All classes participate in retrieval. Labels enter only afterward for metrics. One step exactly reproduces the original readout. More steps are not assumed to improve accuracy or satisfy an energy-convergence guarantee.''')]
extension.append(code(setup,['sweep-setup']))
for filename,body in runtime.items():
    # Keep the historical reference cells intact. The server runtime may now
    # include newer features such as per-epoch checkpoint resume.
    extension.append(code('%%writefile "{RUNTIME_DIR}/'+filename+'"\n'+body,['reference-module',filename]))
for filename,tag in [('fixed_memory_sweep.py','sweep-module'),('fixed_memory_analysis.py','geometry-module'),
                     ('fixed_run_storage.py','storage-module'),('stepwise_recovery.py','recovery-module')]:
    extension.append(code('%%writefile "{RUNTIME_DIR}/'+filename+'"\n'+(RUNTIME/filename).read_text(encoding='utf8'),[tag,filename]))
extension.append(md('''## Persistent storage for a fresh Colab runtime

Run the readable module-definition cells above, then mount Google Drive below. They write ordinary `.py` modules with inspectable source; there is no encoded loader. Drive authorization happens in Colab, without copying credentials into this notebook.

The default storage root is `MyDrive/HopfieldMemory`. Saved frozen models/banks, query caches, comparison outputs, and recovery analyses live there. A restarted runtime can load them again without training. If you change the root, use that same root after reconnecting. `USE_GOOGLE_DRIVE = False` is an explicit local/session-only option.

Discovery checks the experiment configuration, original helper fingerprints, checkpoint checksums and shapes, frozen center, train/test IDs, bank labels and exemplar provenance. It groups identical copies by their verified artifact identity. It never selects the newest folder. Multiple different compatible sources require an explicit `SOURCE_RUN`. A local source is copied to a verified persistent snapshot; original files and reports are preserved.'''))
extension.append(code('''from fixed_run_storage import storage_layout, discover_verified_source, persist_source

USE_GOOGLE_DRIVE = True
if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')  # Default force_remount=False; handles an existing mount safely.
    STORAGE_ROOT = Path('/content/drive/MyDrive/HopfieldMemory')
else:
    STORAGE_ROOT = Path.cwd() / 'reports/HopfieldMemory_session_only'
STORAGE = storage_layout(STORAGE_ROOT)
print('Artifact storage:', STORAGE['root'])
''',['sweep-storage']))
extension.append(md('''## Check the calculations and locate your saved run

These checks use tiny known-answer vectors, not MNIST results. The cell first looks for a completed run from this notebook session, then the original saved run folder, then the same original run ID under the listed report locations. It never silently chooses another trained run. If it lists other completed runs, set `SOURCE_RUN` to the folder you intend to use and rerun this cell.

If the files are on Google Drive, mount Drive first (`from google.colab import drive; drive.mount('/content/drive')`), then set `SOURCE_RUN` to your run folder in Drive. You can also add its parent folder to `SEARCH_ROOTS`. Existing raw MNIST data is located separately. If the audit reports only missing MNIST data, point `SOURCE_DATA` to your cached dataset or download MNIST; no CNN training is required.

If the old runtime's files are gone and no backup exists, the displayed outputs in this notebook cannot recreate its trained weights or memory banks. Restore those external artifacts, or enable the optional **Prepare a new source run** cell below. That cell trains five epochs per seed and builds only the four required K=8 banks. It skips the old capacity ablation and old test sweeps. It is disabled by default.

Missing model checkpoints or banks must be restored from the original run. The code does not replace them with newly trained models. Existing compatible test embeddings are reused. A missing Gaussian condition, such as sigma 0.8, is encoded once with the **same saved frozen CNN**, original test IDs, and deterministic corruption seeds. New caches go into a separate comparison folder.'''))
extension.append(code('''from fixed_memory_sweep import (
    FixedMemorySweep, default_sweep_config, run_sweep_checks,
    discover_data_directory, audit_message, prepare_fresh_source
)
from IPython.display import display, Image, Markdown
import pandas as pd

for check in run_sweep_checks():
    print('PASS:', check)
from stepwise_recovery import run_recovery_checks
for check in run_recovery_checks():
    print('PASS:', check)

SOURCE_RUN = None  # Optional explicit choice if more than one compatible model set is found.
SOURCE_DATA = STORAGE['root'] / 'data'
EXPECTED_SOURCE_RUN = Path('/content/reports/fixed_prototype_comparison/full_v2_5ep/20261210_083523_e8515061')
SEARCH_ROOTS = [STORAGE['sources'], Path('/content/reports'), Path.cwd() / 'reports', Path('/content/drive/MyDrive/reports')]
active = globals().get('PREPARED_SOURCE_RUN') or getattr(globals().get('EXPERIMENT'), 'root', None)
if active is None and isinstance(globals().get('REPORT'), dict):
    active = REPORT.get('root')
if active is not None:
    SEARCH_ROOTS.append(Path(active))
SOURCE_RESOLUTION = discover_verified_source(SEARCH_ROOTS, explicit=SOURCE_RUN, expected_name=EXPECTED_SOURCE_RUN.name)
print(SOURCE_RESOLUTION['reason'])
for candidate in SOURCE_RESOLUTION['candidates']:
    print('VERIFIED' if candidate['compatible'] else 'REJECTED', candidate['path'], '; '.join(candidate['errors']))
if SOURCE_RESOLUTION['selected'] is not None:
    SOURCE_RUN = persist_source(SOURCE_RESOLUTION['selected'], STORAGE['root'])
else:
    SOURCE_RUN = Path(SOURCE_RUN) if SOURCE_RUN else EXPECTED_SOURCE_RUN
print('Using saved run:', SOURCE_RUN)
SWEEP_CONFIG = default_sweep_config()
# These lists compare every combination; there is no "best beta" selection.
print(SWEEP_CONFIG)
RESUME_COMPARISON = None  # Set to an interrupted comparison's printed output folder if needed.
SWEEP = FixedMemorySweep(SOURCE_RUN, SOURCE_DATA, SWEEP_CONFIG,
                        device='auto', resume=RESUME_COMPARISON, output_root=STORAGE['comparisons'])
AUDIT = SWEEP.audit()
print('Artifacts ready:', AUDIT['ready'])
print(audit_message(AUDIT))
''',['sweep-audit']))
extension.append(md('''## Optional: prepare a new source run if the old files are unavailable

**Use a backup when you have one:** set `SOURCE_RUN` above to its actual folder. If no backup exists, set `CREATE_NEW_SOURCE = True` in the next cell. It will train one clean CNN for each seed (0, 1, 2), for five epochs each, extract training embeddings, freeze the center, and construct K-Means, K-Medoids, Herding, and K-Center banks with 8 memories per digit. It uses the exact original training and selection functions. No noisy test results guide training or bank construction.

This creates **new** models and results. The old displayed outputs above remain historical. The source manifest explicitly records that this prepares only the models/banks needed by the new sweep; it does not claim completion of the old full benchmark. The sweep will reuse these banks for all betas, Gaussian levels, and steps 1–4.

If preparation is interrupted, copy the source folder printed immediately at startup into `RESUME_SOURCE_BUILD` and rerun. Completed checkpoints/banks are reused. Set `NEW_SOURCE_ROOT` to a mounted Drive folder if you want them saved persistently; the default `/content/reports/...` location belongs to the current session. Save the folder before that session ends.

If only raw MNIST files are missing, this cell downloads the dataset without training. If the saved source is already ready, it skips new training even when the flag is enabled.'''))
extension.append(code('''CREATE_NEW_SOURCE = False  # Set True ONLY if you need new models because the old saved run is unavailable.
NEW_SOURCE_ROOT = STORAGE['sources'] / 'fresh_sources'
RESUME_SOURCE_BUILD = None  # Or the printed folder of an interrupted NEW source build.

AUDIT = SWEEP.audit()
if AUDIT['ready']:
    print('Saved source is ready. New training was skipped.')
elif not AUDIT['missing_artifacts']:
    from fh_common import load_mnist
    print('Models and banks are present. Downloading only missing MNIST data to:', SOURCE_DATA)
    _downloaded = load_mnist(SOURCE_DATA)
    del _downloaded
    AUDIT = SWEEP.audit()
    print(audit_message(AUDIT))
elif CREATE_NEW_SOURCE:
    if any(candidate['compatible'] for candidate in SOURCE_RESOLUTION['candidates']):
        raise ValueError('Compatible saved sources exist. Set SOURCE_RUN explicitly before starting any new training.')
    if RESUME_COMPARISON is not None:
        raise ValueError('Set RESUME_COMPARISON = None before creating a new source; old sweep results cannot be mixed with new CNNs.')
    PREPARED_SOURCE_RUN = prepare_fresh_source(
        NEW_SOURCE_ROOT, SOURCE_DATA, enabled=True, resume_run=RESUME_SOURCE_BUILD)
    SOURCE_RUN = PREPARED_SOURCE_RUN
    SWEEP = FixedMemorySweep(SOURCE_RUN, SOURCE_DATA, SWEEP_CONFIG, device='auto',output_root=STORAGE['comparisons'])
    AUDIT = SWEEP.audit()
    print('Using newly trained frozen source:', SOURCE_RUN)
    print(audit_message(AUDIT))
else:
    print('No training started. Restore the saved source, or set CREATE_NEW_SOURCE = True in THIS cell and rerun it.')
    print(audit_message(AUDIT))
''',['sweep-prepare-source']))
extension.append(md('''## Run the complete comparison

Each method, beta, and depth receives the same cached query embeddings for a seed/noise pair. Gaussian corruption is generated once per condition with the original deterministic seed convention. Sigma 0 means clean pixels; it does not add noise.

The code checks checkpoint and bank hashes, source identities, original image IDs, finite outputs, and `(helped − harmed) / N = accuracy_Hopfield − accuracy_CNN`. It streams committed condition chunks for resume. Original checkpoint/bank files are read-only. No clean-accuracy filter or ranking is applied.'''))
extension.append(code('''# Recheck live files instead of relying on the previous cell's cached AUDIT value.
AUDIT = SWEEP.audit()
if not AUDIT['ready']:
    raise FileNotFoundError(audit_message(AUDIT))
SWEEP_REPORT = SWEEP.run()
SUMMARY = SWEEP_REPORT['summary']
print('Comparison saved to:', SWEEP_REPORT['root'])
print('Per-seed rows:', len(SWEEP_REPORT['per_seed']))
print('Summary rows:', len(SUMMARY))
print('Every requested combination is included. No setting was selected.')
''',['sweep-run']))
extension.append(md('''## 1. Direct CNN reference

This table contains one direct-CNN result per Gaussian strength, averaged over the same three seeds. Beta and retrieval depth do not change the direct CNN. Accuracy is in percent; SD is the **sample standard deviation across seeds**, not a confidence interval. The sigma-0 row is the clean reference.'''))
extension.append(code('''DIRECT = SWEEP_REPORT['direct'].copy()
DIRECT['accuracy_percent'] = 100 * DIRECT['mean']
DIRECT['sd_percentage_points'] = 100 * DIRECT['std']
display(DIRECT[['sigma','accuracy_percent','sd_percentage_points','count']].rename(columns={'count':'seed_count'}))
''',['sweep-direct-display']))
extension.append(md('''## 2. Compare beta values at each noise strength and depth

For each retrieval depth, the table shows **all four beta values for every method**. Each row is a Gaussian sigma; the first row is clean. Entries are **mean accuracy ± sample seed SD, in percent**.

Each figure has four panels for sigma 0.1, 0.3, 0.5, and 0.8. Colored lines compare methods across beta. The dashed black line is direct CNN accuracy on the same images. The 0–100% axis prevents small differences being visually exaggerated.'''))
extension.append(code('''DISPLAY = SUMMARY.copy()
DISPLAY['accuracy_mean_sd_percent'] = [
    f'{100*m:.2f} ± {100*s:.2f}' for m, s in zip(DISPLAY.accuracy_mean, DISPLAY.accuracy_sd)
]
for depth, figure in zip(SWEEP_CONFIG['steps'], SWEEP_REPORT['figures']):
    display(Markdown(f'### {depth} retrieval step(s): beta comparison'))
    part = DISPLAY[DISPLAY.steps.eq(depth)]
    display(part.pivot(index='sigma', columns=['method','beta'], values='accuracy_mean_sd_percent'))
    display(Image(filename=str(figure)))
''',['sweep-beta-display']))
extension.append(md('''## 3. Compare retrieval steps 1, 2, 3, and 4

Here the rows fix a noise strength, method, and beta; the four columns change only retrieval depth. This makes it possible to see whether repeating retrieval helps or hurts **that same method at that same beta and noise**. Every noisy combination is included, even when it performs worse.

The next table reports accuracy differences versus direct CNN in percentage points. Positive means Hopfield was more accurate; negative means it was less accurate. Do not confuse a percentage-point difference with a relative percentage improvement.'''))
extension.append(code('''NOISY = DISPLAY[DISPLAY.sigma.ne(0)]
display(NOISY.pivot(index=['sigma','method','beta'], columns='steps', values='accuracy_mean_sd_percent'))
GAPS = SUMMARY[SUMMARY.sigma.ne(0)].copy()
GAPS['accuracy_gap_vs_direct_pp'] = 100 * GAPS['delta_vs_direct_mean']
display(GAPS.pivot(index=['sigma','method','beta'], columns='steps', values='accuracy_gap_vs_direct_pp').round(3))
''',['sweep-step-display']))
extension.append(md('''## 4. Clean accuracy and corrected versus introduced errors

The clean table reports every beta/depth combination. `clean_loss_over_0_5pp` flags a mean clean loss greater than 0.5 percentage point compared with direct CNN. It is **a flag, not a filter**; flagged results remain visible.

The condition table reports helped, harmed, both-correct, and both-wrong counts. Mean counts over seeds can be fractional; integer counts for each seed are in `per_seed.csv`. A higher noisy accuracy can coexist with newly introduced errors. All metrics use the full, same test split for each seed.'''))
extension.append(code('''CLEAN = SUMMARY[SUMMARY.sigma.eq(0)].copy()
CLEAN['clean_delta_vs_direct_pp'] = 100 * CLEAN['clean_delta_vs_direct_mean']
display(CLEAN[['method','beta','steps','accuracy_mean','accuracy_sd',
    'clean_delta_vs_direct_pp','clean_loss_over_0_5pp','seed_count']])
display(SUMMARY[SUMMARY.sigma.ne(0)][['sigma','method','beta','steps',
    'helped_mean','harmed_mean','both_correct_mean','both_wrong_mean','evaluated_mean']])
''',['sweep-error-display']))
extension.append(md('''## 5. Save results and interpret them

The comparison folder contains `per_seed.csv`, `summary.csv`, `direct_cnn.csv`, four step-specific PNG figures, resumable condition chunks, newly needed query embeddings, and a manifest with source/input/output checksums. Save the folder somewhere persistent before the Colab runtime ends.

Answer from the tables: Does each method beat direct CNN at sigma 0.1, 0.3, 0.5, and 0.8? How much does beta change that result? At the **same beta**, does moving from one to two, three, or four steps improve accuracy? Do the same changes hurt clean accuracy? Report the pattern across all settings rather than choosing a single winning setting from these test results.

The original displayed outputs above are retained for historical context. This extension has no measured results until you run it with the original Colab artifacts.'''))
extension.append(code('''print('Saved comparison folder:', SWEEP_REPORT['root'])
print('Tables: per_seed.csv, summary.csv, direct_cnn.csv')
DOWNLOAD_COMPARISON_ZIP = False
if DOWNLOAD_COMPARISON_ZIP:
    import shutil
    archive = shutil.make_archive(str(SWEEP_REPORT['root']), 'zip', root_dir=SWEEP_REPORT['root'])
    print('Archive:', archive)
    try:
        from google.colab import files
        files.download(archive)
    except ImportError:
        print('Download the archive from your local file browser.')
''',['sweep-export']))
extension.append(md('''# Stepwise Feature-Recovery Investigation — Separate Read-Only Analysis

**Question:** For the same original test image, does each retrieval step move the noisy CNN embedding toward its own clean embedding, and does that movement help classification?

This section preserves every beta `[5,20,50,100]`, Gaussian sigma `[0,0.1,0.3,0.5,0.8]`, and step `[1,2,3,4]`. It reuses the selected verified frozen source for all four methods and all three seeds. There is no tuning, bank rebuilding, CNN update, or test-label routing. You can run this section after the setup/storage/source cells without rerunning the earlier accuracy-only sweep.

**Step 0** is the noisy CNN embedding. The target is the clean CNN embedding of the **same image ID**, from the same checkpoint. Steps 1–4 use the original centered-cosine scoring and raw-memory weighted output. All candidate settings remain visible.

**Pairing checks before retrieval:** verify dataset/split fingerprints, original query-cache checksums and corruption keys, exact image-ID order, and labels. Three deterministic image positions are encoded directly and compared with cached vectors to check actual image/vector alignment. Legacy caches are accepted only with their original provenance and successful probes. A mismatch stops the analysis; it does not silently replace vectors or weights.

**Distances:** raw Euclidean `||z_step − z_clean||`; raw cosine similarity; and cosine similarity after subtracting the frozen training center. Positive L2 recovery is `distance_noisy − distance_step`. Positive cosine recovery is `similarity_step − similarity_noisy`. Zero vectors use the original epsilon convention. A shorter distance is not assumed to produce a correct label.

The source snapshot, paired queries, condition chunks, per-image metrics, and figures are stored on Drive. Compatible committed chunks resume automatically from the same content-based analysis folder after a runtime restart. Different source weights, settings, code, software versions, or device produce a different identity rather than mixing results.'''))
extension.append(code('''from stepwise_recovery import StepwiseRecovery, run_recovery_checks

for check in run_recovery_checks():
    print('PASS:', check)
RECOVERY = StepwiseRecovery(SOURCE_RUN, SOURCE_DATA, STORAGE['root'], SWEEP_CONFIG, device='auto')
RECOVERY_REPORT = RECOVERY.run()
RECOVERY_SUMMARY = RECOVERY_REPORT['summary']
print('Persistent recovery results:', RECOVERY_REPORT['root'])
print('All three seeds, all betas, all Gaussian levels, and steps 0–4 are reported.')
''',['recovery-run']))
extension.append(md('''## Measured tables: representation recovery and classification

Each row reports a seed mean and **sample standard deviation across seeds**, with identical denominators. Raw-L2 and cosine measurements remain separate. `recovery_accuracy_correlation` describes association between per-image feature recovery and label improvement; it does not prove causation. Separate helped/harmed feature statistics reveal cases where distance improves yet a prediction becomes wrong, or the reverse.

The compressed `per_example` files include original test IDs, labels, predictions, and per-step recovery/attention metrics. Three fixed sample IDs additionally retain clean, noisy, and retrieved vectors. Complete clean/noisy embeddings live in the persistent paired-query cache, so the retrieval can be reproduced from the unchanged banks.'''))
extension.append(code('''display(RECOVERY_SUMMARY[['method','beta','sigma','steps','seed_count',
    'accuracy_mean','accuracy_sd','delta_vs_direct_mean','delta_vs_direct_sd',
    'distance_after_mean','distance_after_sd','distance_delta_mean',
    'raw_cosine_after_mean','raw_cosine_after_sd',
    'centered_cosine_after_mean','centered_cosine_after_sd',
    'distance_improved_percent_mean','recovery_accuracy_correlation_mean']])
display(RECOVERY_REPORT['per_seed'][['seed','method','beta','sigma','steps',
    'helped','harmed','fixed_vs_previous','harmed_vs_previous',
    'distance_delta_helped','distance_delta_harmed']])
''',['recovery-table']))
extension.append(md('''## Stepwise figures

The new figures show accuracy versus steps, improvement over direct CNN, Euclidean feature distance to the clean vector, normalized attention entropy, correct-class attention, and centered cosine similarity. **Each beta and noise level has its own panel**; they are not averaged away. Method colors are shared, and bands show sample seed SD. Step-0 attention is unavailable because the direct CNN does not perform memory retrieval.

The original figures above are unchanged. These new figures are exported only in the separate recovery output folder.'''))
extension.append(code('''for figure in RECOVERY_REPORT['figures']:
    display(Image(filename=str(figure)))
''',['recovery-figures']))
extension.append(md('''## K-Center: where are repeated retrieval errors introduced?

Inspect how accuracy, true-class attention, attention to stored vectors misclassified by the frozen head, and the true-class logit margin change together. `harmed_vs_previous` counts examples that were correct at the preceding step and wrong now. It separates damage introduced by steps 2–4 from damage introduced by the first retrieval.

Stored-vector classification quality and own-class distance percentiles compare K-Center with the other methods. Peripheral examples or weak memories are possible explanations only when the measured vectors/attention support them. A geometric covering objective is not a guarantee of accurate classification through this particular soft readout.'''))
extension.append(code('''display(RECOVERY_REPORT['memory_quality'])
display(RECOVERY_REPORT['memory_quality_summary'])
display(RECOVERY_SUMMARY[RECOVERY_SUMMARY.steps.gt(0)][[
    'method','beta','sigma','steps','accuracy_mean','accuracy_sd',
    'correct_class_attention_mean','correct_class_attention_sd',
    'normalized_attention_entropy_mean','normalized_attention_entropy_sd',
    'bad_memory_attention_mean','true_attention_margin_mean',
    'true_logit_margin_mean','harmed_vs_previous_mean','fixed_vs_previous_mean']])
display(Markdown('\\n\\n'.join(RECOVERY_REPORT['findings'])))
print('Findings and exported CSV/PNG files:', RECOVERY_REPORT['root'])
''',['recovery-findings']))
notebook['cells'].extend(extension)
notebook['metadata']['fixed_hopfield_sweep']=dict(version=1,original_notebook_sha256=original_sha,
    original_cells_preserved=34,selection_performed=False,betas=[5,20,50,100],gaussian_sigmas=[.1,.3,.5,.8],steps=[1,2,3,4],capacity=8,seeds=[0,1,2])
notebook['metadata']['stepwise_recovery']=dict(version=1,steps=[0,1,2,3,4],persistent_storage=True,
    verified_discovery=True,readable_python_modules=True,paired_image_probes=True,selection_performed=False)
nbf.validate(nbf.from_dict(notebook))
TARGET.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
assert notebook['cells'][1:35]==original['cells']
print('Updated',TARGET,'using supplied notebook; all original cells and outputs preserved.')

# Keep the interactive entry point when regenerating the comparison notebook.
import runpy
runpy.run_path(str(HERE/'build_explorer_notebook.py'), run_name='__main__')
runpy.run_path(str(HERE/'build_server_notebook.py'), run_name='__main__')
