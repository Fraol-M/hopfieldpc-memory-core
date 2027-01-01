"""Matplotlib figures for the native Tk window; no browser or pyplot state."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from dashboard.service import ALL_METHODS, METHODS, COLORS, NAMES, aggregate_accuracy
from dashboard.layer_charts import grid_query, feature_map, layer_accuracy, layer_costs


def polish(fig):
    """Shared presentation only; preserve every plotted value and axis limit."""
    fig.set_facecolor('#ffffff')
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(11)
        fig._suptitle.set_color('#344054')
    for ax in fig.axes:
        ax.set_facecolor('#ffffff')
        ax.tick_params(labelsize=9, colors='#667085')
        if ax.title.get_color() in ('black', 'k', '#000000'): ax.title.set_color('#344054')
        ax.title.set_fontsize(10)
        ax.xaxis.label.set_color('#667085')
        ax.yaxis.label.set_color('#667085')
        for side in ('top', 'right'): ax.spines[side].set_visible(False)
        for side in ('bottom', 'left'): ax.spines[side].set_color('#d0d5dd')
    return fig


def figure(title, columns=1, height=4.8):
    fig = Figure(figsize=(12, height), layout='constrained')
    axes = fig.subplots(1, columns, squeeze=False)[0]
    fig.suptitle(title, fontsize=12)
    return fig, axes


def query_preview(preview):
    fig, axes = figure('Live image preview', 2, height=4.6)
    for ax, title, pixels in zip(axes, ['Original input', 'Noisy input sent to the CNN'],
                                 [preview['clean'], preview['noisy']]):
        ax.imshow(pixels.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(title); ax.axis('off')
    truth = preview.get('label_name') or ('unknown' if preview['label'] is None else str(preview['label']))
    fig.suptitle(f'{preview["source_name"]} · label {truth} · {preview["kind"]} {preview["level"]:g}\n'
                 'Preview only — press Query all banks to run frozen inference.', fontsize=11)
    return fig


def live_query(result, mode='Retrieved memories'):
    """Keep each prediction separate from its memory image and attention weight."""
    if mode not in ('Retrieved memories', 'Attention', 'Output previews', 'Feature maps'):
        raise ValueError('Unknown live result mode')
    if 'layers' in result:
        return grid_query(result, mode)
    fig = Figure(figsize=(7.2, 5.4))
    for i, method in enumerate(METHODS):
        detail = result['methods'][method]
        left, bottom = .02 + .49*(i % 2), .515 - .50*(i // 2)
        width, height = .47, .47
        fig.add_artist(FancyBboxPatch((left, bottom), width, height, transform=fig.transFigure,
                       boxstyle='round,pad=0,rounding_size=0.016', facecolor='#fafbfe',
                       edgecolor='#e4e9f2', linewidth=.9, zorder=-1))

        def label(x, y, text, *, color='#17233c', size=10, **kwargs):
            fig.text(left+x*width, bottom+y*height, text, va='center', color=color,
                     fontsize=size, **kwargs)

        if detail['correct'] is None:
            verdict, color, fill = 'Unlabeled', '#546279', '#eaeef5'
        elif detail['correct']:
            verdict, color, fill = 'Correct', '#087155', '#dcf6ec'
        else:
            verdict, color, fill = 'Wrong', '#b33637', '#ffebeb'
        label(.05, .89, NAMES[method], weight='bold')
        label(.95, .89, verdict, ha='right', color=color, size=8, weight='bold',
              bbox=dict(boxstyle='round,pad=.38', facecolor=fill, edgecolor='none'))
        prediction = detail.get('prediction_name', detail['prediction'])
        label(.5, .21, f'Predicts {prediction}', weight='bold', ha='center', size=11)
        if mode == 'Feature maps':
            ax = fig.add_axes([left+.09*width, bottom+.31*height, .82*width, .46*height])
            ax.imshow(feature_map(detail['retrieved_vector'], detail['layer']), cmap='viridis', interpolation='nearest')
            ax.axis('off')
            caption = f'{detail["layer"]} features'
        elif mode == 'Attention':
            ax = fig.add_axes([left+.15*width, bottom+.40*height, .78*width, .36*height])
            colors = [COLORS[method] if j == detail['top_index'] else '#b9c5d9' for j in range(len(detail['weights']))]
            ax.bar(range(len(detail['weights'])), detail['weights'], color=colors, width=1)
            ax.set(ylim=(0, 1), yticks=[0, 1], yticklabels=['0', '1'], xmargin=0)
            caption = f'Top memory #{detail["top_index"]}'
        else:
            ax = fig.add_axes([left+.09*width, bottom+.31*height, .82*width, .46*height])
            if mode == 'Output previews':
                pixels = detail['output_preview']
                caption = f'Nearest: {detail.get("output_preview_label_name",detail["output_preview_label"])}'
            else:
                pixels = detail['top_image']
                caption = f'{detail["top_weight"]:.1%} attention'
            ax.imshow(pixels.squeeze(), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.axis('off')
        label(.5, .09, f'{detail["confidence"]:.1%} confidence   ·   {caption}',
              size=8, ha='center', color='#576782')
    return fig


def _percent(value):
    return '<0.01%' if 0 < value < .00005 else f'{value:.2%}'


def recall(summary):
    """Two distinct endpoints of the same three reads, with measured seed spread."""
    meta = summary.attrs
    multiple = len(meta['seeds']) > 1
    scope = f"mean of {len(meta['seeds'])} seeds" if multiple else f"seed {meta['seeds'][0]}"
    cue = f"noise {meta['noise']:g}" if meta['noise'] else 'exact cue'
    bank = 'per prototype bank' if meta['prototypes'] else 'original vectors'
    fig = Figure(figsize=(12, 4.45))
    fig.text(.03, .93, f"{meta['dataset']}   /   {meta['size']:,} {bank}   /   {cue}   /   β {meta['beta']:g}   /   {scope}",
             color='#52647f', fontsize=10)
    for i, (metric, title, description, color) in enumerate([
        ('selection', 'Correct memory selected', 'How often the target received the most attention', '#5446de'),
        ('error', 'Vector error', 'Distance from the target as a share of its length. Lower is better.', '#10857f'),
    ]):
        left = .03 + .495*i
        fig.text(left, .82, title, weight='bold', fontsize=14, color='#17233c')
        fig.text(left, .76, description, fontsize=9, color='#596982')
        if meta['prototypes']:
            ax = fig.add_axes([left+.12, .14, .325, .55])
            values = summary.pivot(index='bank', columns='read', values=metric).loc[list(METHODS)].to_numpy()
            deviations = summary.pivot(index='bank', columns='read', values=metric+'_sd').loc[list(METHODS)].to_numpy()
            for row in range(len(METHODS)):
                for col, value in enumerate(values[row]):
                    ax.add_patch(FancyBboxPatch((col-.48, row-.46), .96, .92,
                        boxstyle='round,pad=0,rounding_size=.05', linewidth=0,
                        facecolor=color, alpha=.04+.17*min(1., value)))
                    ax.text(col, row-(.13 if multiple else 0), _percent(value), weight='bold',
                            color='#182742', ha='center', va='center', fontsize=10)
                    if multiple:
                        ax.text(col, row+.19, '± '+_percent(deviations[row, col]), fontsize=8,
                                color='#53627d', ha='center', va='center')
            ax.set(xlim=(-.5, 2.5), ylim=(3.5, -.5), yticks=range(4), yticklabels=[NAMES[m] for m in METHODS])
            for spine in ax.spines.values(): spine.set_visible(False)
        else:
            ax = fig.add_axes([left+.055, .14, .38, .54])
            values = summary[metric].to_numpy()
            deviations = summary[metric+'_sd'].fillna(0.).to_numpy()
            peak = max(values+deviations)
            limit = 1. if metric == 'selection' else max(peak, .0001)
            ax.set_ylim(0, limit*1.16)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e8edf5')
            ax.bar(range(3), values, width=.5, color=color, yerr=deviations if multiple else None,
                   error_kw=dict(ecolor='#273650', elinewidth=1.3, capsize=5))
            for j, value in enumerate(values):
                ax.text(j, value+deviations[j]+.045*limit, _percent(value), fontsize=11,
                        ha='center', color='#17233c', weight='bold')
            if metric == 'selection': ax.set_yticks(np.linspace(0, 1, 5))
            ax.yaxis.set_major_formatter(lambda y, pos: f'{100*y:.3g}%')
            ax.spines['left'].set_visible(False)
        ax.set_xticks(range(3), ['Read 1', 'Read 2', 'Read 3'])
        ax.tick_params(length=0, pad=8)
    if multiple:
        meaning = '± indicates' if meta['prototypes'] else 'Error bars show'
        fig.text(.03, .025, f'{meaning} the sample standard deviation across model seeds.', fontsize=9, color='#596982')
    return fig


def accuracy(rows, axis='level', zoom=False):
    stats = aggregate_accuracy(rows, axis)
    family = {'gaussian': 'Gaussian noise', 'salt_pepper': 'Salt & pepper', 'occlusion': 'Occlusion'}
    title = family.get(rows.attrs.get('family'), 'Test accuracy')
    if rows.seed.nunique() > 1: title += '  ·  mean and standard deviation across seeds'
    fig, (ax,) = figure(title)
    for method in ALL_METHODS:
        values = stats[stats.method.eq(method)].sort_values(axis)
        if not values.empty:
            ax.errorbar(values[axis], values['mean']*100, yerr=values['std']*100,
                label=NAMES[method], color=COLORS[method], marker='o',
                linestyle='--' if method == 'direct' else '-', capsize=3)
    strength = {'gaussian': 'Noise standard deviation', 'salt_pepper': 'Pixel replacement probability',
                'occlusion': 'Square side length (pixels)'}.get(rows.attrs.get('family'), 'Corruption strength')
    labels = dict(level=strength, k='Memories per class', beta='Beta', steps='Retrieval steps')
    low = max(0., float(((stats['mean']-stats['std'])*100).min())-1)
    high = min(100., float(((stats['mean']+stats['std'])*100).max())+1)
    ax.set(xlabel=labels[axis], ylabel='Accuracy (%)' + (' · zoomed axis' if zoom else ''), ylim=(low, high) if zoom else (0, 100))
    ax.grid(alpha=.2); ax.legend(fontsize=9)
    return fig


def confusion(matrices):
    maximum = max(int(matrix.max()) for matrix in matrices.values())
    fig, axes = figure('Confusion matrices · same examples and color scale', 5)
    for ax, method in zip(axes, ALL_METHODS):
        matrix = matrices[method]
        image = ax.imshow(matrix, vmin=0, vmax=maximum, cmap='Blues')
        ax.set(title=f'{NAMES[method]}\n{np.trace(matrix)/matrix.sum():.2%}', xlabel='Predicted', ylabel='True', xticks=range(10), yticks=range(10))
        ax.tick_params(labelsize=8)
    fig.colorbar(image, ax=list(axes), label='Count', shrink=.65)
    return fig


def example(sample):
    fig = Figure(figsize=(12, 11), layout='constrained')
    grid = fig.add_gridspec(5, 4)
    for column, (name, pixels) in enumerate([('Clean', sample['clean']), ('Evaluated input', sample['noisy'])]):
        ax = fig.add_subplot(grid[0, column]); ax.imshow(pixels.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(name); ax.axis('off')
    text = fig.add_subplot(grid[0, 2:]); text.axis('off')
    text.text(.05, .8, f'True digit: {sample["label"]}\nCNN prediction: {sample["direct"]}\nTest ID: {sample["source_id"]}', va='top', fontsize=14)
    for column, method in enumerate(METHODS):
        detail = sample['methods'][method]
        ax = fig.add_subplot(grid[1, column]); ax.bar(range(10), detail['class_attention'], color=COLORS[method])
        ax.set(title=f'{NAMES[method]}: predicts {detail["prediction"]}', ylim=(0, 1), xticks=range(10), xlabel='Memory class', ylabel='Attention mass')
        ax.tick_params(labelsize=8)
        for row, memory in enumerate(detail['memories']):
            ax = fig.add_subplot(grid[row+2, column]); ax.imshow(memory['image'].squeeze(), cmap='gray', vmin=0, vmax=1)
            label = 'Center proxy (not the center)' if memory['proxy'] else 'Selected training exemplar'
            ax.set_title(f'{label}\nDigit {memory["label"]} · train ID {memory["source_id"]} · weight {memory["weight"]:.3f}', fontsize=9); ax.axis('off')
    fig.suptitle(sample['setting']+'\nFinal-step attention is routing mass, not classifier confidence.', fontsize=12)
    return fig


def training(history):
    fig, axes = figure('CNN training', 2)
    for seed, values in history.groupby('seed'):
        axes[0].plot(values.epoch, values.direct_loss, 'o-', label=f'Seed {seed}')
        axes[1].plot(values.epoch, values.clean_val_accuracy*100, 'o-', label=f'Seed {seed}')
    axes[0].set(xlabel='Epoch', ylabel='Cross entropy', title='Training loss')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy (%)', title='Clean validation accuracy', ylim=(0, 100))
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    return fig


def geometry(pca):
    fig, axes = figure(f'Shared training-only PCA · {pca["explained_variance_ratio"].sum():.1%} variance shown', 4)
    background = pca['background']
    sample = background[np.linspace(0, len(background)-1, min(2000, len(background)), dtype=int)]
    for i, (ax, method) in enumerate(zip(axes, METHODS)):
        ax.scatter(*sample.T, color='#cbd5e1', s=3, rasterized=True)
        ax.scatter(*pca['representatives'][i].T, color=COLORS[method], s=65, marker='X' if method=='kmeans' else 'o', edgecolors='#111827')
        ax.set(title=NAMES[method], xlabel='PC1', ylabel='PC2', xlim=pca['limits'][:, 0], ylim=pca['limits'][:, 1])
    return fig


def costs(frame):
    metrics = [('construction_seconds', 'Selection time (s)', 1), ('incremental_peak_rss_bytes', 'Incremental peak RAM (MiB)', 2**20), ('prototype_vector_bytes', 'Vector storage (KiB)', 2**10)]
    fig, axes = figure('Memory bank construction', 3)
    for ax, (metric, label, scale) in zip(axes, metrics):
        for i, method in enumerate(METHODS):
            values = frame[frame.method.eq(method)][metric]/scale
            ax.bar(i, values.mean(), color=COLORS[method]); ax.scatter(np.full(len(values), i), values, color='#111827', s=20, zorder=3)
        ax.set(ylabel=label, xticks=range(4), xticklabels=[NAMES[m] for m in METHODS]); ax.tick_params(axis='x', labelrotation=25, labelsize=8)
    return fig


def memory_gallery(bank, digit=None):
    labels = bank['labels']
    digits = list(range(10)) if digit is None else [digit]
    columns = min(8, bank['k'])
    per_digit_rows = int(np.ceil(bank['k']/columns))
    rows = len(digits)*per_digit_rows
    fig = Figure(figsize=(12, max(3, rows*1.3)), layout='constrained')
    axes = fig.subplots(rows, columns, squeeze=False)
    fig.memory_axes = {}
    for ax in axes.flat: ax.axis('off')
    for group, label in enumerate(digits):
        for rank, i in enumerate(np.flatnonzero(labels==label)):
            ax = axes[group*per_digit_rows+rank//columns, rank%columns]
            ax.imshow(bank['images'][i].squeeze(), cmap='gray', vmin=0, vmax=1)
            ax.set_title(f'#{i}', fontsize=8, color='#667085', pad=3)
            if rank == 0:
                ax.text(-.12, .5, bank.get('class_names',[f'Digit {i}' for i in range(10)])[label], transform=ax.transAxes,
                        rotation=90, ha='right', va='center', fontsize=9, color='#344054')
            fig.memory_axes[ax] = int(i)
    # Provenance, synthetic-center notes, and click guidance live in the caption;
    # source IDs and full vector details remain available in the inspector.
    return fig


def memory_detail(bank, index):
    label = bank.get('class_names',[str(i) for i in range(10)])[int(bank['labels'][index])]
    fig, axes = figure(f'{NAMES[bank["method"]]} · memory #{index} · {label}', 2)
    axes[0].imshow(bank['images'][index].squeeze(), cmap='gray', vmin=0, vmax=1)
    axes[0].set_title('Center image preview' if bank['proxy'] else 'Actual selected training image')
    axes[0].set_xlabel(f'Training ID {bank["preview_source_ids"][index]}'); axes[0].set_xticks([]); axes[0].set_yticks([])
    layer = bank.get('layer', 'L8')
    vector = bank['values'][index]
    if layer == 'L8':
        image = axes[1].imshow(vector.reshape(8, 8), cmap='coolwarm')
        axes[1].set(title='Actual stored 64D vector (8×8 layout)', xlabel='Feature layout, not image pixels')
    else:
        from benchmarks.placements import SHAPES
        count, h, w = SHAPES[layer]
        tiles = vector.reshape(count//8, 8, h, w).transpose(0,2,1,3).reshape(-1,8*w)
        image = axes[1].imshow(tiles, cmap='viridis', interpolation='nearest')
        axes[1].set(title=f'{layer} · {count} stored feature maps', xlabel=f'{h} × {w} per channel · {len(vector):,} values')
    fig.colorbar(image, ax=axes[1], label='Raw feature value')
    return fig


def retrieval_walkthrough(detail):
    sample, bank = detail['sample'], detail['bank']
    fig = Figure(figsize=(12, 12), layout='constrained')
    grid = fig.add_gridspec(5, 4)
    inputs = [('1. Original image', sample['clean']), ('2. Noisy input to CNN', sample['noisy'])]
    for col, (title, image) in enumerate(inputs):
        ax = fig.add_subplot(grid[0, col]); ax.imshow(image.squeeze(), cmap='gray', vmin=0, vmax=1)
        ax.set_title(title); ax.axis('off')
    ax = fig.add_subplot(grid[0, 2:]); ax.axis('off')
    ax.text(0, .9, f'Truth: {sample["label"]}\nCNN: {sample["direct"]}\nHopfield + head: {detail["prediction"]}\nTest ID: {sample["source_id"]}\nPreview ID: {detail["preview_source_id"]}\nPreview digit: {detail["preview_label"]}', va='top', fontsize=12)
    vectors = [detail['clean_vector'], detail['noisy_vector'], detail['retrieved_vector']]
    lo, hi = min(v.min() for v in vectors), max(v.max() for v in vectors)
    vector_axes = []
    for col, (name, vector) in enumerate(zip(['Clean 64D features', 'Noisy 64D query', '4. Actual retrieved 64D vector'], vectors)):
        ax = fig.add_subplot(grid[3, col]); image = ax.imshow(vector.reshape(8, 8), cmap='coolwarm', vmin=lo, vmax=hi)
        ax.set_title(name, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        vector_axes.append(ax)
    fig.colorbar(image, ax=vector_axes, shrink=.7, label='Raw feature value')
    ax = fig.add_subplot(grid[3, 3]); ax.imshow(detail['preview_image'].squeeze(), cmap='gray', vmin=0, vmax=1)
    ax.set_title('5. Retrieved-vector image preview\nNearest training image, not reconstruction', fontsize=9); ax.axis('off')
    ax = fig.add_subplot(grid[1, :])
    ax.bar(range(len(detail['weights'])), detail['weights'], color=[COLORS[bank['method']]]*len(detail['weights']))
    ax.set(title='3. Attention over every stored memory (all digit classes compete)', xlabel='Stored memory index', ylabel='Attention weight', ylim=(0, 1))
    ranked = np.argsort(-detail['weights'], kind='stable')[:4]
    for col, i in enumerate(ranked):
        ax = fig.add_subplot(grid[2, col]); ax.imshow(bank['images'][i].squeeze(), cmap='gray', vmin=0, vmax=1)
        kind = 'center preview' if bank['proxy'] else 'stored exemplar'
        ax.set_title(f'#{i}, digit {bank["labels"][i]} · {kind}\nweight {detail["weights"][i]:.3f}', fontsize=10); ax.axis('off')
    ax = fig.add_subplot(grid[4, :])
    ax.plot(range(len(detail['states'])), detail['states'], alpha=.4, linewidth=.7)
    ax.set(title='Exact feature trajectory through retrieval updates', xlabel='Step (0 = noisy query)', ylabel='Raw feature value')
    fig.suptitle(f'{NAMES[detail["method"]]} · {sample["setting"]}\nRetrieved state = attention-weighted memory features.\n8×8 layouts are features, not pixels. Image previews are not reconstructions.', fontsize=11)
    return fig
