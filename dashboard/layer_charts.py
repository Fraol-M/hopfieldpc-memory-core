"""Paired views. Every cell is from one placement with one independent read path."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

from benchmarks.placements import LAYER_NAMES, SHAPES
from dashboard.service import METHODS, NAMES, COLORS


def feature_map(vector, layer):
    if layer == 'L8':
        return vector.reshape(8, 8)
    return vector.reshape(SHAPES[layer]).mean(0)


def grid_query(result, mode):
    fig = Figure(figsize=(8, 5.7), facecolor='white')
    for c, method in enumerate(METHODS):
        left, width = .119+c*.219, .206
        mid = left + width/2
        fig.text(mid, .956, NAMES[method], ha='center', fontsize=9.2, color='#344054', weight='bold')
        for r, (layer, name) in enumerate(LAYER_NAMES.items()):
            bottom = .028 + (2-r)*.307
            title, code = name.split(' · ')
            if c == 0:
                fig.text(.057, bottom+.155, title, ha='center', fontsize=9, weight='bold', color='#253553')
                fig.text(.057, bottom+.109, code, ha='center', fontsize=8.5, color='#637492')
            detail = result['layers'][layer]['methods'][method]
            correct = detail['correct']
            fg, bg, status = {True: ('#087155', '#ecfaf5', 'Correct'),
                              False: ('#a8323a', '#fff2f1', 'Wrong'),
                              None: ('#42556f', '#f0f4fa', 'Unlabeled')}[correct]
            fig.add_artist(FancyBboxPatch((left,bottom), width, .285, transform=fig.transFigure,
                           boxstyle='round,pad=0,rounding_size=.012', facecolor=bg,
                           edgecolor='none', zorder=-1))
            ax = fig.add_axes([left+.013, bottom+.116, width-.026, .152])
            if mode == 'Attention':
                colors = ['#bfc9d8'] * len(detail['weights'])
                colors[detail['top_index']] = COLORS[method]
                ax.bar(range(len(colors)), detail['weights'], width=1, color=colors)
                ax.set(ylim=(0, max(.01,detail['top_weight'])*1.05), xmargin=0)
            elif mode == 'Feature maps':
                ax.imshow(feature_map(detail['retrieved_vector'], layer), cmap='viridis', interpolation='nearest')
            else:
                ax.imshow(detail['top_image'].squeeze(), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
            ax.axis('off')
            fig.text(mid,bottom+.07,detail['prediction_name'], ha='center', color=fg,
                     fontsize=9.5,weight='bold')
            value = detail['top_weight'] if mode == 'Attention' else detail['confidence']
            fig.text(mid,bottom+.024,f'{status}  {value:.1%}', ha='center', color=fg, fontsize=8.2)
    return fig


def layer_accuracy(rows, direct):
    data = rows[rows.method.isin(METHODS)].pivot(index='layer', columns='method', values='accuracy')
    data = data.loc[list(LAYER_NAMES), list(METHODS)]
    fig = Figure(figsize=(11.5, 4.4))
    fig.text(.03, .92, 'Test accuracy by memory placement', color='#17233c', weight='bold', fontsize=14)
    fig.text(.03, .85, f'Difference from the direct CNN ({direct:.2%}) in percentage points',
             color='#52647f', fontsize=10)
    for col, m in enumerate(METHODS):
        x = .18 + col*.20
        fig.text(x+.095,.738,NAMES[m],ha='center',color='#344054',weight='bold')
        for row, (layer, label) in enumerate(LAYER_NAMES.items()):
            y = .075+(2-row)*.21
            if not col:
                fig.text(.03,y+.083,label,weight='bold', color='#344054')
            accuracy = data.loc[layer,m]
            gain = 100*(accuracy-direct)
            fg, bg = ('#07705b','#e6f7f2') if gain>0 else (
                ('#ad3942','#fff0ed') if gain<0 else ('#42526b','#eff3fa'))
            fig.add_artist(FancyBboxPatch((x,y),.19,.19,transform=fig.transFigure,
                           boxstyle='round,pad=0,rounding_size=.012',facecolor=bg,edgecolor='none',zorder=-1))
            fig.text(x+.095,y+.107,f'{accuracy:.2%}', ha='center', color='#182941',weight='bold',fontsize=13)
            fig.text(x+.095,y+.042,f'{gain:+.2f} pp',ha='center', color=fg, fontsize=10)
    return fig


def layer_costs(rows):
    rows = rows.assign(relative_latency=rows.latency_ms / rows.direct_ms)
    fig = Figure(figsize=(12, 5.8), layout='constrained')
    layers = [layer for layer in LAYER_NAMES if layer in rows.layer.values]
    metrics = [('construction_seconds', 'Build (s)', 1), ('prototype_vector_bytes', 'Stored vectors (KiB)', 1024),
               ('incremental_peak_rss_bytes','Extra CPU RAM (MiB)', 1024**2),
               ('gpu_peak_extra_bytes','Extra GPU RAM (MiB)', 1024**2),
               ('latency_ms','Single image (ms)', 1),
               ('relative_latency', f'Time vs CNN (×) · CNN {rows.direct_ms.iloc[0]:.3g} ms', 1)]
    for ax, (metric, label, divisor) in zip(fig.subplots(2,3).flat, metrics):
        data = rows.pivot(index='layer',columns='method',values=metric).loc[layers,list(METHODS)].to_numpy()/divisor
        ax.imshow(data,cmap='Blues',vmin=0,vmax=max(.0001,data.max()*1.45),aspect='auto')
        for (i,j),value in np.ndenumerate(data):
            ax.text(j,i,f'{value:,.3g}',ha='center',va='center',weight='bold',
                    color='white' if value>data.max()*.8 else '#122a48',fontsize=9)
        ax.set(title=label, xticks=np.arange(4),xticklabels=['Means','Herding','Center','Medoids'],
               yticks=np.arange(len(layers)),yticklabels=layers)
        ax.tick_params(length=0)
    return fig
