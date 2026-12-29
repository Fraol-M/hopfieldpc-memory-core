"""Original research figures, supplementary diagnostics, and evidence-based conclusions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
import numpy as np
import pandas as pd

from fh_common import FAMILIES, METHODS, GRIDS, atomic_json, file_hash, is_smoke, profile_label
from fh_visuals import diagnostic_figures

COLORS = dict(direct='#222222', kmeans='#0072B2', herding='#E69F00', kcenter='#009E73', kmedoids='#CC79A7')
NAMES = dict(direct='Direct CNN', kmeans='K-means', herding='Herding', kcenter='K-center greedy', kmedoids='K-medoids')
LABELS = dict(gaussian='Gaussian sigma', salt_pepper='Salt-and-pepper probability', occlusion='Occlusion side (pixels)')


def aggregate_columns(frame, groups, metrics):
    rows = []
    for key, part in frame.groupby(groups, dropna=False, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, key))
        for metric in metrics:
            a = part[metric].to_numpy(dtype=float)
            row[metric+'_mean'] = float(a.mean())
            row[metric+'_sd'] = float(a.std(ddof=1)) if len(a) > 1 else 0.
        row['seed_count'] = len(part)
        rows.append(row)
    return pd.DataFrame(rows)


def _line(ax, x, groups, method, percent=False):
    y = np.array([np.mean(v) for v in groups])
    sd = np.array([np.std(v, ddof=1) if len(v)>1 else 0. for v in groups])
    scale = 100 if percent else 1
    ax.plot(x, y*scale, label=NAMES[method], color=COLORS[method],
            linestyle='--' if method == 'direct' else '-', marker=None if method=='direct' else 'o', markersize=5,lw=2)
    if np.any(sd):
        ax.fill_between(x, np.clip(y-sd,0,1)*scale, np.clip(y+sd,0,1)*scale,
                        color=COLORS[method], alpha=.10)


def make_figures(root, cfg, rows, auc):
    root = Path(root); out = root/'plots'; out.mkdir(exist_ok=True)
    prefix = profile_label(cfg)
    subtitle = ('Mean ±1 sample SD across '+str(len(cfg['seeds']))+' seeds (not a confidence interval)'
                if len(cfg['seeds'])>1 else 'One seed: no estimate of seed uncertainty; no bands')
    figures = []
    main = rows[rows.sections.str.contains('main')]
    for mode, title, filename in (
        ('main', f'Main comparison: {cfg["main_capacity"]}/digit, beta {cfg["main_beta"]:g}', '01_corruption_curves.png'),
        ('capacity', f'Capacity ablation: shared beta {cfg["main_beta"]:g}', '02_capacity_ablation.png'),
        ('beta', f'Beta sensitivity: {cfg["main_capacity"]}/digit', '03_beta_sensitivity.png')):
        fig, axes = plt.subplots(1,3,figsize=(16,5.4), sharey=mode=='main')
        for ax, family in zip(axes,FAMILIES):
            shown=[]
            for method in ('direct',)+METHODS:
                if mode == 'main':
                    data = main[main.method.eq(method)]
                    xs = GRIDS[family]
                    groups = [data[(data.kind=='clean') if level==0 else (data.kind.eq(family)&data.level.eq(level))].accuracy.tolist()
                              for level in xs]
                else:
                    data = auc[auc.method.eq(method)&auc.kind.eq(family)&auc.sections.str.contains(mode)]
                    xs = cfg['capacities'] if mode=='capacity' else cfg['betas']
                    groups = [data.auc.tolist() if method=='direct' else data[data['k' if mode=='capacity' else 'beta'].eq(x)].auc.tolist() for x in xs]
                if any(len(v)!=len(cfg['seeds']) for v in groups):
                    raise ValueError(f'Incomplete plot data: {mode}/{family}/{method}')
                _line(ax,xs,groups,method,percent=mode=='main')
                for values in groups:
                    sd=np.std(values,ddof=1) if len(values)>1 else 0.
                    shown.extend([np.mean(values)-sd,np.mean(values)+sd,*values])
            ax.set_title({'gaussian':'Gaussian noise','salt_pepper':'Salt-and-pepper noise','occlusion':'Square occlusion'}[family])
            ax.set_xlabel(LABELS[family] if mode=='main' else 'Prototypes per digit' if mode=='capacity' else 'Shared beta')
            ax.grid(alpha=.2)
            if mode=='main':
                ax.set_ylim(0,100)
            else:
                padding=max(.012,(max(shown)-min(shown))*.15)
                lower=max(0,np.floor((min(shown)-padding)*100)/100)
                upper=min(1,np.ceil((max(shown)+padding)*100)/100)
                if upper-lower<.04:
                    lower=max(0,lower-.02);upper=min(1,upper+.02)
                ax.set_ylim(lower,upper);ax.set_yticks(np.linspace(lower,upper,5))
                ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
                ax.text(.5,-.245,f'Zoomed y-axis: {lower:.3f}–{upper:.3f}'+('; zero omitted' if lower>0 else ''),
                        transform=ax.transAxes,ha='center',va='top',fontsize=9,color='#444444')
            if mode!='main':
                ax.set_xticks(xs)
            if mode=='beta':
                ax.set_xscale('log'); ax.set_xticks(xs); ax.xaxis.set_major_formatter(ScalarFormatter())
        axes[0].set_ylabel('Accuracy (%)' if mode=='main' else 'Normalized robustness AUC')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=5,frameon=False)
        fig.suptitle(prefix+'\n'+title+'\n'+subtitle,fontsize=12,
                     color='#9c2f23' if is_smoke(cfg) else '#222222')
        fig.subplots_adjust(left=.065, right=.99, bottom=.22, top=.74, wspace=.22 if mode!='main' else .08)
        path=out/filename
        fig.savefig(path,dpi=170,bbox_inches='tight'); plt.close(fig)
        figures.append(path)
    return figures


def research_conclusions(cfg,auc,performance,costs,quality,attention):
    text=[f"Profile **{cfg['profile']}**, {cfg['epochs']} clean epoch(s), {len(cfg['seeds'])} seed(s). "
          'The final declared checkpoint is used for all four frozen banks within each seed.']
    if is_smoke(cfg):
        text.append('**SMOKE TEST ONLY.** These rankings describe a tiny execution fixture, not the full MNIST study or evidence of research improvement.')
    main=auc[auc.sections.str.contains('main')]
    for family in FAMILIES:
        observed=performance[performance.kind.eq(family)&~performance.method.eq('direct')].sort_values(['auc_mean','method'],ascending=[False,True])
        top,second=observed.iloc[0],observed.iloc[1]
        tied=observed[np.isclose(observed.auc_mean,top.auc_mean,rtol=0,atol=1e-12)]
        winners=', '.join(NAMES[m] for m in tied.method)
        a=main[main.kind.eq(family)&main.method.eq(top.method)].set_index('seed').auc
        b=main[main.kind.eq(family)&main.method.eq(second.method)].set_index('seed').auc
        gaps=(a-b).sort_index().to_numpy()
        uncertainty=(f"paired seed-gap SD {gaps.std(ddof=1):.4f}; gap is "
                     f"{'small relative to' if abs(gaps.mean())<=gaps.std(ddof=1) else 'larger than'} this observed variation"
                     if len(gaps)>1 else 'one seed: variation cannot be estimated')
        direct=performance[performance.kind.eq(family)&performance.method.eq('direct')].iloc[0]
        text.append(f"**{family.replace('_',' ')}:** highest observed memory AUC: {winners} "
                    f"({top.auc_mean:.4f}, sample SD {top.auc_sd:.4f}). Direct CNN: {direct.auc_mean:.4f}. "
                    f"Top-two mean gap {gaps.mean():.4f}; {uncertainty}. This is descriptive, not a significance test.")
    clean=performance.drop_duplicates('method').sort_values('clean_accuracy_mean',ascending=False)
    best=clean.iloc[0];ties=clean[np.isclose(clean.clean_accuracy_mean,best.clean_accuracy_mean,rtol=0,atol=1e-12)]
    best_memory=clean[~clean.method.eq('direct')].iloc[0]
    text.append('**Clean accuracy:** highest observed mean: '+', '.join(NAMES[m] for m in ties.method)+
                f" at {best.clean_accuracy_mean:.2%} (sample SD {best.clean_accuracy_sd:.2%}). "
                f"Highest memory-method mean: {NAMES[best_memory.method]} at {best_memory.clean_accuracy_mean:.2%}.")
    radius=quality.groupby('method').covering_radius.mean()
    text.append(f"**Geometry versus classification:** K-center's mean same-class covering radius is {radius['kcenter']:.4f}; "
                f"the lowest observed mean radius is {radius.min():.4f}. Farthest-first selection targets raw Euclidean coverage "
                'and can spend slots on isolated examples. Retrieval instead uses centered cosine across all classes, then an affine classifier. '
                'A smaller Euclidean covering radius therefore need not improve noisy classification. This mechanism is a hypothesis, not a diagnosed cause for every run.')
    matches,total=0,0
    for _,group in attention[~attention.kind.eq('clean')].groupby(['seed','kind','level']):
        mass=set(group.loc[np.isclose(group.mean_correct_class_attention,group.mean_correct_class_attention.max(),rtol=0,atol=1e-12),'method'])
        acc=set(group.loc[np.isclose(group.accuracy,group.accuracy.max(),rtol=0,atol=1e-12),'method'])
        matches+=bool(mass&acc);total+=1
    text.append(f'**Attention and robustness:** highest mean correct-class attention overlaps the highest memory accuracy in {matches}/{total} '
                'noisy seed-condition comparisons (ties included). This descriptive association does not establish causality. '
                'The preset heatmap is one illustration; the condition table includes all test queries. '
                'Correct-class attention is not the prediction rule: the classifier acts on the weighted raw vector.')
    fastest=costs.sort_values('construction_seconds_mean').iloc[0]
    leanest=costs.sort_values('peak_rss_bytes_mean').iloc[0]
    text.append(f"**Construction trade-off:** fastest observed mean build: {NAMES[fastest.method]} "
                f"({fastest.construction_seconds_mean:.3f} s); lowest sampled peak process RAM: {NAMES[leanest.method]} "
                f"({leanest.peak_rss_bytes_mean/1024**2:.1f} MiB). These include method-specific construction work, exclude shared training/extraction, "
                'and depend on implementation and hardware. Sampled RAM can miss brief peaks. Compare these costs with each family AUC and clean accuracy; no combined utility score was chosen.')
    text.append('**Limits:** three research seeds and MNIST cannot establish a universally best memory-selection method. '
                'Seed SD is not a confidence interval; small differences require more evidence. No setting is selected from test scores. '
                'Existing three-epoch outputs remain a separate baseline; this run does not overwrite or silently pool them.')
    return text


def write_reports(root, cfg, results):
    if sorted(r['seed'] for r in results)!=sorted(cfg['seeds']) or not all(r['read_only_verified'] for r in results):
        raise ValueError('Complete read-only-verified seeds are required')
    root=Path(root)
    rows=pd.DataFrame([r for seed in results for r in seed['rows']])
    auc=pd.DataFrame([r for seed in results for r in seed['auc']])
    cov=pd.DataFrame([r for seed in results for r in seed['coverage']])
    costs=pd.DataFrame([r for seed in results for r in seed['costs']])
    quality=pd.DataFrame([{k:v for k,v in r.items() if k!='per_class'} for seed in results for r in seed['memory_quality']])
    quality_class=pd.DataFrame([dict(seed=seed['seed'],method=r['method'],**c)
                               for seed in results for r in seed['memory_quality'] for c in r['per_class']])
    attention=pd.DataFrame([r for seed in results for r in seed['attention_summary']])
    history=pd.DataFrame([dict(seed=seed['seed'],**r) for seed in results for r in seed['training_history']])
    expected_configs=1+len(METHODS)*(len(cfg['capacities'])+len(cfg['betas'])-1)
    for seed in cfg['seeds']:
        if len(rows[rows.seed.eq(seed)])!=expected_configs*(1+sum(len(g)-1 for g in GRIDS.values())):
            raise ValueError('Wrong evaluation row count')
    if not np.allclose(rows.delta_vs_direct, (rows.helped-rows.harmed)/rows.evaluated,rtol=0,atol=1e-12):
        raise ValueError('Paired count identity failed')
    if not ((auc.auc>=0)&(auc.auc<=1)).all():
        raise ValueError('Invalid AUC')
    # Paired AUC differences use the same seed and family, never pooled image independence.
    ref=auc[auc.method.eq('direct')][['seed','kind','auc']].rename(columns={'auc':'direct_auc'})
    km=auc[auc.method.eq('kmeans')&auc['k'].eq(cfg['main_capacity'])&auc.beta.eq(cfg['main_beta'])][['seed','kind','auc']].rename(columns={'auc':'kmeans_main_auc'})
    auc=auc.merge(ref,on=['seed','kind'],validate='many_to_one').merge(km,on=['seed','kind'],validate='many_to_one')
    auc['delta_auc_vs_direct']=auc.auc-auc.direct_auc
    auc['delta_auc_vs_kmeans_main']=auc.auc-auc.kmeans_main_auc
    main=auc[auc.sections.str.contains('main')]
    performance=aggregate_columns(main,['method','kind'],['auc','clean_accuracy','delta_auc_vs_direct','delta_auc_vs_kmeans_main'])
    cost_summary=aggregate_columns(costs,['method'],['construction_seconds','baseline_rss_bytes','peak_rss_bytes','incremental_peak_rss_bytes','prototype_vector_bytes'])
    cov_summary=aggregate_columns(cov,['method','kind','level'],['mean_same_class_cosine_distance'])
    quality_summary=aggregate_columns(quality,['method'],['mean_nearest_euclidean','covering_radius',
                                                          'mean_matching_error','memory_classification_percent'])
    attention_summary=aggregate_columns(attention,['method','kind','level'],['mean_correct_class_attention','accuracy'])
    frames={'accuracy.csv':rows,'auc.csv':auc,'coverage.csv':cov,'construction.csv':costs,
            'main_summary.csv':performance,'construction_summary.csv':cost_summary,'coverage_summary.csv':cov_summary,
            'memory_quality.csv':quality,'memory_quality_per_class.csv':quality_class,'memory_quality_summary.csv':quality_summary,
            'attention.csv':attention,'attention_summary.csv':attention_summary,'training_history.csv':history}
    for name, frame in frames.items(): frame.to_csv(root/name,index=False)
    with plt.rc_context({'font.size':12,'axes.titlesize':13,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11}):
        figures=make_figures(root,cfg,rows,auc)
        figures+=diagnostic_figures(root,cfg,results,NAMES,COLORS)
    conclusions=research_conclusions(cfg,auc,performance,cost_summary,quality,attention)
    data=dict(profile=cfg['profile'],config=cfg,seeds=results,conclusions=conclusions,
              statements=dict(primary='Separate corruption-family AUCs; tradeoffs are not a universal winner.',
                              uncertainty='Mean and sample SD across independently trained seeds; descriptive only.',
                              ram='RSS sampled every 5 ms in fresh workers; brief peaks can be missed.',
                              costs='Main-budget construction only, from extracted embeddings; cached builds retain original measurements.'))
    atomic_json(root/'results.json',data)
    exported=list(frames)+['results.json']+[str(p.relative_to(root)).replace('\\','/') for p in figures]
    hashes={p:file_hash(root/p) for p in exported}
    atomic_json(root/'export_manifest.json',dict(profile=cfg['profile'],files=hashes))
    print(f"Saved {len(figures)} figures and metric exports to {root}",flush=True)
    return dict(root=root,performance=performance,costs=cost_summary,coverage=cov_summary,
                quality=quality_summary,attention=attention_summary,conclusions=conclusions,
                figures=figures,exports=hashes)
