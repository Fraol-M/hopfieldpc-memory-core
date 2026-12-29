"""Three supplementary figures: learning curves, shared PCA, paired attention."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from fh_common import METHODS, is_smoke, profile_label


def load_arrays(path):
    with np.load(path,allow_pickle=False) as data:
        return {key:data[key].copy() for key in data.files}


def diagnostic_figures(root,cfg,results,names,colors):
    root=Path(root);out=root/'plots';figures=[]
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for ax,metric,label,scale in zip(axes,('direct_loss','clean_val_accuracy'),
                                    ('Training cross-entropy','Clean validation accuracy (%)'),(1,100)):
        values=np.asarray([[h[metric]*scale for h in r['training_history']] for r in results])
        if values.shape!=(len(cfg['seeds']),cfg['epochs']):
            raise ValueError('Learning curves must include every declared epoch and seed')
        epochs=np.arange(1,cfg['epochs']+1)
        for seed,curve in zip(cfg['seeds'],values):
            ax.plot(epochs,curve,alpha=.4,lw=1.2,label=f'Seed {seed}')
        mean=values.mean(0)
        ax.plot(epochs,mean,color='black',marker='o',lw=2,label='Mean')
        if len(values)>1:
            sd=values.std(0,ddof=1)
            ax.fill_between(epochs,np.maximum(0,mean-sd),np.minimum(100,mean+sd) if scale==100 else mean+sd,
                            color='black',alpha=.12,label='±1 sample SD')
        ax.set(xlabel='Clean training epoch',ylabel=label,xticks=epochs)
        ax.grid(alpha=.2);ax.legend(fontsize=10)
        if scale==100:ax.set_ylim(0,100)
    fig.suptitle(profile_label(cfg)+'\nFinal declared epoch used; validation does not select a checkpoint',fontsize=13)
    path=out/'04_training_history.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)

    diag=root/f'seed_{cfg["diagnostic_seed"]}'/'diagnostics'
    pca=load_arrays(diag/'pca.npz')
    fig,axes=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True,layout='constrained')
    for i,(method,ax) in enumerate(zip(METHODS,axes.flat)):
        background=pca['background'];selected=pca['representatives'][i]
        ax.scatter(*background.T,s=9,color='#666666',alpha=.16,rasterized=True,label='Same training background')
        kind='Synthetic centroids' if method=='kmeans' else 'Training exemplars'
        ax.scatter(*selected.T,s=115,marker='X' if method=='kmeans' else 'o',color=colors[method],
                   edgecolor='black',linewidth=.7,label=f'{len(selected)} {kind.lower()}',zorder=3)
        ax.set_title(names[method]);ax.legend(loc='best',fontsize=9)
        ax.set_xlim(*pca['limits'][:,0]);ax.set_ylim(*pca['limits'][:,1]);ax.grid(alpha=.15)
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel(f'PC1 ({pca["explained_variance_ratio"][0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({pca["explained_variance_ratio"][1]:.1%} variance)')
    fig.suptitle(profile_label(cfg)+f'\nSeed {cfg["diagnostic_seed"]}, digit {cfg["diagnostic_digit"]}: shared PCA and axes\n'
                 '2D illustration only; projected distances do not prove full 64D relationships',fontsize=12)
    path=out/'05_prototype_pca.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)

    example=load_arrays(diag/'attention_example.npz');target=int(example['true_label'])
    fig=plt.figure(figsize=(15,9),layout='constrained')
    grid=fig.add_gridspec(3,2,height_ratios=[1.4,1,1])
    for j,title in enumerate(('Clean query',f'{cfg["diagnostic_noise_kind"]} {cfg["diagnostic_noise_level"]:g} query')):
        ax=fig.add_subplot(grid[0,j]);ax.imshow(example['images'][j,0],cmap='gray',vmin=0,vmax=1)
        ax.set_title(title+f'; direct CNN predicts {example["direct_predictions"][j]}');ax.axis('off')
    heat_axes=[]
    for i,method in enumerate(METHODS):
        ax=fig.add_subplot(grid[1+i//2,i%2]);heat_axes.append(ax)
        masses=example['class_attention'][i]
        image=ax.imshow(masses,cmap='viridis',vmin=0,vmax=1,aspect='auto')
        ax.set_title(names[method]);ax.set_xticks(np.arange(cfg['num_classes']))
        ax.set_xlabel('Stored digit class (attention summed over its 8 memories)')
        ax.set_yticks([0,1],labels=[f'{name}: true mass {masses[j,target]:.3f}; pred {example["predictions"][i,j]}'
                                  for j,name in enumerate(('Clean','Noisy'))],fontsize=10)
        ax.axvline(target-.5,color='white',lw=1.4);ax.axvline(target+.5,color='white',lw=1.4)
        for j in range(2):
            for c in range(cfg['num_classes']):
                ax.text(c,j,f'{masses[j,c]:.2f}',ha='center',va='center',fontsize=9,
                        color='black' if masses[j,c]>.55 else 'white')
    fig.colorbar(image,ax=heat_axes,location='right',shrink=.9,label='Class attention mass (shared 0–1 scale)')
    fig.suptitle(profile_label(cfg)+f'\nPreset test source {int(example["source_id"])}; true digit {target}; beta {cfg["main_beta"]:g}\n'
                 'Same queries and noise realization; label is used only after retrieval for analysis',fontsize=12)
    path=out/'06_attention_example.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)
    return figures
