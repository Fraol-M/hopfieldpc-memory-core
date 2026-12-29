"""Paired clean/noisy feature recovery through every unchanged retrieval step."""
from copy import deepcopy
from pathlib import Path
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from fh_common import (METHODS, retrieve, encode, corrupt_images, corruption_seed, array_hash,
    state_hash, digest, file_hash, atomic_npz, atomic_json, paired_metrics)
from fixed_memory_sweep import FixedMemorySweep, diagnostic_context, read_arrays, verified_metadata
from fixed_memory_analysis import recovery_metrics, correlation
from fixed_run_storage import storage_layout, verify_source


def assert_paired_ids(clean_ids,noisy_ids,expected_ids,clean_labels,noisy_labels):
    clean_ids,noisy_ids,expected_ids=map(np.asarray,(clean_ids,noisy_ids,expected_ids))
    if clean_ids.ndim!=1 or not len(clean_ids) or len(np.unique(clean_ids))!=len(clean_ids):raise ValueError('Clean IDs must be nonempty and unique')
    if not np.array_equal(clean_ids,noisy_ids) or not np.array_equal(clean_ids,expected_ids):raise ValueError('Clean and noisy embeddings are not the same images in the same order')
    if np.asarray(clean_labels).shape!=clean_ids.shape or not np.array_equal(clean_labels,noisy_labels):raise ValueError('Clean/noisy labels are misaligned')


def step_statistics(clean,noisy,state,center,weights,bank_labels,labels,direct,pred,previous,logits,bad_memories):
    recovery=recovery_metrics(clean,noisy,state,center)
    row=paired_metrics(pred,direct,labels);gain=(pred==labels).astype(int)-(direct==labels).astype(int)
    row.update(direct_accuracy=float((direct==labels).mean()),
        **{name:float(value.mean()) for name,value in recovery.items()},
        distance_improved_percent=100*float((recovery['distance_delta']>1e-8).mean()),
        recovery_accuracy_correlation=correlation(recovery['distance_delta'],gain),
        fixed_vs_previous=int(((previous!=labels)&(pred==labels)).sum()),
        harmed_vs_previous=int(((previous==labels)&(pred!=labels)).sum()))
    for direction,mask in [('helped',gain==1),('harmed',gain==-1)]:
        row['distance_delta_'+direction]=float(recovery['distance_delta'][mask].mean()) if mask.any() else None
    competing=logits.copy();competing[np.arange(len(labels)),labels]=-np.inf
    margin=logits[np.arange(len(labels)),labels]-competing.max(1)
    per_example=dict(**recovery,prediction=pred,previous_prediction=previous,true_logit_margin=margin)
    if weights is None:
        row.update(attention_entropy=None,normalized_attention_entropy=None,correct_class_attention=None,
                   true_attention_margin=None,bad_memory_attention=None,true_logit_margin=float(margin.mean()))
        return row,per_example
    weights=np.asarray(weights,dtype=float)
    if not np.isfinite(weights).all() or (weights<0).any() or not np.allclose(weights.sum(1),1,atol=1e-5):raise ValueError('Invalid attention distribution')
    class_mass=np.stack([weights[:,bank_labels==c].sum(1) for c in range(10)],axis=1)
    true=class_mass[np.arange(len(labels)),labels]
    other=class_mass.copy();other[np.arange(len(labels)),labels]=-np.inf
    entropy=-(weights*np.log(np.maximum(weights,1e-30))).sum(1)
    bad=weights[:,bad_memories].sum(1)
    per_example.update(attention_entropy=entropy,normalized_attention_entropy=entropy/math.log(weights.shape[1]),
                       correct_class_attention=true,true_attention_margin=true-other.max(1),bad_memory_attention=bad)
    row.update(**{k:float(per_example[k].mean()) for k in ('attention_entropy','normalized_attention_entropy',
        'correct_class_attention','true_attention_margin','bad_memory_attention','true_logit_margin')})
    return row,per_example


def summarize_steps(frame):
    groups=['method','beta','sigma','steps'];metrics=[c for c in frame.columns if c not in (*groups,'seed')]
    rows=[]
    for key,part in frame.groupby(groups,sort=True):
        if part.seed.duplicated().any():raise ValueError('Duplicate seed metric rows')
        row=dict(zip(groups,key));row['seed_count']=part.seed.nunique()
        for name in metrics:
            values=pd.to_numeric(part[name],errors='raise').dropna()
            row[name+'_mean']=float(values.mean()) if len(values) else np.nan
            row[name+'_sd']=float(values.std(ddof=1)) if len(values)>1 else (0. if len(values) else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


class StepwiseRecovery(FixedMemorySweep):
    def __init__(self,run_directory,data_dir,storage_root,config=None,*,device='auto',allow_smoke=False,data=None):
        self.storage=storage_layout(storage_root)
        self.verified=verify_source(run_directory,allow_smoke=allow_smoke)
        if not self.verified['compatible']:raise ValueError('Incompatible frozen source: '+'; '.join(self.verified['errors']))
        super().__init__(run_directory,data_dir,config,device=device,allow_smoke=allow_smoke,data=data,output_root=self.storage['analyses'])
        self.extension_identity=dict(kind='stepwise_recovery_v1',code_sha256=file_hash(__file__),
            dependencies={name:file_hash(Path(__file__).with_name(name)) for name in ('fixed_memory_analysis.py','fixed_run_storage.py')},
            source_fingerprint=self.verified['fingerprint'],pairing_probes='first/middle/last original test IDs')
        self.output_prefix='recovery'

    def _unchanged(self):
        super()._unchanged()
        if file_hash(__file__)!=self.extension_identity['code_sha256']:raise ValueError('Recovery code changed during execution')
        if any(file_hash(Path(__file__).with_name(n))!=sha for n,sha in self.extension_identity['dependencies'].items()):raise ValueError('Recovery dependencies changed during execution')

    def _images(self,p,sigma):
        images=self.data[2][p['ids']['test']]
        if sigma:
            generator=torch.Generator().manual_seed(corruption_seed(p['seed'],'gaussian',sigma,stream=0))
            images=corrupt_images(images,'gaussian',sigma,generator)
        return images

    def _paired_query(self,p,sigma):
        ids=p['ids']['test'];labels=self.data[3][ids].numpy();kind='clean' if sigma==0 else 'gaussian'
        key=digest(dict(model=p['model_hash'],ids=array_hash(ids),labels=array_hash(labels),kind=kind,sigma=float(sigma),
                        corruption_seed=None if sigma==0 else corruption_seed(p['seed'],kind,sigma,stream=0),stream=0,
                        reference=self.original['protocol']['source']['reference_sha256']))
        base=self.storage['queries']/self.verified['fingerprint'][:24]/f'seed_{p["seed"]}'/f'test_{kind}_{sigma:g}'
        metadata=base.parent/(base.name+'.json');arrays=base.parent/(base.name+'.npz')
        origin='persistent paired cache'
        if metadata.is_file():
            m=verified_metadata(metadata)
            if m['semantic_key']!=key:raise ValueError('Persistent query semantic key differs')
            cache=read_arrays(arrays);z=cache['embeddings']
            assert_paired_ids(cache['source_ids'],ids,ids,cache['labels'],labels)
        else:
            legacy=p['root']/f'queries/test_{kind}_{sigma:g}.json'
            if legacy.is_file():
                m=verified_metadata(legacy)
                expected=digest(dict(seed_key=p['key'],model=p['model_hash'],split='test',kind=kind,level=float(sigma),stream=0))
                if m['cache_key']!=expected:raise ValueError('Legacy query is not bound to these image IDs/model/corruption')
                legacy_arrays=read_arrays(legacy.with_suffix('.npz'));z=legacy_arrays['embeddings'];origin='verified legacy query cache'
                if 'source_ids' in legacy_arrays:assert_paired_ids(legacy_arrays['source_ids'],ids,ids,legacy_arrays.get('labels',labels),labels)
            else:
                z=encode(p['model'].encoder,self._images(p,sigma),batch_size=self.cfg['eval_batch_size'],device=self.device).numpy()
                origin='read-only extraction from original frozen CNN'
            if z.shape!=(len(ids),64) or not np.isfinite(z).all():raise ValueError('Invalid query vector shape/values')
            # Verify actual vectors against the same original images, not merely matching array lengths.
            positions=np.unique([0,len(ids)//2,len(ids)-1])
            probe=encode(p['model'].encoder,self._images(p,sigma)[positions],batch_size=self.cfg['eval_batch_size'],device=self.device).numpy()
            if not np.allclose(z[positions],probe,rtol=1e-4,atol=1e-5):
                raise ValueError('Cached embedding/image pairing probe failed. Restore compatible query caches/runtime; no weights or cached vectors were replaced.')
            atomic_npz(arrays,embeddings=z,source_ids=ids,labels=labels)
            atomic_json(metadata,dict(semantic_key=key,origin=origin,model_sha256=p['model_hash'],
                source_ids_sha256=array_hash(ids),probe_source_ids=ids[positions].tolist(),
                probe_max_absolute_error=float(np.max(np.abs(z[positions]-probe))),
                files={arrays.name:file_hash(arrays)}))
        if z.shape!=(len(ids),64) or not np.isfinite(z).all():raise ValueError('Invalid paired embeddings')
        return dict(z=z,ids=ids,labels=labels,semantic_key=key,metadata=metadata,array_path=arrays,
                    array_sha256=file_hash(arrays),origin=origin)

    def _seed(self,seed):
        p=super()._seed(seed);p['train']=read_arrays(p['root']/'embeddings.npz')
        for method,bank in p['banks'].items():
            bank['labels']=read_arrays(p['root']/f'banks/{method}_k8.npz')['labels']
        return p

    @torch.no_grad()
    def _condition_recovery(self,p,clean,noisy,sigma):
        assert_paired_ids(clean['ids'],noisy['ids'],p['ids']['test'],clean['labels'],noisy['labels'])
        model=p['model'];labels=noisy['labels'];n=len(labels);batch=self.cfg['eval_batch_size'];rows=[];files=[]
        direct=np.concatenate([model.head(torch.from_numpy(noisy['z'][i:i+batch]).to(self.device)).argmax(1).cpu().numpy() for i in range(0,n,batch)])
        bank_before={m:array_hash(b['values'],b['center'],b['labels']) for m,b in p['banks'].items()}
        for method,bank in p['banks'].items():
            memory_logits=model.head(bank['values']);bad=(memory_logits.argmax(1).cpu().numpy()!=bank['labels'])
            for beta in self.config['betas']:
                accumulated={step:[] for step in [0]+self.config['steps']};identity_errors=[]
                probe_positions=np.unique([0,n//2,n-1]);probe_states={step:[] for step in accumulated}
                for start in range(0,n,batch):
                    end=min(start+batch,n);q=torch.from_numpy(noisy['z'][start:end]).to(self.device);state=q;previous=direct[start:end]
                    for step in range(0,max(self.config['steps'])+1):
                        weights=None
                        if step:
                            state,weights=retrieve(state,bank['values'],bank['center'],beta,self.cfg['epsilon'],return_attention=True)
                        logits=model.head(state)
                        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite stepwise logits')
                        pred=logits.argmax(1).cpu().numpy()
                        if weights is not None:
                            error=float((logits-weights @ memory_logits).abs().max());identity_errors.append(error)
                            if error>1e-3:raise AssertionError('Affine classifier/raw memory mixture identity failed')
                        if step==0 or step in self.config['steps']:
                            positions=probe_positions[(probe_positions>=start)&(probe_positions<end)]-start
                            if len(positions):probe_states[step].append(state[positions].cpu().numpy())
                            _,per=step_statistics(clean['z'][start:end],noisy['z'][start:end],state.cpu().numpy(),bank['center'].cpu().numpy(),
                                weights.cpu().numpy() if weights is not None else None,bank['labels'],labels[start:end],direct[start:end],pred,previous,
                                logits.cpu().numpy(),bad)
                            per['logits']=logits.cpu().numpy()
                            accumulated[step].append(per)
                        previous=pred
                export={'source_ids':p['ids']['test'],'labels':labels,'direct_prediction':direct,'steps':np.array([0]+self.config['steps'])}
                probes=np.unique([0,n//2,n-1]);export.update(probe_source_ids=p['ids']['test'][probes],
                    probe_clean_vectors=clean['z'][probes],probe_noisy_vectors=noisy['z'][probes])
                for step,parts in accumulated.items():
                    per={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
                    counts=paired_metrics(per['prediction'],direct,labels)
                    row=dict(seed=p['seed'],method=method,beta=beta,sigma=sigma,steps=step,direct_accuracy=float((direct==labels).mean()),**counts,
                        distance_improved_percent=100*float((per['distance_delta']>1e-8).mean()),
                        recovery_accuracy_correlation=correlation(per['distance_delta'],(per['prediction']==labels).astype(int)-(direct==labels).astype(int)),
                        fixed_vs_previous=int(((per['previous_prediction']!=labels)&(per['prediction']==labels)).sum()),
                        harmed_vs_previous=int(((per['previous_prediction']==labels)&(per['prediction']!=labels)).sum()),
                        affine_logit_max_error=max(identity_errors) if step>0 and identity_errors else 0.)
                    for k in ('distance_before','distance_after','distance_delta','raw_cosine_before','raw_cosine_after','raw_cosine_delta',
                              'centered_cosine_before','centered_cosine_after','centered_cosine_delta','true_logit_margin'):
                        row[k]=float(per[k].mean())
                    for k in ('attention_entropy','normalized_attention_entropy','correct_class_attention','true_attention_margin','bad_memory_attention'):
                        row[k]=float(per[k].mean()) if k in per else None
                    for direction,mask in [('helped',(per['prediction']==labels)&(direct!=labels)),('harmed',(per['prediction']!=labels)&(direct==labels))]:
                        row['distance_delta_'+direction]=float(per['distance_delta'][mask].mean()) if mask.any() else None
                    rows.append(row)
                    export[f'probe_step{step}_vectors']=np.concatenate(probe_states[step])
                    for k,v in per.items():
                        if k!='logits':export[f'step{step}_{k}']=v
                target=self.output/f'per_example/seed_{p["seed"]}/{method}_beta{beta:g}_sigma{sigma:g}.npz'
                atomic_npz(target,**export);files.append(target)
        if any(array_hash(b['values'],b['center'],b['labels'])!=bank_before[m] for m,b in p['banks'].items()):raise AssertionError('In-memory bank changed')
        return rows,files

    def _quality(self,p):
        rows=[]
        for method,bank in p['banks'].items():
            with torch.no_grad():pred=p['model'].head(bank['values']).argmax(1).cpu().numpy()
            values=bank['values'].cpu().numpy();labels=bank['labels'];percentiles=[]
            for c in range(10):
                train=p['train']['embeddings'][p['train']['labels']==c].astype(float);mean=train.mean(0)
                distances=np.sort(np.linalg.norm(train-mean,axis=1))
                percentiles.extend(100*np.searchsorted(distances,np.linalg.norm(values[labels==c]-mean,axis=1),side='right')/len(train))
            rows.append(dict(seed=p['seed'],method=method,memory_accuracy=float((pred==labels).mean()),
                             mean_class_distance_percentile=float(np.mean(percentiles))))
        return rows

    def run(self):
        run_recovery_checks()
        audit=self.audit()
        if not audit['ready']:raise FileNotFoundError('Restore the source/data files before analysis: '+'\n'.join(audit['missing']))
        with diagnostic_context(self.cfg['threads']):
            self._prepare();self.manifest.update(analysis='Paired stepwise feature recovery',selection_performed=False)
            atomic_json(self.output/'manifest.json',self.manifest)
            rows=[];quality=[];started=time.perf_counter()
            try:
                for seed in self.cfg['seeds']:
                    p=self._seed(seed);quality.extend(self._quality(p));clean=None
                    for sigma in self.config['gaussian_sigmas']:
                        chunk=self.output/f'conditions/seed_{seed}_sigma{sigma:g}.json'
                        if chunk.is_file():
                            saved=json.loads(chunk.read_text())
                            if saved['context_sha256']!=self.key or digest(saved['rows'])!=saved['rows_sha256']:raise ValueError('Recovery chunk identity differs')
                            for name,sha in saved['files'].items():
                                if file_hash(self.output/name)!=sha:raise ValueError('Recovery vector log checksum differs')
                            for path,sha in saved['paired_query_files'].items():
                                if file_hash(path)!=sha:raise ValueError('Paired query cache changed since the committed analysis')
                            rows.extend(saved['rows']);continue
                        if clean is None:clean=self._paired_query(p,0.)
                        noisy=clean if sigma==0 else self._paired_query(p,sigma)
                        current,files=self._condition_recovery(p,clean,noisy,sigma)
                        atomic_json(chunk,dict(context_sha256=self.key,rows=current,rows_sha256=digest(current),
                            pairing=dict(clean_key=clean['semantic_key'],noisy_key=noisy['semantic_key'],source_ids_sha256=array_hash(p['ids']['test'])),
                            paired_query_files={str(clean['array_path']):clean['array_sha256'],str(noisy['array_path']):noisy['array_sha256']},
                            files={f.relative_to(self.output).as_posix():file_hash(f) for f in files}))
                        rows.extend(current)
                        print(f'Paired recovery seed {seed}, sigma {sigma:g}: every method/beta/step verified',flush=True)
                    if state_hash(p['model'])!=p['model_hash']:raise AssertionError('Frozen model changed')
                    del p
                frame=pd.DataFrame(rows)
                expected=len(self.cfg['seeds'])*4*len(self.config['betas'])*len(self.config['gaussian_sigmas'])*(len(self.config['steps'])+1)
                if len(frame)!=expected:raise AssertionError('Incomplete stepwise comparison')
                summary=summarize_steps(frame);quality=pd.DataFrame(quality)
                frame.to_csv(self.output/'stepwise_per_seed.csv',index=False);summary.to_csv(self.output/'stepwise_summary.csv',index=False)
                quality.to_csv(self.output/'memory_quality.csv',index=False)
                quality_summary=quality.groupby('method')[['memory_accuracy','mean_class_distance_percentile']].agg(['mean','std'])
                quality_summary.columns=['_'.join(column) for column in quality_summary.columns]
                quality_summary=quality_summary.reset_index();quality_summary['seed_count']=quality.groupby('method').seed.nunique().reindex(quality_summary.method).to_numpy()
                quality_summary.to_csv(self.output/'memory_quality_summary.csv',index=False)
                report=dict(root=self.output,per_seed=frame,summary=summary,memory_quality=quality,memory_quality_summary=quality_summary,
                    config=deepcopy(self.config),smoke=self.cfg['profile'].startswith('smoke'))
                report['figures']=recovery_figures(report);report['findings']=measured_findings(report)
                (self.output/'findings.md').write_text('\n\n'.join(report['findings']),encoding='utf8')
                self._unchanged()
                self.manifest.update(status='complete',read_only_verified=True,elapsed_seconds=time.perf_counter()-started,
                    files={f.relative_to(self.output).as_posix():file_hash(f) for f in self.output.rglob('*') if f.is_file() and f.name!='manifest.json'})
                atomic_json(self.output/'manifest.json',self.manifest);return report
            except Exception as error:
                self.manifest.update(status='failed',error_type=type(error).__name__,error=str(error))
                atomic_json(self.output/'manifest.json',self.manifest);raise


def recovery_figures(report):
    import matplotlib.pyplot as plt
    from fh_reports import NAMES,COLORS
    plots=report['root']/'plots';plots.mkdir(exist_ok=True);summary=report['summary'];paths=[]
    metrics=[('accuracy','Accuracy versus retrieval steps','Accuracy (%)',100),
             ('delta_vs_direct','Accuracy improvement over direct CNN','Accuracy difference (percentage points)',100),
             ('distance_after','Feature distance to the same clean embedding','Raw Euclidean distance',1),
             ('normalized_attention_entropy','Attention entropy through retrieval','Normalized entropy (0–1)',1),
             ('correct_class_attention','Attention to the true class','True-class attention mass (0–1)',1),
             ('centered_cosine_after','Centered cosine similarity to the clean embedding','Centered cosine similarity',1)]
    # Beta is faceted rather than averaged away. One column for each noise level, including clean.
    for metric,title,ylabel,scale in metrics:
        fig,axes=plt.subplots(len(report['config']['betas']),len(report['config']['gaussian_sigmas']),
            figsize=(4*len(report['config']['gaussian_sigmas']),3*len(report['config']['betas'])),squeeze=False,layout='constrained')
        for row,beta in enumerate(report['config']['betas']):
            for col,sigma in enumerate(report['config']['gaussian_sigmas']):
                ax=axes[row,col]
                for method in METHODS:
                    part=summary[summary.method.eq(method)&summary.beta.eq(beta)&summary.sigma.eq(sigma)]
                    if 'attention' in metric:part=part[part.steps.gt(0)]
                    part=part.sort_values('steps');x=part.steps.to_numpy();mean=part[metric+'_mean'].to_numpy(float)*scale;sd=part[metric+'_sd'].to_numpy(float)*scale
                    ax.plot(x,mean,marker='o',color=COLORS[method],label=NAMES[method])
                    if part.seed_count.min()>1:ax.fill_between(x,mean-sd,mean+sd,color=COLORS[method],alpha=.12)
                if metric=='delta_vs_direct':ax.axhline(0,ls='--',color='black',lw=1)
                if metric=='accuracy':
                    direct=summary[summary.beta.eq(beta)&summary.sigma.eq(sigma)].direct_accuracy_mean.iloc[0]*100
                    ax.axhline(direct,ls='--',color='black',label='Direct CNN');ax.set_ylim(0,100)
                if metric in ('normalized_attention_entropy','correct_class_attention'):ax.set_ylim(0,1)
                ax.set(title=f'beta {beta:g}, sigma {sigma:g}',xlabel='Retrieval step (0 = noisy CNN)',xticks=[0]+report['config']['steps'])
                if col==0:ax.set_ylabel(ylabel)
                ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8)
        smoke='SMOKE FIXTURE ONLY | ' if report.get('smoke',report['per_seed'].seed.nunique()<3) else ''
        fig.suptitle(smoke+title+'\nSame clean/noisy image pairs, unchanged banks; bands are sample seed SD')
        path=plots/(metric+'.png');fig.savefig(path,dpi=130);plt.close(fig);paths.append(path)
    return paths


def measured_findings(report):
    f=report['per_seed'];q=report['memory_quality'];text=[]
    if report.get('smoke',f.seed.nunique()<3):text.append('SMOKE FIXTURE ONLY: these are software checks, not three-seed MNIST findings.')
    text.append('Measured evidence below is descriptive for these frozen models. Step 0 is the direct CNN on the noisy image. Positive raw-L2 recovery means closer to that SAME image\'s clean embedding; positive cosine change means better alignment. These are different geometries.')
    for method in METHODS:
        noisy=f[f.method.eq(method)&f.sigma.gt(0)]
        first=noisy[noisy.steps.eq(1)];last=noisy[noisy.steps.eq(max(report['config']['steps']))]
        keys=['seed','beta','sigma'];paired=last.merge(first,on=keys,suffixes=('_last','_first'),validate='one_to_one')
        # Average within a seed first. Multiple corruptions of one image are not independent samples.
        seed_gains=paired.assign(accuracy_change=100*(paired.accuracy_last-paired.accuracy_first),
            distance_change=paired.distance_after_first-paired.distance_after_last,
            attention_change=paired.correct_class_attention_last-paired.correct_class_attention_first).groupby('seed')[['accuracy_change','distance_change','attention_change']].mean()
        means=seed_gains.mean();sd=seed_gains.std(ddof=1).fillna(0.)
        text.append(f'Measured {method}, step 1 → {max(report["config"]["steps"])}: mean noisy-accuracy change {means.accuracy_change:+.3f} ± {sd.accuracy_change:.3f} percentage points; '
            f'raw-distance reduction {means.distance_change:+.4f} ± {sd.distance_change:.4f}; true-class-attention change {means.attention_change:+.4f}. '
            'This averages the declared beta/noise conditions within each seed; the detailed tables retain every condition.')
        corr=noisy[noisy.steps.gt(0)].recovery_accuracy_correlation.dropna()
        text.append(f'{method}: mean within-condition recovery/label-gain correlation {corr.mean():+.3f}.' if len(corr) else f'{method}: recovery/label-gain correlation unavailable when either variable has no variation.')
        group=q[q.method.eq(method)]
        quality_sd=group.memory_accuracy.std(ddof=1) if len(group)>1 else 0.
        distance_sd=group.mean_class_distance_percentile.std(ddof=1) if len(group)>1 else 0.
        text.append(f'Measured stored-vector accuracy for {method}: {100*group.memory_accuracy.mean():.2f} ± {100*quality_sd:.2f}%; '
            f'mean own-class distance percentile {group.mean_class_distance_percentile.mean():.2f} ± {distance_sd:.2f}. Centroids are synthetic; other methods store actual training embeddings.')
    k=f[f.method.eq('kcenter')&f.steps.gt(1)&f.sigma.gt(0)]
    text.append(f'Measured K-Center transition diagnostics: the per-condition tables count new errors at each step (mean {k.harmed_vs_previous.mean():.1f} across the declared exposures), '
        f'attention on misclassified stored vectors (mean {k.bad_memory_attention.mean():.3f}), and the true-versus-competing-class margin. These measurements can reveal where accuracy is lost; their averages do not prove a cause.')
    text.append('Hypotheses to assess against each beta/noise panel: repeated retrieval may place more attention on competing classes or poorly classified peripheral K-Center memories; it may also converge to a class prototype without recovering the individual clean embedding. A loss in accuracy together with falling true-class attention supports an association, not a causal demonstration. If those metrics do not fall, that explanation is not supported by this run.')
    text.append('The affine head always mixes stored classifier logits: head(sum a_j m_j) = sum a_j head(m_j). This identity is checked at every retrieval step. Closer features can still cross a wrong decision boundary, and correct labels need not reconstruct the clean feature. No universal winner or statistically established causal conclusion follows from three seeds.')
    return text


def run_recovery_checks():
    clean=np.array([[1.,0.],[0.,1.]])
    r=recovery_metrics(clean,np.array([[0.,0.],[0.,2.]]),clean,np.zeros(2))
    np.testing.assert_allclose(r['distance_delta'],[1,1]);np.testing.assert_allclose(r['centered_cosine_delta'],[1,0])
    assert_paired_ids([4,8],[4,8],[4,8],[0,1],[0,1])
    try:assert_paired_ids([4,8],[8,4],[4,8],[0,1],[0,1])
    except ValueError:pass
    else:raise AssertionError('Pairing check failed to reject swapped image IDs')
    q=torch.tensor([[1.,.3]]);m=torch.tensor([[1.,0.],[0.,1.]]);c=torch.tensor([.1,.2]);state=q
    for _ in range(4):
        actual,w=retrieve(state,m,c,20.,return_attention=True)
        qq=F.normalize(state-c,dim=1);mm=F.normalize(m-c,dim=1)
        torch.testing.assert_close(actual,torch.softmax(20*(qq @ mm.T),dim=1) @ m,rtol=1e-5,atol=1e-6);state=actual
    return ['Known-answer raw L2 and centered cosine recovery',
            'Swapped clean/noisy image IDs are rejected',
            'Four updates agree with the independently repeated original retrieval formula',
            'Attention diagnostics use labels only after retrieval; no model/bank optimizer exists']
