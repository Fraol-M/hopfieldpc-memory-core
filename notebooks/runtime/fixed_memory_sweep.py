"""Report every beta x Gaussian sigma x depth combination. No hyperparameter selection."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import random
import uuid

import numpy as np
import pandas as pd
import torch

from fh_common import (METHODS, retrieve, paired_metrics, array_hash, state_hash, digest,
    file_hash, atomic_json, atomic_npz, implementation_identity, build_baseline_net,
    validate_bank, load_mnist, encode, corrupt_images, corruption_seed)

SOURCE_ROLE='fresh_frozen_source_for_beta_noise_step_sweep'


def source_ready(manifest):
    return manifest.get('status')=='complete' or (
        manifest.get('status')=='source_ready' and manifest.get('source_role') in (SOURCE_ROLE,'verified_persistent_frozen_source'))


def prepare_fresh_source(output_root,data_dir,*,enabled=False,resume_run=None,profile='full_v2_5ep',data=None):
    """Explicitly prepare new CNNs/K=8 banks; never pretend to recover lost weights.

    Reuse the original training/split and builder implementations, but skip the
    old capacity/beta/test evaluations. They are not needed to prepare this sweep.
    """
    if enabled is not True:raise RuntimeError('Set CREATE_NEW_SOURCE = True explicitly to train new CNNs and construct banks.')
    from fh_common import make_config
    from fh_pipeline import Experiment
    cfg=make_config(profile)
    if cfg['profile'] not in ('full_v2_5ep','smoke_v2'):raise ValueError('Use the original five-epoch profile for a new research source')
    if data is not None and not cfg['profile'].startswith('smoke'):raise ValueError('Injected fixture data requires a smoke profile')
    if resume_run:
        old=json.loads((Path(resume_run)/'manifest.json').read_text(encoding='utf8'))
        if old.get('source_role')!=SOURCE_ROLE:raise ValueError('Only an explicitly prepared sweep source may be resumed here; original comparison runs are read-only')
    with diagnostic_context(cfg['threads']):
        experiment=Experiment(cfg,output_root,data_dir,resume_run=resume_run,data=data)
        experiment.manifest.update(source_role=SOURCE_ROLE,status='source_building',
            original_comparison_completed=False,prepared_capacity=8,
            note='Newly trained models/banks for this follow-up; not recovery of the earlier saved weights.')
        atomic_json(experiment.root/'manifest.json',experiment.manifest)
        print('New source folder (save this path for resume):',experiment.root,flush=True)
        try:
            completed=[]
            for seed in cfg['seeds']:
                prepared=experiment.prepare_seed(seed)
                for method in METHODS:experiment.bank(prepared,method,8)
                completed.append(seed)
                experiment.manifest['prepared_seeds']=completed.copy()
                atomic_json(experiment.root/'manifest.json',experiment.manifest)
                del prepared
            experiment.manifest.update(status='source_ready',prepared_seeds=completed)
            atomic_json(experiment.root/'manifest.json',experiment.manifest)
            print('New frozen CNNs and four K=8 banks are ready. No beta/noise/depth test results were used to build them.',flush=True)
            return experiment.root
        except Exception as error:
            experiment.manifest.update(status='source_failed',error_type=type(error).__name__,error=str(error))
            atomic_json(experiment.root/'manifest.json',experiment.manifest)
            raise


def default_sweep_config():
    return dict(betas=[5.,20.,50.,100.],gaussian_sigmas=[0.,.1,.3,.5,.8],steps=[1,2,3,4],capacity=8)


def validate_sweep_config(config):
    c=deepcopy(config)
    if set(c)!=set(default_sweep_config()):raise ValueError('Unknown or missing sweep settings')
    for key,zero in [('betas',False),('gaussian_sigmas',True)]:
        values=c[key]
        if not values or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or (x<0 if zero else x<=0) for x in values):
            raise ValueError(f'Invalid {key}')
        if values!=sorted(set(values)):raise ValueError(f'{key} must be sorted and unique')
    if c['gaussian_sigmas'][0]!=0.:raise ValueError('Include zero Gaussian noise as the clean control')
    if not any(s>0 for s in c['gaussian_sigmas']):raise ValueError('Include at least one nonzero Gaussian noise strength')
    c['betas']=[float(b) for b in c['betas']];c['gaussian_sigmas']=[float(s) for s in c['gaussian_sigmas']]
    if not c['steps'] or c['steps']!=sorted(set(c['steps'])) or c['steps'][0]!=1 or any(type(x) is not int or x<1 for x in c['steps']):
        raise ValueError('Positive unique step counts including 1 required')
    if type(c['capacity']) is not int or c['capacity']!=8:raise ValueError('This comparison reuses eight stored memories per digit')
    return c


def read_arrays(path):
    with np.load(path,allow_pickle=False) as values:return {k:values[k].copy() for k in values.files}


def verified_metadata(path):
    path=Path(path);m=json.loads(path.read_text(encoding='utf8'))
    for name,sha in m['files'].items():
        if file_hash(path.parent/name)!=sha:raise ValueError(f'Corrupted committed input: {path.parent/name}')
    return m


@contextmanager
def diagnostic_context(threads):
    p=random.getstate();n=np.random.get_state();t=torch.get_num_threads()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            torch.set_num_threads(threads)
            yield
    finally:
        random.setstate(p);np.random.set_state(n);torch.set_num_threads(t)


@torch.no_grad()
def retrieval_trace(queries,values,center,beta,steps,epsilon):
    """Repeated original centered-score/raw-memory update. No labels accepted."""
    if not steps or any(type(s) is not int or s<1 for s in steps) or len(set(steps))!=len(steps):
        raise ValueError('Positive unique step counts required')
    state=queries.detach().clone();saved={}
    for step in range(1,max(steps)+1):
        state=retrieve(state,values,center,beta,epsilon)
        if step in steps:saved[step]=state.detach().clone()
    return saved


def summarize_sweep(rows):
    frame=pd.DataFrame(rows)
    metrics=['accuracy','direct_accuracy','delta_vs_direct','helped','harmed','both_correct','both_wrong','evaluated']
    result=[]
    for key,part in frame.groupby(['method','beta','steps','sigma'],sort=True):
        if part.seed.duplicated().any():raise ValueError('Duplicate seed rows would distort uncertainty')
        row=dict(zip(['method','beta','steps','sigma'],key));row['seed_count']=part.seed.nunique()
        for metric in metrics:
            row[metric+'_mean']=float(part[metric].mean())
            row[metric+'_sd']=float(part[metric].std(ddof=1)) if len(part)>1 else 0.
        result.append(row)
    summary=pd.DataFrame(result)
    clean=summary[summary.sigma.eq(0.)][['method','beta','steps','delta_vs_direct_mean']].rename(columns={'delta_vs_direct_mean':'clean_delta_vs_direct_mean'})
    summary=summary.merge(clean,on=['method','beta','steps'],validate='many_to_one')
    summary['clean_loss_over_0_5pp']=summary.clean_delta_vs_direct_mean < -.005-1e-12
    direct=frame[['seed','sigma','direct_accuracy']].drop_duplicates()
    if direct.duplicated(['seed','sigma']).any():raise AssertionError('Methods did not receive identical direct predictions')
    direct=direct.groupby('sigma').direct_accuracy.agg(['mean','std','count']).reset_index()
    direct['std']=direct['std'].fillna(0.)
    return frame,summary,direct


def discover_source_run(expected_directory,*,source_run=None,active_run=None,search_roots=(),max_depth=4):
    """Find the intended saved run without picking a different trained model silently."""
    expected=Path(expected_directory).expanduser()
    if source_run:
        return dict(path=Path(source_run).expanduser().resolve(),reason='Explicit SOURCE_RUN override',candidates=[])
    def completed_comparison(path):
        try:
            m=json.loads((path/'manifest.json').read_text(encoding='utf8'));cfg=m['protocol']['config']
            return source_ready(m) and cfg['profile']=='full_v2_5ep' and cfg['epochs']==5 and cfg['seeds']==[0,1,2] and cfg['main_capacity']==8
        except (OSError,ValueError,KeyError,TypeError):return False
    if active_run:
        active=Path(active_run).expanduser().resolve()
        if completed_comparison(active):
            return dict(path=active,reason='Completed EXPERIMENT/REPORT from this notebook session',candidates=[])
    if (expected/'manifest.json').is_file():
        return dict(path=expected.resolve(),reason='Original saved run path',candidates=[])
    found=set();visited=set()
    for search_root in search_roots:
        root=Path(search_root).expanduser().resolve()
        if root in visited or not root.is_dir():continue
        visited.add(root)
        for directory,subdirs,filenames in os.walk(root,followlinks=False):
            path=Path(directory);depth=len(path.relative_to(root).parts)
            subdirs[:]=[d for d in subdirs if d not in ('queries','banks','plots','events','writes','.git','node_modules','MNIST')]
            if depth>=max_depth:subdirs.clear()
            if 'manifest.json' in filenames and completed_comparison(path):
                found.add(path.resolve());subdirs.clear()
    candidates=sorted(found,key=str)
    matching=[p for p in candidates if p.name==expected.name]
    if len(matching)==1:
        return dict(path=matching[0],reason='Original run ID found under a mounted report folder',candidates=candidates)
    return dict(path=expected.resolve(),reason='Original run not found; set SOURCE_RUN explicitly if you want to use a listed run',candidates=candidates)


def discover_data_directory(preferred,candidates=()):
    names=('train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte')
    for directory in (preferred,*candidates):
        if directory is None:continue
        path=Path(directory).expanduser().resolve()
        if all((path/'MNIST/raw'/name).is_file() for name in names):return path
    return Path(preferred).expanduser().resolve()


def audit_message(audit):
    if audit['ready']:return f"Saved run and dataset are available: {audit['run_directory']}"
    lines=[f"Saved run: {audit['run_directory']}",f"MNIST data: {audit['data_directory']}",audit['message'],'Missing files:']
    lines.extend('  '+p for p in audit['missing'])
    if audit.get('missing_artifacts'):
        lines.append('Restore the original run folder (including seed_<n>/model.pt and banks/), or set SOURCE_RUN to its actual location.')
        lines.append('A downloaded .ipynb preserves code and displayed outputs, but not these external model/bank files.')
        lines.append('If the old runtime files were lost and no backup exists, the original training/construction must be run again explicitly.')
    elif audit.get('missing_data'):
        lines.append('The saved models/banks are present. Point SOURCE_DATA to cached MNIST or download only the public MNIST dataset; retraining is unnecessary.')
    return '\n'.join(lines)


class FixedMemorySweep:
    def __init__(self,run_directory,data_dir,config=None,*,device='auto',resume=None,allow_smoke=False,data=None,output_root=None):
        self.run_dir=Path(run_directory).expanduser().resolve();self.data_dir=Path(data_dir)
        self.config=validate_sweep_config(default_sweep_config() if config is None else config)
        if device not in ('auto','cpu','cuda'):raise ValueError('Device must be auto, cpu, or cuda')
        if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
        self.device=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
        self.resume=Path(resume).resolve() if resume else None;self.allow_smoke=allow_smoke;self.injected=data
        self.output_root=Path(output_root).expanduser().resolve() if output_root is not None else None

    def audit(self):
        path=self.run_dir/'manifest.json'
        locations=dict(run_directory=str(self.run_dir),data_directory=str(self.data_dir))
        if not path.is_file():return dict(ready=False,missing=[str(path)],missing_artifacts=[str(path)],missing_data=[],
            message='No saved experiment manifest exists at this path. This sweep never trains or constructs banks.',**locations)
        self.original=json.loads(path.read_text(encoding='utf8'));self.cfg=self.original['protocol']['config']
        if not source_ready(self.original):raise ValueError('A completed comparison or a fully prepared frozen sweep source is required')
        smoke=self.cfg['profile'].startswith('smoke')
        if smoke and not self.allow_smoke:raise ValueError('Smoke fixtures are not research results')
        if not smoke and (self.cfg['profile']!='full_v2_5ep' or self.cfg['epochs']!=5 or self.cfg['seeds']!=[0,1,2]):
            raise ValueError('Use the original five-epoch, three-seed comparison')
        if self.cfg['main_capacity']!=8:raise ValueError('Original eight-per-digit banks required')
        required=[]
        for seed in self.cfg['seeds']:
            root=self.run_dir/f'seed_{seed}'
            names=['model.pt','model.json','embeddings.npz','embeddings.json','split_ids.npz']
            names += [f'banks/{method}_k8.{ext}' for method in METHODS for ext in ('npz','json')]
            required.extend(root/name for name in names)
        # Include committed dependencies such as training_history.json in the audit too.
        for path in list(required):
            if path.suffix=='.json' and path.is_file():
                meta=json.loads(path.read_text(encoding='utf8'))
                for name in meta.get('files',{}):
                    dependency=(path.parent/name).resolve()
                    if not dependency.is_relative_to(self.run_dir):raise ValueError('Committed dependency escapes the source run')
                    if dependency not in required:required.append(dependency)
        self.input_files={str(p.relative_to(self.run_dir)):file_hash(p) for p in required if p.is_file()}
        missing_artifacts=[str(p) for p in required if not p.is_file()]
        raw=[]
        if self.injected is None:
            raw=[self.data_dir/'MNIST/raw'/name for name in ('train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte')]
        missing_data=[str(p) for p in raw if not p.is_file()];missing=missing_artifacts+missing_data
        return dict(ready=not missing,missing=missing,missing_artifacts=missing_artifacts,missing_data=missing_data,
            message='Missing Gaussian query caches are extracted read-only from original checkpoints; no CNN training or bank rebuilding occurs.',**locations)

    def _prepare(self):
        a=self.audit()
        if not a['ready']:raise FileNotFoundError(audit_message(a))
        identity=implementation_identity()
        for key in ('runtime_sha256','reference_sha256'):
            if identity[key]!=self.original['protocol']['source'][key]:raise ValueError(f'Original helper/reference source changed: {key}')
        self.data=tuple(self.injected) if self.injected is not None else load_mnist(self.data_dir)
        if array_hash(*self.data)!=self.original['protocol']['data_sha256']:raise ValueError('Dataset fingerprint differs from the original run')
        self.config=validate_sweep_config(self.config)
        self.context=dict(config=deepcopy(self.config),original_config_sha256=digest(self.cfg),
            original_manifest_sha256=file_hash(self.run_dir/'manifest.json'),original_inputs=self.input_files,
            sweep_source_sha256=file_hash(__file__),current_source=identity,device=str(self.device),
            extension_identity=deepcopy(getattr(self,'extension_identity',None)),
            original_device=self.original['protocol']['resolved_device'])
        self.key=digest(self.context)
        if self.resume is None and self.output_root is not None:
            persistent=self.output_root/(getattr(self,'output_prefix','comparison')+'_'+self.key[:24])
            if (persistent/'manifest.json').is_file():self.resume=persistent
        if self.resume:
            self.output=self.resume
            self.manifest=json.loads((self.output/'manifest.json').read_text(encoding='utf8'))
            if self.manifest['context_sha256']!=self.key:raise ValueError('Resume configuration/source/device/input mismatch')
        else:
            self.output=(self.output_root/(getattr(self,'output_prefix','comparison')+'_'+self.key[:24]) if self.output_root is not None else
                self.run_dir/'beta_noise_step_comparison'/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]))
            self.output.mkdir(parents=True,exist_ok=False)
            self.manifest=dict(status='running',context_sha256=self.key,context=self.context,
                selection_performed=False,split='test',exploratory_comparison=True,
                source_role=self.original.get('source_role','original_completed_comparison'),
                comparisons='Every beta x sigma x depth x method; fixed original CNN and K=8 banks')
            atomic_json(self.output/'manifest.json',self.manifest)

    def _unchanged(self):
        if self.config!=self.context['config'] or digest(self.cfg)!=self.context['original_config_sha256']:raise ValueError('Sweep settings changed during execution')
        if file_hash(__file__)!=self.context['sweep_source_sha256']:raise ValueError('Sweep source changed during execution')
        if file_hash(self.run_dir/'manifest.json')!=self.context['original_manifest_sha256']:raise AssertionError('Original manifest changed')
        if any(file_hash(self.run_dir/p)!=sha for p,sha in self.input_files.items()):raise AssertionError('An original CNN, bank, or input changed')

    def _seed(self,seed):
        root=self.run_dir/f'seed_{seed}';ids=read_arrays(root/'split_ids.npz');train=read_arrays(root/'embeddings.npz')
        meta=verified_metadata(root/'model.json');verified_metadata(root/'embeddings.json')
        for split in ('train','val','test'):
            limit=len(self.data[3] if split=='test' else self.data[1]);index=ids[split]
            if not len(index) or not np.issubdtype(index.dtype,np.integer) or (index<0).any() or (index>=limit).any() or len(np.unique(index))!=len(index):raise ValueError('Invalid split IDs')
        if np.intersect1d(ids['train'],ids['val']).size:raise ValueError('Train/validation split overlap')
        key=digest(dict(protocol=self.original['protocol_sha256'],seed=seed,splits=array_hash(ids['train'],ids['val'],ids['test'])))
        if meta['cache_key']!=key:raise ValueError('Model/split/seed provenance mismatch')
        if not np.array_equal(train['source_ids'],ids['train']) or not np.array_equal(train['labels'],self.data[1][ids['train']].numpy()):raise ValueError('Training source labels do not match')
        if not np.allclose(train['center'],train['embeddings'].astype(float).mean(0),rtol=0,atol=1e-6):raise ValueError('Frozen center differs from original training mean')
        model=build_baseline_net(seed)
        checkpoint=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
        if checkpoint['selected_epoch']!=self.cfg['epochs']:raise ValueError('Original final-epoch checkpoint required')
        model.load_state_dict(checkpoint['model']);model.eval().requires_grad_(False).to(self.device)
        if state_hash(model)!=meta['model_sha256']:raise ValueError('Model checksum mismatch')
        banks={}
        for method in METHODS:
            verified_metadata(root/f'banks/{method}_k8.json');bank=read_arrays(root/f'banks/{method}_k8.npz')
            values=torch.from_numpy(bank['values']);labels=torch.from_numpy(bank['labels']);center=torch.from_numpy(train['center'])
            validate_bank(values,labels,center,8,10,self.cfg['epsilon'])
            if method!='kmeans':
                lookup={int(s):i for i,s in enumerate(ids['train'])}
                positions=np.array([lookup[int(s)] for s in bank['source_ids']])
                if not np.array_equal(bank['values'],train['embeddings'][positions]) or not np.array_equal(bank['labels'],train['labels'][positions]):raise ValueError('Stored exemplar/source mismatch')
            elif not np.all(bank['source_ids']==-1):raise ValueError('Centroids must not claim exemplar source IDs')
            banks[method]=dict(values=values.to(self.device),center=center.to(self.device))
        return dict(seed=seed,root=root,ids=ids,model=model,model_hash=meta['model_sha256'],key=key,banks=banks)

    def _queries(self,p,sigma):
        kind='clean' if sigma==0 else 'gaussian'
        key=digest(dict(seed_key=p['key'],model=p['model_hash'],split='test',kind=kind,level=sigma,stream=0))
        name=f'test_{kind}_{float(sigma):g}'
        original=p['root']/f'queries/{name}.json';cached=self.output/f'queries/seed_{p["seed"]}/{name}.json'
        path=original if original.exists() else cached
        if path.exists():
            meta=verified_metadata(path)
            if meta['cache_key']!=key:raise ValueError('Query cache/model/split/corruption mismatch')
            z=read_arrays(path.with_suffix('.npz'))['embeddings']
        else:
            images=self.data[2][p['ids']['test']]
            if sigma!=0:
                gen=torch.Generator().manual_seed(corruption_seed(p['seed'],'gaussian',sigma,stream=0))
                images=corrupt_images(images,'gaussian',sigma,gen)
            z=encode(p['model'].encoder,images,batch_size=self.cfg['eval_batch_size'],device=self.device).numpy()
            atomic_npz(cached.with_suffix('.npz'),embeddings=z)
            atomic_json(cached,dict(cache_key=key,files={cached.with_suffix('.npz').name:file_hash(cached.with_suffix('.npz'))}))
        if z.shape!=(len(p['ids']['test']),64) or not np.isfinite(z).all():raise ValueError('Invalid test embeddings')
        return z,self.data[3][p['ids']['test']].numpy()

    @torch.no_grad()
    def _condition(self,p,sigma):
        z,labels=self._queries(p,sigma);model=p['model'];batch=self.cfg['eval_batch_size']
        direct=[]
        for start in range(0,len(z),batch):
            logits=model.head(torch.from_numpy(z[start:start+batch]).to(self.device))
            if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite direct classifier output')
            direct.append(logits.argmax(1).cpu().numpy())
        direct=np.concatenate(direct)
        direct_accuracy=float((direct==labels).mean());rows=[]
        for method,bank in p['banks'].items():
            for beta in self.config['betas']:
                predictions={step:[] for step in self.config['steps']}
                for start in range(0,len(z),batch):
                    trace=retrieval_trace(torch.from_numpy(z[start:start+batch]).to(self.device),bank['values'],bank['center'],beta,self.config['steps'],self.cfg['epsilon'])
                    for step,state in trace.items():
                        logits=model.head(state)
                        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite classifier output')
                        predictions[step].append(logits.argmax(1).cpu().numpy())
                for step,parts in predictions.items():
                    rows.append(dict(seed=p['seed'],sigma=float(sigma),method=method,beta=float(beta),steps=step,
                        direct_accuracy=direct_accuracy,**paired_metrics(np.concatenate(parts),direct,labels)))
        return rows

    def run(self):
        audit=self.audit()
        if not audit['ready']:raise FileNotFoundError(audit_message(audit))
        with diagnostic_context(self.cfg['threads']):
            self._prepare()
            try:
                rows=[]
                for seed in self.cfg['seeds']:
                    p=None
                    for sigma in self.config['gaussian_sigmas']:
                        chunk=self.output/f'conditions/seed_{seed}_sigma_{sigma:g}.json'
                        if chunk.exists():
                            saved=json.loads(chunk.read_text(encoding='utf8'))
                            if saved['context_sha256']!=self.key or saved['seed']!=seed or saved['sigma']!=sigma or saved['rows_sha256']!=digest(saved['rows']):raise ValueError('Incompatible or corrupted sweep chunk')
                            current=saved['rows']
                        else:
                            if p is None:p=self._seed(seed)
                            current=self._condition(p,sigma)
                            atomic_json(chunk,dict(context_sha256=self.key,seed=seed,sigma=sigma,rows=current,rows_sha256=digest(current)))
                        rows.extend(current)
                        print(f'seed {seed}, Gaussian {sigma:g}: all beta/depth/method combinations reported',flush=True)
                    if p is not None and state_hash(p['model'])!=p['model_hash']:raise AssertionError('Frozen CNN changed')
                    del p
                expected=len(self.cfg['seeds'])*len(METHODS)*len(self.config['betas'])*len(self.config['steps'])*len(self.config['gaussian_sigmas'])
                if len(rows)!=expected:raise AssertionError('The sweep did not cover the full cross product')
                frame,summary,direct=summarize_sweep(rows)
                frame.to_csv(self.output/'per_seed.csv',index=False);summary.to_csv(self.output/'summary.csv',index=False);direct.to_csv(self.output/'direct_cnn.csv',index=False)
                report=dict(root=self.output,per_seed=frame,summary=summary,direct=direct,config=deepcopy(self.config))
                report['figures']=comparison_figures(report)
                self._unchanged()
                self.manifest.update(status='complete',read_only_verified=True,selection_performed=False,
                    row_count=len(frame),summary_row_count=len(summary),files={p.relative_to(self.output).as_posix():file_hash(p) for p in self.output.rglob('*') if p.is_file() and p.name!='manifest.json'})
                atomic_json(self.output/'manifest.json',self.manifest)
                return report
            except Exception as error:
                self.manifest.update(status='failed',error_type=type(error).__name__,error=str(error))
                atomic_json(self.output/'manifest.json',self.manifest)
                raise


def comparison_figures(report):
    import matplotlib.pyplot as plt
    from fh_reports import NAMES,COLORS
    plots=report['root']/'plots';plots.mkdir(exist_ok=True)
    summary=report['summary'];sigmas=[s for s in report['config']['gaussian_sigmas'] if s!=0];paths=[]
    for depth in report['config']['steps']:
        columns=min(2,len(sigmas));nrows=math.ceil(len(sigmas)/columns)
        fig,axes=plt.subplots(nrows,columns,figsize=(12,4*nrows),squeeze=False,layout='constrained')
        for ax,sigma in zip(axes.flat,sigmas):
            part=summary[summary.steps.eq(depth)&summary.sigma.eq(sigma)]
            for method in METHODS:
                points=part[part.method.eq(method)].sort_values('beta')
                x=points.beta.to_numpy(float);mean=100*points.accuracy_mean.to_numpy(float);sd=100*points.accuracy_sd.to_numpy(float)
                ax.plot(x,mean,marker='o',color=COLORS[method],label=NAMES[method])
                if points.seed_count.min()>1:ax.fill_between(x,mean-sd,mean+sd,alpha=.12,color=COLORS[method])
            direct=report['direct'][report['direct'].sigma.eq(sigma)].iloc[0]
            ax.axhline(100*direct['mean'],ls='--',color='black',label='Direct CNN')
            ax.set(xscale='log',xticks=report['config']['betas'],xticklabels=[f'{b:g}' for b in report['config']['betas']],
                   ylim=(0,100),xlabel='Beta (log scale)',ylabel='Test accuracy (%)',title=f'Gaussian sigma {sigma:g}')
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(sigmas):]:ax.axis('off')
        axes.flat[0].legend(fontsize=9)
        smoke='SMOKE FIXTURE ONLY | ' if report['per_seed'].seed.nunique()<3 else ''
        fig.suptitle(smoke+f'{depth} retrieval step(s): all four memory methods, eight memories/digit\nShading: sample seed SD; dashed line: direct CNN. No setting is selected.')
        path=plots/f'accuracy_steps_{depth}.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(path)
    return paths


def run_sweep_checks():
    q=torch.tensor([[1.,2.],[-1.,1.]]);m=torch.tensor([[1.,0.],[0.,2.],[-2.,-1.]]);c=torch.tensor([.1,.3])
    states=retrieval_trace(q,m,c,20.,[1,2,3,4],1e-8);expected=q.clone()
    for step in (1,2,3,4):
        a=torch.nn.functional.normalize(expected-c,dim=1);b=torch.nn.functional.normalize(m-c,dim=1)
        expected=torch.softmax(20.*(a @ b.T),dim=1) @ m
        torch.testing.assert_close(states[step],expected,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(states[1],retrieve(q,m,c,20.),rtol=0,atol=0)
    counts=paired_metrics([0,0,2,0],[1,1,2,3],[0,1,2,3])
    assert counts['helped']==1 and counts['harmed']==2 and counts['delta_vs_direct']==-.25
    cfg=validate_sweep_config(default_sweep_config())
    assert len(METHODS)*len(cfg['betas'])*len(cfg['steps'])*4==256
    return ['One step matches the original raw-memory retrieval exactly',
            'Steps 1/2/3/4 agree with independently repeated centered cosine updates',
            'Helped minus harmed matches the direct-CNN accuracy difference',
            '256 noisy method/beta/depth/sigma combinations; none filtered or selected']
