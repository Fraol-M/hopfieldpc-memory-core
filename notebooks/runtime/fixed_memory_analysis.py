"""Read-only investigations of a completed fixed-memory run. Never trains or builds banks."""
from itertools import combinations
from pathlib import Path
from datetime import datetime, timezone
import json
import uuid
import importlib.metadata
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from fh_common import (METHODS, FAMILIES, GRIDS, EPSILON, REFERENCE_ROOT, retrieve, paired_metrics,
    build_baseline_net, corrupt_images, corruption_seed, load_mnist, array_hash, state_hash,
    digest, file_hash, atomic_json, atomic_npz, implementation_identity, robust_auc)


def recovery_metrics(clean, noisy, retrieved, center, epsilon=EPSILON):
    arrays=[np.asarray(v,dtype=np.float64) for v in (clean,noisy,retrieved)]
    clean,noisy,retrieved=arrays;center=np.asarray(center,dtype=np.float64)
    if clean.ndim!=2 or clean.shape!=noisy.shape or clean.shape!=retrieved.shape or center.shape!=(clean.shape[1],) or not len(clean):
        raise ValueError('Recovery needs aligned nonempty [N,D] clean/noisy/retrieved vectors and [D] center')
    if not all(np.isfinite(v).all() for v in [*arrays,center]):raise ValueError('Nonfinite recovery input')
    def cosine(a,b):
        return np.einsum('ij,ij->i',a,b)/(np.maximum(np.linalg.norm(a,axis=1),epsilon)*np.maximum(np.linalg.norm(b,axis=1),epsilon))
    before=np.linalg.norm(noisy-clean,axis=1);after=np.linalg.norm(retrieved-clean,axis=1)
    raw_before=cosine(noisy,clean);raw_after=cosine(retrieved,clean)
    centered_before=cosine(noisy-center,clean-center);centered_after=cosine(retrieved-center,clean-center)
    return dict(distance_before=before,distance_after=after,distance_delta=before-after,
                raw_cosine_before=raw_before,raw_cosine_after=raw_after,raw_cosine_delta=raw_after-raw_before,
                centered_cosine_before=centered_before,centered_cosine_after=centered_after,
                centered_cosine_delta=centered_after-centered_before,
                zero_centered_clean=(np.linalg.norm(clean-center,axis=1)<=epsilon))


def attention_metrics(class_mass, predictions, labels):
    mass=np.asarray(class_mass,dtype=np.float64);pred=np.asarray(predictions);labels=np.asarray(labels)
    if mass.ndim!=2 or pred.shape!=labels.shape or labels.shape!=(len(mass),) or not len(labels):raise ValueError('Unaligned attention analysis')
    if not np.isfinite(mass).all() or (mass < -1e-6).any() or not np.allclose(mass.sum(1),1,atol=1e-5):raise ValueError('Class attention must be a probability distribution')
    if (labels<0).any() or (labels>=mass.shape[1]).any() or (pred<0).any() or (pred>=mass.shape[1]).any():raise ValueError('Invalid analysis labels')
    true=mass[np.arange(len(mass)),labels]
    other=mass.copy();other[np.arange(len(mass)),labels]=-np.inf
    return dict(true_class_attention=true,other_class_attention=mass.sum(1)-true,
                predicted_class_attention=mass[np.arange(len(mass)),pred],
                true_competitor_margin=true-other.max(1))


def prediction_agreement(first,second):
    a,b=np.asarray(first),np.asarray(second)
    if a.ndim!=1 or a.shape!=b.shape or not len(a):raise ValueError('Agreement needs aligned nonempty prediction vectors')
    same=int((a==b).sum());changed=len(a)-same
    return dict(evaluated=len(a),identical=same,changed=changed,
                agreement_percent=100*same/len(a),changed_percent=100*changed/len(a))


def outcome_metrics(hop,direct,labels):
    values=paired_metrics(hop,direct,labels);n=values['evaluated']
    for key in ('helped','harmed','both_correct','both_wrong'):values[key+'_percent']=100*values[key]/n
    wrong=values['helped']+values['both_wrong'];correct=n-wrong
    values.update(direct_wrong=wrong,direct_correct=correct,net_corrected=values['helped']-values['harmed'],
        corrected_wrong_percent=100*values['helped']/wrong if wrong else None,
        damaged_correct_percent=100*values['harmed']/correct if correct else None)
    if sum(values[k] for k in ('helped','harmed','both_correct','both_wrong'))!=n:raise AssertionError('Outcome denominators disagree')
    return values


def run_analysis_checks():
    clean=np.array([[1.,0.],[0.,1.]])
    recovery=recovery_metrics(clean,np.array([[0.,0.],[0.,2.]]),clean,np.zeros(2))
    np.testing.assert_allclose(recovery['distance_before'],[1,1])
    np.testing.assert_allclose(recovery['distance_after'],[0,0])
    np.testing.assert_allclose(recovery['centered_cosine_delta'],[1,0])
    mass=attention_metrics(np.array([[.7,.2,.1],[.1,.6,.3]]),np.array([1,2]),np.array([0,1]))
    np.testing.assert_allclose(mass['true_class_attention'],[.7,.6])
    np.testing.assert_allclose(mass['other_class_attention'],[.3,.4])
    np.testing.assert_allclose(mass['predicted_class_attention'],[.2,.3])
    np.testing.assert_allclose(mass['true_competitor_margin'],[.5,.3])
    counts=outcome_metrics([0,0,2,0],[1,1,2,3],[0,1,2,3])
    assert [counts[k] for k in ('helped','harmed','both_correct','both_wrong')]==[1,2,1,0]
    assert counts['delta_vs_direct']==-.25
    agreement=prediction_agreement([0,1,2,3],[0,2,2,1])
    assert agreement['identical']==2 and agreement['changed']==2 and agreement['agreement_percent']==50.
    return ['Paired raw-L2 and centered-cosine feature recovery',
            'True/other/predicted class attention and strongest competitor margin',
            'Helped/harmed counts, all denominators, and exact accuracy identity',
            'K=1/K=8 agreement and changed percentages sum to 100%']


def correlation(first,second):
    a,b=np.asarray(first,dtype=float),np.asarray(second,dtype=float)
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>1e-12 and np.std(b)>1e-12 else None


def aggregate(frame,groups,metrics):
    rows=[]
    for key,part in frame.groupby(groups,sort=False,dropna=False):
        key=key if isinstance(key,tuple) else (key,);row=dict(zip(groups,key))
        for metric in metrics:
            values=part[metric].dropna().to_numpy(dtype=float)
            row[metric+'_mean']=float(values.mean()) if len(values) else np.nan
            row[metric+'_sd']=float(values.std(ddof=1)) if len(values)>1 else (0. if len(values) else np.nan)
        row['seed_count']=part.seed.nunique();rows.append(row)
    return pd.DataFrame(rows)


def load_arrays(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in data.files}


def verify_metadata(path):
    meta=json.loads(Path(path).read_text())
    for name,checksum in meta.get('files',{}).items():
        target=Path(path).parent/name
        if not target.is_file() or file_hash(target)!=checksum:raise ValueError(f'Missing or corrupted committed input: {target}')
    return meta


class RetrievalAnalysis:
    def __init__(self,run_directory,data_dir,device='auto',*,allow_smoke=False,data=None):
        self.run_dir=Path(run_directory).expanduser().resolve();self.data_dir=Path(data_dir)
        self.device=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
        self.allow_smoke=allow_smoke;self.injected_data=data
        self.manifest=None;self.cfg=None

    def audit(self):
        missing=[]
        path=self.run_dir/'manifest.json'
        if not path.is_file():return dict(ready=False,missing=[str(path)],instructions='Locate the ORIGINAL completed run folder. A rendered .ipynb does not contain its checkpoints or arrays. No training or bank construction will be started.')
        self.manifest=json.loads(path.read_text());self.cfg=self.manifest['protocol']['config']
        if self.manifest['status']!='complete':raise ValueError('Analysis requires a completed original comparison')
        smoke=self.cfg['profile'].startswith('smoke')
        if smoke and not self.allow_smoke:raise ValueError('Refusing a smoke run as research evidence; explicit test-only allow_smoke is required')
        if not smoke and (self.cfg['profile']!='full_v2_5ep' or self.cfg['epochs']!=5 or self.cfg['seeds']!=[0,1,2]):raise ValueError('This investigation requires the original five-epoch, three-seed run')
        if self.cfg['main_capacity']!=8 or self.cfg['main_beta']!=20 or self.cfg['capacities']!=[1,4,8,16]:raise ValueError('Original main settings or capacity grid differ')
        self.conditions=[('clean',0.)]+[(f,l) for f in FAMILIES for l in GRIDS[f] if l!=0]
        for seed in self.cfg['seeds']:
            root=self.run_dir/f'seed_{seed}'
            required=['model.pt','model.json','embeddings.npz','embeddings.json','split_ids.npz','metrics.json','evaluation.json']
            required += [f'banks/{method}_k{k}.{ext}' for method in METHODS for k in self.cfg['capacities'] for ext in ('npz','json')]
            required += [f'queries/test_{kind}_{float(level):g}.{ext}' for kind,level in self.conditions for ext in ('npz','json')]
            required += [f'predictions/{kind}_{float(level):g}.npz' for kind,level in self.conditions]
            missing += [str(root/name) for name in required if not (root/name).is_file()]
        if self.injected_data is None:
            required_raw=['train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte']
            missing += [str(self.data_dir/'MNIST/raw'/name) for name in required_raw if not (self.data_dir/'MNIST/raw'/name).is_file()]
        instructions=('Restore model.pt and committed bank files from the original run; exact feature/bank state cannot be recovered from tables. '
            'Missing query embeddings/predictions can be re-extracted read-only with the SAME saved checkpoint, splits and corruption seeds; '
            'missing training embeddings can be re-extracted with that checkpoint. Restore split IDs from the original seed, not a different split. '
            'Missing raw MNIST files need only the official data download. This section does none of these automatically and never retrains or reconstructs banks.')
        return dict(ready=not missing,missing=missing,instructions=instructions)

    def _seed(self,seed):
        root=self.run_dir/f'seed_{seed}';cfg=self.cfg
        model_meta=verify_metadata(root/'model.json');verify_metadata(root/'embeddings.json')
        verify_metadata(root/'evaluation.json')
        arrays=load_arrays(root/'embeddings.npz');ids=load_arrays(root/'split_ids.npz')
        metrics=json.loads((root/'metrics.json').read_text())
        split_hash=array_hash(ids['train'],ids['val'],ids['test'])
        if metrics['split_sha256']!=split_hash or model_meta['cache_key']!=digest(dict(protocol=self.manifest['protocol_sha256'],seed=seed,splits=split_hash)):
            raise ValueError('Original split IDs or seed/checkpoint identity changed')
        if arrays['embeddings'].shape!=(len(ids['train']),64):raise ValueError('Training embedding shape is incompatible')
        if not np.array_equal(arrays['source_ids'],ids['train']) or not np.array_equal(arrays['labels'],self.data[1][ids['train']].numpy()):raise ValueError('Training source/label provenance mismatch')
        if not np.allclose(arrays['center'],arrays['embeddings'].astype(float).mean(0),atol=1e-6):raise ValueError('Frozen center is not the final training mean')
        if len(np.unique(ids['test']))!=len(ids['test']) or (not self.allow_smoke and len(ids['test'])!=10000):raise ValueError('Incomplete or duplicate test IDs')
        with torch.random.fork_rng(devices=[]):model=build_baseline_net(seed)
        checkpoint=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
        if checkpoint['selected_epoch']!=cfg['epochs']:raise ValueError('Not the original final epoch checkpoint')
        model.load_state_dict(checkpoint['model']);model.eval().requires_grad_(False).to(self.device)
        expected=model_meta['model_sha256']
        if state_hash(model)!=expected or metrics['model_sha256']!=expected:raise ValueError('Model identity mismatch')
        banks={}
        for k in cfg['capacities']:
            for method in METHODS:
                meta=verify_metadata(root/f'banks/{method}_k{k}.json')
                bank=load_arrays(root/f'banks/{method}_k{k}.npz')
                labels=bank['labels'];values=bank['values']
                if values.shape!=(10*k,64) or not np.array_equal(np.bincount(labels,minlength=10),np.full(10,k)):raise ValueError('Invalid frozen bank count/labels')
                if method!='kmeans':
                    lookup={int(v):i for i,v in enumerate(arrays['source_ids'])}
                    if any(int(v) not in lookup for v in bank['source_ids']):raise ValueError('Exemplar ID is outside training split')
                    positions=np.asarray([lookup[int(v)] for v in bank['source_ids']])
                    if not np.array_equal(values,arrays['embeddings'][positions]) or not np.array_equal(labels,arrays['labels'][positions]):raise ValueError('Stored memory labels do not match their source indices')
                elif not (bank['source_ids']==-1).all():raise ValueError('Synthetic centroids must not claim source images')
                bank['center']=arrays['center'];banks[(method,k)]=bank
        return dict(seed=seed,root=root,model=model,model_hash=expected,arrays=arrays,ids=ids,metrics=metrics,
                    banks=banks,labels=self.data[3][ids['test']].numpy(),model_key=model_meta['cache_key'])

    def _queries(self,p,kind,level):
        path=p['root']/f'queries/test_{kind}_{float(level):g}.json'
        meta=verify_metadata(path)
        expected=digest(dict(seed_key=p['model_key'],model=p['model_hash'],split='test',kind=kind,level=level,stream=0))
        if meta['cache_key']!=expected:raise ValueError('Query cache does not belong to this test split/model/corruption')
        values=load_arrays(path.with_suffix('.npz'))['embeddings']
        if values.shape!=(len(p['labels']),64) or not np.isfinite(values).all():raise ValueError('Invalid test query shape/values')
        return values

    @torch.no_grad()
    def _readout(self,model,queries,bank,return_vectors=False):
        values=torch.from_numpy(bank['values']).to(self.device);center=torch.from_numpy(bank['center']).to(self.device)
        targets=torch.from_numpy(bank['labels']).to(self.device)
        routing=F.one_hot(targets,num_classes=10).to(values.dtype)
        memory_logits=model.head(values);preds=[];masses=[];retrieved=[];linearity_error=0.
        for start in range(0,len(queries),self.cfg['eval_batch_size']):
            q=torch.from_numpy(queries[start:start+self.cfg['eval_batch_size']]).to(self.device)
            result,weights=retrieve(q,values,center,20.,self.cfg['epsilon'],return_attention=True)
            logits=model.head(result)
            if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite diagnostic classifier logits')
            error=float((logits-weights @ memory_logits).abs().max())
            linearity_error=max(linearity_error,error)
            if error>1e-3:raise AssertionError('Affine classifier mixture identity failed')
            preds.append(logits.argmax(1).cpu().numpy());masses.append((weights @ routing).cpu().numpy())
            if return_vectors:retrieved.append(result.cpu().numpy())
        return np.concatenate(preds),np.concatenate(masses),np.concatenate(retrieved) if return_vectors else None,linearity_error

    def _memory_rows(self,p):
        rows=[]
        quality={r['method']:r for r in p['metrics']['memory_quality']}
        for method in METHODS:
            bank=p['banks'][(method,8)];values=bank['values'];targets=bank['labels']
            with torch.no_grad():pred=p['model'].head(torch.from_numpy(values).to(self.device)).argmax(1).cpu().numpy()
            percentiles=[]
            for c in range(10):
                train=p['arrays']['embeddings'][p['arrays']['labels']==c].astype(float)
                mean=train.mean(0);distances=np.sort(np.linalg.norm(train-mean,axis=1))
                for j in np.flatnonzero(targets==c):
                    distance=float(np.linalg.norm(values[j]-mean));percentile=100*np.searchsorted(distances,distance,side='right')/len(train)
                    percentiles.append(percentile)
                    rows.append(dict(seed=p['seed'],method=method,entry=j,label=c,prediction=int(pred[j]),correct=bool(pred[j]==c),
                        source_id=int(bank['source_ids'][j]),vector_kind='synthetic_centroid' if method=='kmeans' else 'training_exemplar',
                        class_mean_distance=distance,class_distance_percentile=percentile))
            current=quality[method]
            self.quality.append(dict(seed=p['seed'],method=method,memory_classification_percent=100*float((pred==targets).mean()),
                mean_class_distance_percentile=float(np.mean(percentiles)),mean_nearest_euclidean=current['mean_nearest_euclidean'],
                covering_radius=current['covering_radius'],mean_matching_error=current['mean_matching_error']))
        return rows

    def _example_images(self,p,method,kind,level,pred,direct):
        # Fixed conditions, deterministic first original ID. These are illustrative outcome selections, not a representative sample.
        if p['seed']!=self.cfg['diagnostic_seed'] or (kind,level) not in [('gaussian',.5),('salt_pepper',.2),('occlusion',10)]:return
        labels=p['labels'];ids=p['ids']['test']
        for direction,mask in [('helped',(direct!=labels)&(pred==labels)),('harmed',(direct==labels)&(pred!=labels))]:
            key=(method,direction)
            if key in self.example_keys or not mask.any():continue
            position=int(np.flatnonzero(mask)[np.argmin(ids[mask])])
            if (kind,level) not in self.noise_images:
                generator=torch.Generator().manual_seed(corruption_seed(p['seed'],kind,level,stream=0))
                images=self.data[2][p['ids']['test']]
                self.noise_images[(kind,level)]=corrupt_images(images,kind,level,generator)
            self.examples.append(dict(seed=p['seed'],method=method,direction=direction,kind=kind,level=level,
                position=position,source_id=int(ids[position]),label=int(labels[position]),direct=int(direct[position]),prediction=int(pred[position])))
            self.example_pixels.append(self.noise_images[(kind,level)][position].numpy());self.example_keys.add(key)

    def _seed_analysis(self,p):
        clean=self._queries(p,'clean',0.);labels=p['labels'];seed=p['seed'];n=len(labels)
        bank_hash={key:array_hash(b['values'],b['labels'],b['center'],b['source_ids']) for key,b in p['banks'].items()}
        self.memories+=self._memory_rows(p)
        for kind,level in self.conditions:
            noisy=self._queries(p,kind,level)
            saved=load_arrays(p['root']/f'predictions/{kind}_{float(level):g}.npz')
            if not np.array_equal(saved['source_ids'],p['ids']['test']) or not np.array_equal(saved['labels'],labels):raise ValueError('Clean/noisy predictions are not paired with the original test IDs/labels')
            direct=saved['direct'];main_predictions={}
            # Verify the direct head too, without extracting embeddings or touching training.
            with torch.no_grad():
                verified=np.concatenate([p['model'].head(torch.from_numpy(noisy[i:i+self.cfg['eval_batch_size']]).to(self.device)).argmax(1).cpu().numpy()
                                         for i in range(0,n,self.cfg['eval_batch_size'])])
            if not np.array_equal(verified,direct):raise ValueError('Cached direct predictions differ on this device/environment; use the original compatible runtime')
            for method in METHODS:
                by_capacity={}
                for k in self.cfg['capacities']:
                    bank=p['banks'][(method,k)]
                    pred,mass,retrieved,linearity=self._readout(p['model'],noisy,bank,k==8)
                    key=f'{method}_k{k}_beta20'
                    if not np.array_equal(pred,saved[key]):raise ValueError(f'Cached {key} predictions differ on this runtime; original experiment was not changed. Use the compatible original runtime.')
                    att=attention_metrics(mass,pred,labels)
                    outcomes=outcome_metrics(pred,direct,labels)
                    self.capacity.append(dict(seed=seed,method=method,k=k,kind=kind,level=level,accuracy=outcomes['accuracy'],
                                              evaluated=n,mean_correct_class_attention=float(att['true_class_attention'].mean())))
                    by_capacity[k]=pred
                    if k==8:
                        if method+'_class_attention' in saved:np.testing.assert_allclose(mass,saved[method+'_class_attention'],atol=1e-5)
                        recovery=recovery_metrics(clean,noisy,retrieved,bank['center'],self.cfg['epsilon'])
                        changes=(pred==labels).astype(int)-(direct==labels).astype(int)
                        row=dict(seed=seed,method=method,kind=kind,level=level,**outcomes,
                            **{name:float(values.mean()) for name,values in recovery.items()},
                            distance_improved_percent=100*float((recovery['distance_delta']>1e-8).mean()),
                            centered_cosine_improved_percent=100*float((recovery['centered_cosine_delta']>1e-8).mean()),
                            recovery_prediction_gain_correlation=correlation(recovery['distance_delta'],changes),
                            affine_logit_max_error=linearity,
                            **{name+'_mean':float(values.mean()) for name,values in att.items()})
                        for direction,mask in [('helped',changes==1),('harmed',changes==-1)]:
                            row['distance_delta_'+direction]=float(recovery['distance_delta'][mask].mean()) if mask.any() else None
                        self.recovery.append(row);main_predictions[method]=pred
                        dest=self.output/f'per_example/seed_{seed}/{method}_{kind}_{float(level):g}.npz'
                        atomic_npz(dest,source_ids=p['ids']['test'],labels=labels,direct=direct,prediction=pred,
                                   **recovery,**att)
                        self._example_images(p,method,kind,level,pred,direct)
                self.agreement.append(dict(seed=seed,method=method,kind=kind,level=level,
                                            **prediction_agreement(by_capacity[1],by_capacity[8])))
            for a,b in combinations(METHODS,2):
                self.pairwise.append(dict(seed=seed,method_a=a,method_b=b,kind=kind,level=level,
                                          **prediction_agreement(main_predictions[a],main_predictions[b])))
            print(f'Analysis seed {seed}: {kind} {level:g}; all methods/capacities matched cached predictions',flush=True)
        if state_hash(p['model'])!=p['model_hash'] or any(v.requires_grad for v in p['model'].parameters()):raise AssertionError('Analysis changed the frozen CNN')
        if any(array_hash(b['values'],b['labels'],b['center'],b['source_ids'])!=bank_hash[k] for k,b in p['banks'].items()):raise AssertionError('Analysis changed a frozen bank')
        self.noise_images.clear()

    def run(self):
        # Diagnostic setup/model construction must not advance the caller's RNG streams.
        python_state=random.getstate(); numpy_state=np.random.get_state()
        threads=torch.get_num_threads()
        devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        try:
            with torch.random.fork_rng(devices=devices):
                return self._run()
        finally:
            random.setstate(python_state);np.random.set_state(numpy_state)
            torch.set_num_threads(threads)

    def _run(self):
        audit=self.audit()
        if not audit['ready']:raise FileNotFoundError(audit['instructions']+'\nMissing:\n'+'\n'.join(audit['missing']))
        torch.set_num_threads(self.cfg['threads'])
        identity=implementation_identity();original=self.manifest['protocol']['source']
        for key in ('runtime_sha256','reference_sha256'):
            if identity[key]!=original[key]:raise ValueError(f'Original comparison implementation changed ({key}). Run the original helper definitions embedded in this notebook.')
        self.data=tuple(self.injected_data) if self.injected_data is not None else load_mnist(self.data_dir)
        if array_hash(*self.data)!=self.manifest['protocol']['data_sha256']:raise ValueError('Dataset fingerprint differs from original run')
        self.output=self.run_dir/'retrieval_memory_analysis'/(datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        self.output.mkdir(parents=True,exist_ok=False)
        self.recovery=[];self.capacity=[];self.agreement=[];self.pairwise=[];self.memories=[];self.quality=[]
        self.examples=[];self.example_pixels=[];self.example_keys=set();self.noise_images={}
        analysis=dict(status='running',source_run=str(self.run_dir),original_run_manifest_sha256=file_hash(self.run_dir/'manifest.json'),
            analysis_source_sha256=file_hash(__file__),seeds=self.cfg['seeds'],profile=self.cfg['profile'],device=str(self.device),
            original_device=self.manifest['protocol']['resolved_device'],versions=identity['versions'],original_versions=original['versions'],
            epsilon=self.cfg['epsilon'],improvement_tolerance=1e-8,examples='first original ID per method/direction at fixed conditions; illustrative, not random sample',
            geometry='raw L2; raw cosine; centered cosine using each frozen final training center',read_only_verified=False)
        atomic_json(self.output/'manifest.json',analysis)
        try:
            for seed in self.cfg['seeds']:
                p=self._seed(seed);self._seed_analysis(p)
                if seed==self.cfg['diagnostic_seed']:
                    self.training_images=p['ids']['train'] # source namespace is official training, never test
                del p
            tables=self._tables()
            if self.examples:atomic_npz(self.output/'examples.npz',images=np.stack(self.example_pixels))
            atomic_json(self.output/'examples.json',self.examples)
            report=make_analysis_report(self,tables)
            analysis.update(status='complete',read_only_verified=True,files=report['files'])
            atomic_json(self.output/'manifest.json',analysis)
            return report
        except Exception as exc:
            analysis.update(status='failed',error_type=type(exc).__name__,error=str(exc))
            atomic_json(self.output/'manifest.json',analysis);raise

    def _tables(self):
        recovery=pd.DataFrame(self.recovery);capacity=pd.DataFrame(self.capacity)
        auc=[]
        for (seed,method,k),part in capacity.groupby(['seed','method','k'],sort=False):
            clean=part[part.kind.eq('clean')].iloc[0]
            row=dict(seed=seed,method=method,k=k,clean_accuracy=clean.accuracy,
                     clean_correct_class_attention=clean.mean_correct_class_attention)
            for family in FAMILIES:
                curve=[float(clean.accuracy) if level==0 else float(part[part.kind.eq(family)&part.level.eq(level)].iloc[0].accuracy) for level in GRIDS[family]]
                row[family+'_auc']=float(robust_auc(GRIDS[family],curve))
                row[family+'_mean_correct_class_attention']=float(part[part.kind.eq(family)].mean_correct_class_attention.mean())
            auc.append(row)
        auc=pd.DataFrame(auc)
        for family in FAMILIES:
            baseline=auc[auc.k.eq(1)][['seed','method',family+'_auc']].rename(columns={family+'_auc':'baseline'})
            auc=auc.merge(baseline,on=['seed','method'],validate='many_to_one')
            auc[family+'_delta_auc_vs_k1']=auc[family+'_auc']-auc['baseline'];auc=auc.drop(columns='baseline')
        tables=dict(recovery_per_seed=recovery,capacity_per_condition=capacity,capacity_per_seed=auc,
            agreement_k1_k8=pd.DataFrame(self.agreement),pairwise_method_agreement=pd.DataFrame(self.pairwise),
            memory_entries=pd.DataFrame(self.memories),memory_quality_per_seed=pd.DataFrame(self.quality))
        # Keep optional metrics present even when every value is unavailable (e.g. no CNN errors).
        numeric=[c for c in recovery.columns if c not in ('seed','level','method','kind')]
        for column in numeric:recovery[column]=pd.to_numeric(recovery[column],errors='raise')
        tables['recovery_summary']=aggregate(recovery,['method','kind','level'],numeric)
        capmetrics=[c for c in auc.select_dtypes(include='number').columns if c not in ('seed','k')]
        tables['capacity_summary']=aggregate(auc,['method','k'],capmetrics)
        tables['memory_quality_summary']=aggregate(tables['memory_quality_per_seed'],['method'],
            ['memory_classification_percent','mean_class_distance_percentile','mean_nearest_euclidean','covering_radius','mean_matching_error'])
        for name in ('agreement_k1_k8','pairwise_method_agreement'):
            groups=['method','kind','level'] if name=='agreement_k1_k8' else ['method_a','method_b','kind','level']
            tables[name+'_summary']=aggregate(tables[name],groups,['agreement_percent','changed_percent'])
        for name,frame in tables.items():frame.to_csv(self.output/(name+'.csv'),index=False)
        return tables


def analysis_conclusions(tables,cfg):
    r=tables['recovery_per_seed'];cap=tables['capacity_per_seed'];quality=tables['memory_quality_per_seed']
    pair=tables['pairwise_method_agreement'];agreement=tables['agreement_k1_k8']
    text=[]
    if cfg['profile'].startswith('smoke'):text.append('**SMOKE ANALYSIS ONLY:** all numbers below are execution checks, not the completed three-seed research experiment.')
    text.append('**1. Feature recovery.** Positive raw L2 change means closer to the SAME clean embedding. Positive centered-cosine change means better alignment around the frozen train mean. These are different geometries.')
    for family in FAMILIES:
        part=r[r.kind.eq(family)]
        for method in METHODS:
            rows=part[part.method.eq(method)]
            # Same 10,000 images repeat at multiple strengths; this is an exposure summary, not independent images.
            grouped=rows.groupby('seed')[['distance_delta','distance_improved_percent','centered_cosine_delta','helped','harmed']].mean()
            m=grouped.mean();sd=grouped.std(ddof=1).fillna(0.)
            text.append(f"{family}/{method}: mean raw L2 recovery {m.distance_delta:.4f} ± {sd.distance_delta:.4f}; "
                f"{m.distance_improved_percent:.2f}% of corruption exposures move closer; centered-cosine change {m.centered_cosine_delta:.4f}. "
                f"Mean helped/harmed counts per seed and strength: {m.helped:.1f}/{m.harmed:.1f}. "
                'Strengths are averaged only within this family; repeated exposures are not independent test images.')
            corr=rows['recovery_prediction_gain_correlation'].dropna()
            if len(corr):
                text.append(f'Mean within-condition correlation between raw recovery and prediction gain: {corr.mean():+.3f}; '
                            'this is descriptive association, not evidence that recovery causes correct predictions.')
    text.append('**2. Corrections versus new errors.** `helped − harmed` is checked against every accuracy difference. '
                'The per-seed/per-strength CSV includes integer counts, percentages of all test examples, and the fraction of originally wrong predictions corrected. '
                'Large helped and harmed counts can cancel; net accuracy alone does not reveal this turnover.')
    for method in METHODS:
        mid=r[r.method.eq(method)&r.kind.eq('gaussian')&r.level.eq(.5)]
        if len(mid):
            counts=mid[['helped','harmed','direct_wrong','net_corrected']].mean()
            text.append(f"At the predeclared Gaussian sigma 0.5, {method} fixes {counts.helped:.1f} of {counts.direct_wrong:.1f} CNN errors "
                        f"and introduces {counts.harmed:.1f} new errors on average per seed (net {counts.net_corrected:+.1f}).")
    text.append('**3. K-center.** Lower covering radius is a worst-case raw-Euclidean property; it does not ensure a useful centered-cosine readout or correct classifier logits.')
    for method in METHODS:
        group=quality[quality.method.eq(method)]
        attention=r[r.method.eq(method)&r.kind.eq('gaussian')&r.level.eq(.5)]
        text.append(f"{method}: stored-vector accuracy {group.memory_classification_percent.mean():.2f}%; "
                    f"covering radius {group.covering_radius.mean():.3f}; mean class-distance percentile {group.mean_class_distance_percentile.mean():.2f}. "
                    f"At Gaussian 0.5, true-class attention {attention.true_class_attention_mean.mean():.3f}, "
                    f"true-versus-competitor margin {attention.true_competitor_margin_mean.mean():+.3f}. "
                    'Centroids are synthetic; only exemplar methods have source images.')
    text.append('Higher class-distance percentiles indicate more peripheral hidden vectors relative to their own training class. '
                'Memory misclassification, peripheral vectors, and weaker true-class attention can support explanations for K-center, but this comparison does not isolate causal effects.')
    text.append('**4. Similar selection-method scores.** Similar accuracy does not prove identical predictions. The pairwise table measures agreement directly.')
    for a,b in [('kmeans','herding'),('kmeans','kmedoids'),('herding','kmedoids')]:
        sub=pair[pair.method_a.eq(a)&pair.method_b.eq(b)&pair.kind.eq('gaussian')&pair.level.eq(.5)]
        if len(sub):text.append(f'At Gaussian 0.5, {a} versus {b} prediction agreement is {sub.agreement_percent.mean():.2f}% (mean across seeds).')
    text.append('High agreement, correctly classified memories and similar class-attention distributions would support similar class-level readouts. '
                'If agreement is low despite similar scores, the methods are making different errors; do not call their behavior identical.')
    text.append('**5. Capacity.** All four capacities reuse their original banks and beta 20; no beta tuning is mixed into this comparison.')
    for method in METHODS:
        sub=cap[cap.method.eq(method)&cap.k.eq(8)]
        gains=', '.join(f'{family}: {sub[family+"_delta_auc_vs_k1"].mean():+.4f}' for family in FAMILIES)
        same=agreement[agreement.method.eq(method)&agreement.kind.eq('gaussian')&agreement.level.eq(.5)]
        text.append(f'{method}, K=8 minus K=1 AUC: {gains}. Gaussian 0.5 prediction agreement K=1/K=8: {same.agreement_percent.mean():.2f}%.')
    text.append('Paired seed differences and sample SD are exported. Small AUC changes plus high prediction agreement suggest limited additional decision information; '
                'a rise in capacity can also change class competition and introduce new errors. Neither a monotonic benefit nor a universal winner is assumed.')
    text.append('**6. Feature recovery or prototype-based classification?** The shared head is affine: '
                '`classifier(sum_j a_j m_j) = sum_j a_j classifier(m_j)` because attention sums to one. '
                'This identity is checked numerically. The system always mixes stored classifier logits; it need not reconstruct a particular clean hidden vector to correct a label. '
                'Use the raw-L2 and centered-cosine results together: accuracy gains with negative raw recovery support classification without raw feature restoration. '
                'Positive recovery can coexist with wrong predictions. Recovery/gain correlations and separate helped/harmed recovery statistics are descriptive, not causal proof.')
    text.append('All original CNN and bank hashes were unchanged. Seed SD is descriptive, not a confidence interval. '
                'No strong statistical or universal-best claim follows from three seeds; the example grids are reproducible illustrations, not a representative sample.')
    return text


def make_analysis_report(analyzer,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from fh_reports import NAMES,COLORS
    root=analyzer.output;plots=root/'plots';plots.mkdir()
    cfg=analyzer.cfg;prefix='SMOKE analysis' if cfg['profile'].startswith('smoke') else 'Fixed Hopfield retrieval analysis'
    prefix+=f" | {len(cfg['seeds'])} seed(s), original beta 20"
    r=tables['recovery_per_seed'];figures=[]
    def groups(frame,family,method,column):
        part=frame[frame.method.eq(method)]
        return [part[(part.kind.eq('clean')) if level==0 else (part.kind.eq(family)&part.level.eq(level))][column].to_numpy(float) for level in GRIDS[family]]
    def line(ax,x,values,method):
        means=np.array([v.mean() for v in values]);sd=np.array([v.std(ddof=1) if len(v)>1 else 0. for v in values])
        ax.plot(x,means,marker='o',lw=2,color=COLORS[method],label=NAMES[method])
        if len(cfg['seeds'])>1:ax.fill_between(x,means-sd,means+sd,color=COLORS[method],alpha=.13)
    def finish(fig,name,title,axes):
        handles,labels=axes.flat[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
        fig.suptitle(prefix+'\n'+title+'\nBands/error bars: sample seed SD; one-seed checks show none',fontsize=12)
        fig.subplots_adjust(left=.075,right=.99,bottom=.18,top=.80,wspace=.26,hspace=.45)
        path=plots/name;fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig);figures.append(path)
    with plt.rc_context({'font.size':11,'axes.titlesize':12,'axes.labelsize':11}):
        fig,axes=plt.subplots(2,3,figsize=(16,9))
        for col,family in enumerate(FAMILIES):
            for row,metric,label in [(0,'distance_delta','Raw L2 recovery (before − after)'),(1,'centered_cosine_delta','Centered-cosine recovery (after − before)')]:
                ax=axes[row,col]
                for method in METHODS:line(ax,GRIDS[family],groups(r,family,method,metric),method)
                ax.axhline(0,color='black',ls='--',lw=1);ax.grid(alpha=.2)
                ax.set(title=family.replace('_',' '),xlabel='Noise strength (occlusion: side pixels)',ylabel=label)
        finish(fig,'01_feature_recovery.png','Paired clean/noisy feature recovery; positive means improvement',axes)

        fig,axes=plt.subplots(1,3,figsize=(17,5.6))
        for ax,family in zip(axes,FAMILIES):
            xs=np.arange(len(GRIDS[family]));width=.18
            for j,method in enumerate(METHODS):
                for direction,sign in [('helped',1),('harmed',-1)]:
                    values=groups(r,family,method,direction+'_percent')
                    means=np.array([v.mean() for v in values])*sign
                    sd=np.array([v.std(ddof=1) if len(v)>1 else 0 for v in values])
                    ax.bar(xs+(j-1.5)*width,means,width,color=COLORS[method],alpha=.85,
                           hatch='//' if sign<0 else None,label=NAMES[method] if sign>0 else None,
                           yerr=sd if len(cfg['seeds'])>1 else None,capsize=2)
            ax.axhline(0,color='black',lw=1);ax.set_xticks(xs,labels=[str(v) for v in GRIDS[family]],rotation=25)
            ax.set(title=family.replace('_',' '),xlabel='Noise strength (0 = clean)',ylabel='Helped (+) / harmed (−), % of all examples')
            ax.grid(axis='y',alpha=.2)
        finish(fig,'02_helped_harmed.png','Corrections and newly introduced errors; consistent test denominators',np.array([axes]))

        fig,axes=plt.subplots(1,3,figsize=(16,5.6))
        for ax,family in zip(axes,FAMILIES):
            for method in METHODS:line(ax,GRIDS[family],groups(r,family,method,'true_class_attention_mean'),method)
            ax.set(title=family.replace('_',' '),xlabel='Noise strength',ylabel='Mean attention to the true class',ylim=(0,1));ax.grid(alpha=.2)
        finish(fig,'03_correct_class_attention.png','Class mass is measured after label-free retrieval',np.array([axes]))

        fig,axes=plt.subplots(1,3,figsize=(16,5.6));cap=tables['capacity_per_seed']
        for ax,family in zip(axes,FAMILIES):
            for method in METHODS:
                part=cap[cap.method.eq(method)]
                values=[part[part.k.eq(k)][family+'_delta_auc_vs_k1'].to_numpy(float) for k in cfg['capacities']]
                line(ax,cfg['capacities'],values,method)
            ax.axhline(0,color='black',ls='--',lw=1);ax.grid(alpha=.2)
            ax.set(title=family.replace('_',' '),xlabel='Memories per digit; beta fixed at 20',ylabel='Paired AUC gain over K=1',xticks=cfg['capacities'])
        finish(fig,'04_capacity_gain.png','Additional capacity: paired differences, not a beta sweep',np.array([axes]))

        # Reuse the exact original clean/noisy example and its already measured 80-entry attention.
        original_example=analyzer.run_dir/f'seed_{cfg["diagnostic_seed"]}/diagnostics/attention_example.npz'
        if original_example.exists():
            e=load_arrays(original_example);target=int(e['true_label'])
            fig,axes=plt.subplots(2,2,figsize=(14,6),layout='constrained')
            for j,(method,ax) in enumerate(zip(METHODS,axes.flat)):
                im=ax.imshow(e['class_attention'][j],vmin=0,vmax=1,cmap='viridis',aspect='auto')
                mass=e['class_attention'][j,:,target]
                ax.set_title(NAMES[method]);ax.set_xticks(np.arange(10))
                ax.set_yticks([0,1],labels=[f'Clean: true mass {mass[0]:.3f}; pred {e["predictions"][j,0]}',f'Noisy: true mass {mass[1]:.3f}; pred {e["predictions"][j,1]}'],fontsize=9)
                ax.set_xlabel('Stored digit class');ax.axvline(target-.5,color='white');ax.axvline(target+.5,color='white')
            fig.colorbar(im,ax=list(axes.flat),label='Class attention (shared scale)',shrink=.9)
            fig.suptitle(prefix+f'\nOriginal paired example {int(e["source_id"])}; truth {target}; direct clean/noisy {e["direct_predictions"].tolist()}\n'
                         f'Original {cfg["diagnostic_noise_kind"]} {cfg["diagnostic_noise_level"]:g}; labels used only for analysis',fontsize=11)
            path=plots/'05_paired_attention.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)

        fig,axes=plt.subplots(2,4,figsize=(14,7),layout='constrained')
        for row,direction in enumerate(('helped','harmed')):
            for col,method in enumerate(METHODS):
                ax=axes[row,col];ax.axis('off')
                candidates=[(i,e) for i,e in enumerate(analyzer.examples) if e['method']==method and e['direction']==direction]
                if not candidates:ax.set_title(NAMES[method]+f'\nNo {direction} example at preset conditions',fontsize=9);continue
                i,e=candidates[0];ax.imshow(analyzer.example_pixels[i][0],cmap='gray',vmin=0,vmax=1)
                ax.set_title(f"{NAMES[method]}: {direction}\nID {e['source_id']}, true {e['label']}; CNN {e['direct']} → memory {e['prediction']}\n{e['kind']} {e['level']:g}, seed {e['seed']}",fontsize=9)
        fig.suptitle(prefix+'\nDeterministic first matching IDs at preset conditions; illustrative, not representative',fontsize=12)
        path=plots/'06_helped_harmed_examples.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)

        entries=tables['memory_entries'];entries=entries[entries.seed.eq(cfg['diagnostic_seed'])]
        selected=entries[entries.method.eq('kcenter')&~entries.correct].sort_values(['label','source_id']).head(3)
        fig,axes=plt.subplots(max(1,len(selected)),3,figsize=(10,3*max(1,len(selected))),squeeze=False,layout='constrained')
        exemplar_records=[]
        if selected.empty:
            for ax in axes.flat:ax.axis('off')
            axes[0,1].text(.5,.5,'No misclassified K-center memories in this seed.',ha='center',va='center')
        for row,(_,bad) in enumerate(selected.iterrows()):
            for col,method in enumerate(('kcenter','herding','kmedoids')):
                entry=bad if method=='kcenter' else entries[entries.method.eq(method)&entries.label.eq(bad.label)].sort_values('source_id').iloc[0]
                sid=int(entry.source_id);label=int(entry.label)
                if sid<0 or int(analyzer.data[1][sid])!=label:raise AssertionError('Exemplar image/source label mismatch')
                ax=axes[row,col];ax.imshow(analyzer.data[0][sid,0],cmap='gray',vmin=0,vmax=1);ax.axis('off')
                ax.set_title(f"{NAMES[method]}: train ID {sid}\nintended {label}, classifier {int(entry.prediction)}\nclass-distance percentile {entry.class_distance_percentile:.1f}",fontsize=10)
                exemplar_records.append(dict(seed=int(entry.seed),method=method,source_id=sid,label=label,prediction=int(entry.prediction)))
        pd.DataFrame(exemplar_records).to_csv(root/'displayed_memory_examples.csv',index=False)
        fig.suptitle(prefix+'\nMisclassified K-center exemplars and same-digit comparisons (no centroid images)',fontsize=12)
        path=plots/'07_memory_exemplars.png';fig.savefig(path,dpi=160);plt.close(fig);figures.append(path)
    conclusions=analysis_conclusions(tables,cfg)
    atomic_json(root/'findings.json',dict(profile=cfg['profile'],seeds=cfg['seeds'],findings=conclusions))
    exported=[p for p in sorted(root.rglob('*')) if p.is_file() and p.name!='manifest.json']
    files={p.relative_to(root).as_posix():file_hash(p) for p in exported}
    return dict(root=root,tables=tables,figures=figures,findings=conclusions,files=files)
