"""Verified frozen-run discovery and persistent, restart-safe artifact snapshots."""
from copy import deepcopy
from pathlib import Path
import json
import os
import shutil

import numpy as np
import torch

from fh_common import (METHODS, validate_config, implementation_identity, file_hash, digest,
    array_hash, state_hash, atomic_json, build_baseline_net, validate_bank)

SNAPSHOT_ROLE='verified_persistent_frozen_source'
FRESH_ROLE='fresh_frozen_source_for_beta_noise_step_sweep'


def storage_layout(root,*,require_mounted_drive=True):
    requested=str(root).replace('\\','/')
    if require_mounted_drive and requested.startswith('/content/drive/') and not Path('/content/drive/MyDrive').is_dir():
        raise FileNotFoundError('Mount Google Drive before creating persistent storage. Run drive.mount("/content/drive") in Colab.')
    root=Path(root).expanduser().resolve()
    paths={'root':root,**{n:root/n for n in ('sources','queries','analyses','comparisons')}}
    for path in paths.values():path.mkdir(parents=True,exist_ok=True)
    return paths


def _arrays(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in data.files}


def source_inventory(path,manifest):
    path=Path(path).resolve();files={}
    def add(target):
        target=target.resolve()
        if not target.is_relative_to(path):raise ValueError('Artifact dependency escapes source folder')
        if not target.is_file():raise FileNotFoundError(str(target))
        files[target.relative_to(path).as_posix()]=file_hash(target)
    for seed in manifest['protocol']['config']['seeds']:
        base=path/f'seed_{seed}'
        add(base/'split_ids.npz')
        metadata=[base/'model.json',base/'embeddings.json']+[base/f'banks/{m}_k8.json' for m in METHODS]
        for meta_path in metadata:
            add(meta_path);meta=json.loads(meta_path.read_text(encoding='utf8'))
            required='model.pt' if meta_path.name=='model.json' else 'embeddings.npz' if meta_path.name=='embeddings.json' else meta_path.with_suffix('.npz').name
            if required not in meta.get('files',{}):raise ValueError(f'Missing committed checksum for {required}')
            for name,sha in meta['files'].items():
                target=meta_path.parent/name;add(target)
                if file_hash(target)!=sha:raise ValueError(f'Corrupted committed artifact: {target}')
    return files


def verify_source(path,*,allow_smoke=False):
    """Validate settings, source, checksums, model shapes, split IDs, and bank provenance."""
    path=Path(path).expanduser().resolve()
    result=dict(path=path,compatible=False,errors=[])
    try:
        manifest=json.loads((path/'manifest.json').read_text(encoding='utf8'));protocol=manifest['protocol'];cfg=protocol['config']
        ready=manifest.get('status')=='complete' or (manifest.get('status')=='source_ready' and manifest.get('source_role') in (FRESH_ROLE,SNAPSHOT_ROLE))
        if not ready:raise ValueError('Source preparation is incomplete')
        validate_config(cfg)
        if cfg['profile'].startswith('smoke'):
            if not allow_smoke:raise ValueError('Smoke fixtures cannot be used as three-seed research evidence')
        elif cfg['profile']!='full_v2_5ep' or cfg['epochs']!=5 or cfg['seeds']!=[0,1,2]:
            raise ValueError('Five epochs and seeds [0,1,2] are required')
        if cfg['main_capacity']!=8 or cfg['main_beta']!=20 or cfg['epsilon']!=1e-8:raise ValueError('Original memory/beta/epsilon settings differ')
        if digest(protocol)!=manifest['protocol_sha256']:raise ValueError('Source protocol checksum mismatch')
        identity=implementation_identity()
        for key in ('runtime_sha256','reference_sha256'):
            if identity[key]!=protocol['source'][key]:raise ValueError(f'Incompatible original implementation: {key}')
        files=source_inventory(path,manifest)
        for name,sha in manifest.get('preserved_report_files',{}).items():
            target=(path/name).resolve()
            if not target.is_relative_to(path) or not target.is_file() or file_hash(target)!=sha:raise ValueError(f'Preserved report is missing or corrupted: {name}')
        models={};banks={}
        for seed in cfg['seeds']:
            base=path/f'seed_{seed}';ids=_arrays(base/'split_ids.npz');train=_arrays(base/'embeddings.npz')
            for split in ('train','val','test'):
                a=ids[split]
                if a.ndim!=1 or not len(a) or not np.issubdtype(a.dtype,np.integer) or (a<0).any() or len(np.unique(a))!=len(a):raise ValueError('Invalid source split IDs')
            if np.intersect1d(ids['train'],ids['val']).size:raise ValueError('Train/validation overlap')
            if not allow_smoke and (len(ids['train'])!=55000 or len(ids['val'])!=5000 or not np.array_equal(ids['test'],np.arange(10000))):raise ValueError('Original full MNIST split sizes/order differ')
            if not allow_smoke and (ids['train'].max()>=60000 or ids['val'].max()>=60000):raise ValueError('Training/validation IDs are outside MNIST')
            if train['embeddings'].shape!=(len(ids['train']),64) or not np.isfinite(train['embeddings']).all():raise ValueError('Invalid 64D training embeddings')
            if not np.array_equal(train['source_ids'],ids['train']) or train['labels'].shape!=(len(ids['train']),) or not np.issubdtype(train['labels'].dtype,np.integer):raise ValueError('Training embedding IDs are misaligned')
            if train['center'].shape!=(64,) or train['center'].dtype!=np.float32:raise ValueError('Frozen center must be the original float32 64D vector')
            if set(np.unique(train['labels']))!=set(range(10)):raise ValueError('Training labels lack classes')
            if not np.allclose(train['center'],train['embeddings'].astype(float).mean(0),rtol=0,atol=1e-6):raise ValueError('Frozen training center differs')
            model_meta=json.loads((base/'model.json').read_text());key=digest(dict(protocol=manifest['protocol_sha256'],seed=seed,splits=array_hash(ids['train'],ids['val'],ids['test'])))
            if model_meta['cache_key']!=key:raise ValueError('Checkpoint metadata is not bound to these splits')
            ckpt=torch.load(base/'model.pt',map_location='cpu',weights_only=True)
            if ckpt['selected_epoch']!=cfg['epochs'] or ckpt.get('cache_key',key)!=key:raise ValueError('Checkpoint epoch/key differs')
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
                model=build_baseline_net(seed)
            model.load_state_dict(ckpt['model'],strict=True)
            if any(not torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite checkpoint tensors')
            if state_hash(model)!=model_meta['model_sha256']:raise ValueError('CNN tensor checksum differs')
            embedding_meta=json.loads((base/'embeddings.json').read_text())
            embedding_key=digest(dict(stage=key,model=model_meta['model_sha256']))
            if embedding_meta['cache_key']!=embedding_key or embedding_meta['model_sha256']!=model_meta['model_sha256']:
                raise ValueError('Training features are not bound to this frozen CNN')
            models[str(seed)]=model_meta['model_sha256']
            lookup={int(v):i for i,v in enumerate(ids['train'])}
            for method in METHODS:
                b=_arrays(base/f'banks/{method}_k8.npz')
                bank_meta=json.loads((base/f'banks/{method}_k8.json').read_text())
                if bank_meta['cache_key']!=digest(dict(embeddings=embedding_key,method=method,k=8)):raise ValueError('Bank is not bound to these training features')
                validate_bank(torch.from_numpy(b['values']),torch.from_numpy(b['labels']),torch.from_numpy(train['center']),8,10,cfg['epsilon'])
                if method=='kmeans':
                    if not np.all(b['source_ids']==-1):raise ValueError('Centroids claim real source IDs')
                else:
                    positions=np.array([lookup[int(v)] for v in b['source_ids']])
                    if len(np.unique(b['source_ids']))!=80 or not np.array_equal(b['values'],train['embeddings'][positions]) or not np.array_equal(b['labels'],train['labels'][positions]):raise ValueError('Exemplar bank/source labels differ')
                banks[f'{seed}/{method}']=array_hash(b['values'],b['labels'],b['source_ids'])
        fingerprint=digest(dict(protocol=manifest['protocol_sha256'],files=files))
        result.update(compatible=True,manifest=manifest,files=files,fingerprint=fingerprint,models=models,banks=banks)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,IndexError) as error:
        result['errors'].append(f'{type(error).__name__}: {error}')
    return result


def discover_verified_source(roots,*,explicit=None,expected_name=None,allow_smoke=False,max_depth=5):
    if explicit:
        checked=verify_source(explicit,allow_smoke=allow_smoke)
        return dict(selected=checked if checked['compatible'] else None,candidates=[checked],reason='Explicit source verified' if checked['compatible'] else 'Explicit source is incompatible')
    paths=set()
    for root in roots:
        root=Path(root).expanduser().resolve()
        if not root.is_dir():continue
        for directory,dirs,names in os.walk(root,followlinks=False):
            p=Path(directory)
            dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('queries','analyses','comparisons','banks','plots','MNIST','construction_jobs')]
            if len(p.relative_to(root).parts)>=max_depth:dirs.clear()
            if 'manifest.json' in names:
                try:m=json.loads((p/'manifest.json').read_text(encoding='utf8'))
                except (OSError,ValueError):continue
                if 'protocol' in m:paths.add(p);dirs.clear()
    checked=[verify_source(p,allow_smoke=allow_smoke) for p in sorted(paths,key=str)]
    valid=[r for r in checked if r['compatible']]
    if expected_name:
        expected=[r for r in valid if r['path'].name==expected_name or r['manifest'].get('original_run_name')==expected_name]
        if expected:valid=expected
    groups={}
    for r in valid:groups.setdefault(r['fingerprint'],[]).append(r)
    if len(groups)==1:
        copies=next(iter(groups.values()))
        chosen=sorted(copies,key=lambda r:(r['manifest'].get('source_role')!=SNAPSHOT_ROLE,str(r['path'])))[0]
        return dict(selected=chosen,candidates=checked,reason='Unique verified model/bank identity; identical copies deduplicated')
    return dict(selected=None,candidates=checked,reason='No compatible source found' if not groups else 'Multiple different compatible model sets; set SOURCE_RUN explicitly (no newest-folder selection)')


def persist_source(verified,storage_root,*,include_queries=True):
    if not verified['compatible']:raise ValueError('Cannot persist an incompatible source')
    paths=storage_layout(storage_root);source=verified['path'];dest=paths['sources']/verified['fingerprint'][:24]
    if source.is_relative_to(paths['sources']):
        atomic_json(paths['root']/'last_verified_source.json',dict(path=str(source),fingerprint=verified['fingerprint']))
        return source
    if (dest/'manifest.json').exists():
        existing=verify_source(dest,allow_smoke=verified['manifest']['protocol']['config']['profile'].startswith('smoke'))
        if not existing['compatible'] or existing['fingerprint']!=verified['fingerprint']:raise ValueError('Persistent source is corrupted or incompatible')
        return dest
    dest.mkdir(parents=True,exist_ok=True)
    files=dict(verified['files'])
    reports={}
    # Retain old results/figures and capacity banks as historical artifacts too.
    # Exclude worker scratch space and nested follow-up analyses, whose own storage is separate.
    excluded={'queries','construction_jobs','beta_noise_step_comparison','retrieval_memory_analysis','retrieval_tuning','analyses','comparisons'}
    for p in source.rglob('*'):
        relative=p.relative_to(source)
        if not p.is_file() or any(part in excluded for part in relative.parts) or p.name in ('manifest.json','historical_source_manifest.json'):continue
        if p.suffix.lower() not in ('.json','.csv','.md','.yaml','.yml','.png','.pdf','.npz','.pt'):continue
        if not p.resolve().is_relative_to(source):raise ValueError('Historical report escapes source folder')
        name=relative.as_posix();sha=file_hash(p)
        files[name]=sha
        if name not in verified['files']:reports[name]=sha
    if include_queries:
        for seed in verified['manifest']['protocol']['config']['seeds']:
            for sigma in (0.,.1,.3,.5,.8):
                kind='clean' if sigma==0 else 'gaussian'
                meta=source/f'seed_{seed}/queries/test_{kind}_{sigma:g}.json'
                if not meta.is_file():continue
                try:
                    m=json.loads(meta.read_text());to_copy=[meta]+[meta.parent/n for n in m['files']]
                    if any(not p.resolve().is_relative_to(source) for p in to_copy):raise ValueError('Unsafe query dependency')
                    if any(file_hash(meta.parent/n)!=sha for n,sha in m['files'].items()):raise ValueError('Query checksum differs')
                    for p in to_copy:files[p.relative_to(source).as_posix()]=file_hash(p)
                except (OSError,ValueError,KeyError):continue  # Bad optional caches are not required model artifacts.
    for name,sha in files.items():
        target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.is_file() and file_hash(target)==sha:continue
        temp=target.with_name(target.name+'.partial');shutil.copyfile(source/name,temp)
        if file_hash(temp)!=sha:raise IOError(f'Persistent copy checksum failed: {name}')
        temp.replace(target)
    m=deepcopy(verified['manifest'])
    original_manifest=source/'historical_source_manifest.json'
    shutil.copyfile(original_manifest if original_manifest.is_file() else source/'manifest.json',dest/'historical_source_manifest.json')
    m.update(status='source_ready',source_role=SNAPSHOT_ROLE,source_only_snapshot=True,
             original_run_name=m.get('original_run_name',source.name),original_manifest_sha256=file_hash(source/'manifest.json'),
             preserved_report_files=reports,
             note='Verified frozen-model snapshot; original complete comparison files remain at their original location.')
    atomic_json(dest/'manifest.json',m)  # Commit last. A partial copy is not discoverable as ready.
    check=verify_source(dest,allow_smoke=m['protocol']['config']['profile'].startswith('smoke'))
    if not check['compatible'] or check['fingerprint']!=verified['fingerprint']:raise ValueError('Persistent snapshot did not verify')
    atomic_json(paths['root']/'last_verified_source.json',dict(path=str(dest),fingerprint=check['fingerprint']))
    return dest
