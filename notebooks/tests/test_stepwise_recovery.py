"""Download-free tests of the actual readable modules embedded in the deliverable."""
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch

from test_fixed_hopfield_notebook import runtime, threads, analysis_cached_run, sweep_runtime, ROOT

NOTEBOOK=ROOT/'notebooks/fixed_hopfield_prototype_comparison.ipynb'


@pytest.fixture(scope='module')
def extensions(runtime,sweep_runtime):
    nb=nbformat.read(NOTEBOOK,as_version=4);folder=Path(runtime['common'].__file__).parent
    for cell in nb.cells:
        if cell.cell_type=='code' and any(tag in cell.metadata.get('tags',[]) for tag in ('geometry-module','storage-module','recovery-module')):
            name=cell.source.split('\n',1)[0].split('/')[-1].strip('"')
            (folder/name).write_text(cell.source.split('\n',1)[1],encoding='utf8')
    modules={name:importlib.import_module(name) for name in ('fixed_run_storage','stepwise_recovery')}
    yield modules
    for name in modules:sys.modules.pop(name,None)


@pytest.fixture(scope='module')
def paired_source(runtime,analysis_cached_run,tmp_path_factory):
    """Three untrained CPU models and toy banks; real image encodings check pairing.

    This fixture is NOT a MNIST or prototype-selection benchmark.
    """
    c=runtime['common'];base,data=analysis_cached_run;root=tmp_path_factory.mktemp('paired-source')
    manifest=json.loads((base.root/'manifest.json').read_text())
    manifest['protocol']['config']['seeds']=[0,1,2]
    manifest['protocol_sha256']=c.digest(manifest['protocol'])
    for seed in (0,1,2):
        target=root/f'seed_{seed}';shutil.copytree(base.root/'seed_0',target)
        ids=runtime['pipeline']._load_npz(target/'split_ids.npz');model=c.build_baseline_net(seed).eval().requires_grad_(False)
        key=c.digest(dict(protocol=manifest['protocol_sha256'],seed=seed,splits=c.array_hash(ids['train'],ids['val'],ids['test'])))
        torch.save(dict(model=model.state_dict(),cache_key=key,selected_epoch=1),target/'model.pt')
        model_hash=c.state_hash(model)
        c.atomic_json(target/'model.json',dict(cache_key=key,model_sha256=model_hash,files={'model.pt':c.file_hash(target/'model.pt')}))
        embedding_key=c.digest(dict(stage=key,model=model_hash))
        c.atomic_json(target/'embeddings.json',dict(cache_key=embedding_key,model_sha256=model_hash,files={'embeddings.npz':c.file_hash(target/'embeddings.npz')}))
        for method in c.METHODS:
            for k in (1,4,8,16):
                meta=target/f'banks/{method}_k{k}.json';m=json.loads(meta.read_text())
                m['cache_key']=c.digest(dict(embeddings=embedding_key,method=method,k=k));c.atomic_json(meta,m)
        for sigma in (0.,.1,.3,.5):
            kind='clean' if sigma==0 else 'gaussian';images=data[2][ids['test']]
            if sigma:
                images=c.corrupt_images(images,kind,sigma,torch.Generator().manual_seed(c.corruption_seed(seed,kind,sigma,stream=0)))
            z=c.encode(model.encoder,images,batch_size=256,device='cpu').numpy()
            name=target/f'queries/test_{kind}_{sigma:g}.npz';c.atomic_npz(name,embeddings=z)
            c.atomic_json(name.with_suffix('.json'),dict(cache_key=c.digest(dict(seed_key=key,model=model_hash,split='test',kind=kind,level=sigma,stream=0)),files={name.name:c.file_hash(name)}))
    c.atomic_json(root/'manifest.json',manifest)
    return root,data


def test_readable_notebook_and_persistent_defaults():
    nb=nbformat.read(NOTEBOOK,as_version=4)
    assert not any('base64' in c.source for c in nb.cells)
    tags={tag for c in nb.cells for tag in c.metadata.get('tags',[])}
    assert {'storage-module','recovery-module','reference-module','recovery-run','recovery-figures'}<=tags
    assert nb.metadata.stepwise_recovery.paired_image_probes
    storage=next(c.source for c in nb.cells if 'sweep-storage' in c.metadata.get('tags',[]))
    assert '/content/drive/MyDrive/HopfieldMemory' in storage


def test_verified_discovery_does_not_choose_newest_or_corrupt_source(extensions,paired_source,tmp_path):
    storage=extensions['fixed_run_storage'];source,_=paired_source
    checked=storage.verify_source(source,allow_smoke=True)
    assert checked['compatible'],checked['errors']
    bad=tmp_path/'newest_corrupt';shutil.copytree(source,bad)
    (bad/'seed_0/model.pt').write_bytes(b'corrupt')
    found=storage.discover_verified_source([source,tmp_path],allow_smoke=True)
    assert found['selected']['path']==source
    assert any(not c['compatible'] for c in found['candidates'])


def test_multiple_compatible_model_sets_require_explicit_choice(extensions,paired_source,tmp_path,runtime):
    s=extensions['fixed_run_storage'];source,_=paired_source;c=runtime['common']
    other=tmp_path/'different_valid_models';shutil.copytree(source,other)
    base=other/'seed_0';ckpt=torch.load(base/'model.pt',weights_only=True)
    name=next(k for k in ckpt['model'] if k.startswith('head.') and k.endswith('weight'))
    ckpt['model'][name]=ckpt['model'][name]+.01;torch.save(ckpt,base/'model.pt')
    model=c.build_baseline_net(0);model.load_state_dict(ckpt['model']);model_sha=c.state_hash(model)
    meta=json.loads((base/'model.json').read_text());meta['model_sha256']=model_sha;meta['files']['model.pt']=c.file_hash(base/'model.pt');c.atomic_json(base/'model.json',meta)
    emb=json.loads((base/'embeddings.json').read_text());emb['model_sha256']=model_sha;emb['cache_key']=c.digest(dict(stage=meta['cache_key'],model=model_sha));c.atomic_json(base/'embeddings.json',emb)
    for method in c.METHODS:
        path=base/f'banks/{method}_k8.json';bank=json.loads(path.read_text());bank['cache_key']=c.digest(dict(embeddings=emb['cache_key'],method=method,k=8));c.atomic_json(path,bank)
    assert s.verify_source(other,allow_smoke=True)['compatible']
    found=s.discover_verified_source([source,other],allow_smoke=True)
    assert found['selected'] is None and 'Multiple different compatible model sets' in found['reason']
    assert s.discover_verified_source([source,other],explicit=source,allow_smoke=True)['selected']['path']==source


def test_persistent_snapshot_is_verified_reusable_and_original_files_unchanged(extensions,paired_source,tmp_path):
    s=extensions['fixed_run_storage'];source,_=paired_source
    before={p:s.file_hash(p) for p in source.rglob('*') if p.is_file()}
    verified=s.verify_source(source,allow_smoke=True)
    snapshot=s.persist_source(verified,tmp_path/'drive')
    copy=s.verify_source(snapshot,allow_smoke=True)
    assert copy['compatible'] and copy['fingerprint']==verified['fingerprint']
    assert copy['manifest']['source_role']==s.SNAPSHOT_ROLE
    assert (snapshot/'seed_0/metrics.json').is_file()  # Historical results are preserved with the source.
    assert s.persist_source(verified,tmp_path/'drive')==snapshot
    assert all(s.file_hash(p)==sha for p,sha in before.items())
    found=s.discover_verified_source([source,tmp_path/'drive/sources'],allow_smoke=True)
    assert found['selected']['path']==snapshot  # Identical copies deduplicated, persistent copy preferred.


def test_snapshot_refuses_invalid_bank_provenance_even_with_updated_checksum(extensions,paired_source,tmp_path):
    s=extensions['fixed_run_storage'];source,_=paired_source
    bad=tmp_path/'wrong_bank';shutil.copytree(source,bad)
    path=bad/'seed_0/banks/herding_k8.npz'
    with np.load(path) as z:a={k:z[k].copy() for k in z.files}
    a['values'][0]+=.1
    with path.open('wb') as f:np.savez_compressed(f,**a)
    meta=path.with_suffix('.json');m=json.loads(meta.read_text());m['files'][path.name]=s.file_hash(path);meta.write_text(json.dumps(m))
    check=s.verify_source(bad,allow_smoke=True)
    assert not check['compatible'] and 'Exemplar' in ' '.join(check['errors'])


def test_pairing_and_recovery_can_improve_distance_but_harm_accuracy(extensions):
    r=extensions['stepwise_recovery'];assert len(r.run_recovery_checks())==4
    with pytest.raises(ValueError,match='same images'):
        r.assert_paired_ids([1,2],[2,1],[1,2],[0,1],[0,1])
    clean=np.array([[1.,0.],[0.,1.]])
    row,per=r.step_statistics(clean,clean+1,clean,np.zeros(2),np.array([[.8,.2],[.3,.7]]),np.array([0,1]),
        np.array([0,1]),np.array([1,1]),np.array([0,0]),np.array([1,1]),np.array([[1.,0.],[1.,0.]]),np.array([False,True]))
    assert row['helped']==1 and row['harmed']==1 and row['accuracy']==.5
    assert row['distance_delta']>0 and row['distance_improved_percent']==100.
    assert row['correct_class_attention']==pytest.approx(.75)
    assert row['bad_memory_attention']==pytest.approx(.45)
    assert (per['distance_delta']>0).all()


def test_missing_mounted_drive_is_explicit(extensions,monkeypatch):
    s=extensions['fixed_run_storage']
    original=Path.is_dir
    monkeypatch.setattr(Path,'is_dir',lambda p:False if str(p).replace('\\','/')=='/content/drive/MyDrive' else original(p))
    with pytest.raises(FileNotFoundError,match='Mount Google Drive'):s.storage_layout('/content/drive/MyDrive/test')


def test_stepwise_three_seed_end_to_end_read_only_pair_cache_and_restart(
        extensions,paired_source,runtime,tmp_path,monkeypatch):
    r=extensions['stepwise_recovery'];source,data=paired_source
    config=dict(betas=[20.],gaussian_sigmas=[0.,.5,.8],steps=[1,2,3,4],capacity=8)
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    def forbidden(*a,**kw):raise AssertionError('Recovery must not train or construct banks')
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'measured_build',forbidden)
    analysis=r.StepwiseRecovery(source,tmp_path/'data',tmp_path/'drive',config,device='cpu',allow_smoke=True,data=data)
    rng=torch.get_rng_state().clone()
    report=analysis.run()
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
    assert len(report['per_seed'])==3*4*1*3*5 and (report['summary'].seed_count==3).all()
    assert set(report['per_seed'].steps)=={0,1,2,3,4}
    np.testing.assert_allclose(report['per_seed'].delta_vs_direct,
        (report['per_seed'].helped-report['per_seed'].harmed)/report['per_seed'].evaluated,atol=1e-12)
    assert len(report['figures'])==6 and all(p.is_file() for p in report['figures'])
    assert 'SMOKE FIXTURE ONLY' in report['findings'][0]
    caches=list((tmp_path/'drive/queries').rglob('*.npz'))
    assert len(caches)==3*3 and any('0.8' in p.name for p in caches)
    for path in caches:
        with np.load(path) as z:np.testing.assert_array_equal(z['source_ids'],np.arange(100))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in before.items())
    again=r.StepwiseRecovery(source,tmp_path/'data',tmp_path/'drive',config,device='cpu',allow_smoke=True,data=data)
    monkeypatch.setattr(again,'_condition_recovery',forbidden)
    monkeypatch.setattr(again,'_paired_query',forbidden)
    repeated=again.run()
    pd.testing.assert_frame_equal(report['per_seed'],repeated['per_seed'])
    assert repeated['root']==report['root']
    # Run the actual notebook display cells, not merely the underlying functions.
    from IPython.display import Image,Markdown
    scope=dict(RECOVERY_REPORT=report,RECOVERY_SUMMARY=report['summary'],display=lambda *items:None,Image=Image,Markdown=Markdown)
    nb=nbformat.read(NOTEBOOK,as_version=4)
    for cell in nb.cells:
        if cell.cell_type=='code' and any(t in cell.metadata.get('tags',[]) for t in ('recovery-table','recovery-figures','recovery-findings')):
            exec(compile(cell.source,'<stepwise notebook display cell>','exec'),scope)


def test_same_shape_but_swapped_cached_embeddings_fail_pairing_probes(
        extensions,paired_source,runtime,tmp_path):
    r=extensions['stepwise_recovery'];source,data=paired_source;c=runtime['common']
    bad=tmp_path/'wrong_pairing';shutil.copytree(source,bad)
    path=bad/'seed_0/queries/test_gaussian_0.5.npz'
    z=runtime['pipeline']._load_npz(path)['embeddings'];c.atomic_npz(path,embeddings=z[::-1].copy())
    meta=path.with_suffix('.json');m=json.loads(meta.read_text());m['files'][path.name]=c.file_hash(path);c.atomic_json(meta,m)
    analysis=r.StepwiseRecovery(bad,tmp_path/'data',tmp_path/'drive',dict(betas=[20.],gaussian_sigmas=[0.,.5],steps=[1,2,3,4],capacity=8),
        device='cpu',allow_smoke=True,data=data)
    with pytest.raises(ValueError,match='pairing probe failed'):analysis.run()
    # No corrupted legacy embeddings were overwritten or interpreted as measured recovery.
    np.testing.assert_array_equal(runtime['pipeline']._load_npz(path)['embeddings'],z[::-1])
    manifest=json.loads((analysis.output/'manifest.json').read_text())
    assert manifest['status']=='failed'


def test_interrupted_recovery_resumes_committed_conditions_without_duplicates(
        extensions,paired_source,tmp_path,monkeypatch):
    r=extensions['stepwise_recovery'];source,data=paired_source
    cfg=dict(betas=[20.],gaussian_sigmas=[0.,.5],steps=[1,2,3,4],capacity=8)
    analysis=r.StepwiseRecovery(source,tmp_path/'data',tmp_path/'drive',cfg,device='cpu',allow_smoke=True,data=data)
    original=analysis._condition_recovery;calls=[]
    def interrupted(p,clean,noisy,sigma):
        calls.append((p['seed'],sigma))
        if len(calls)==2:raise RuntimeError('simulated runtime interruption')
        return original(p,clean,noisy,sigma)
    monkeypatch.setattr(analysis,'_condition_recovery',interrupted)
    monkeypatch.setattr(r,'recovery_figures',lambda report:[])
    with pytest.raises(RuntimeError,match='simulated runtime interruption'):analysis.run()
    assert (analysis.output/'conditions/seed_0_sigma0.json').is_file()
    restarted=r.StepwiseRecovery(source,tmp_path/'data',tmp_path/'drive',cfg,device='cpu',allow_smoke=True,data=data)
    resumed_calls=[];resume_condition=restarted._condition_recovery
    def logged(p,clean,noisy,sigma):
        resumed_calls.append((p['seed'],sigma));return resume_condition(p,clean,noisy,sigma)
    monkeypatch.setattr(restarted,'_condition_recovery',logged)
    report=restarted.run()
    assert report['root']==analysis.output and (0,0.) not in resumed_calls
    assert len(report['per_seed'])==3*4*1*2*5
    assert not report['per_seed'].duplicated(['seed','method','beta','sigma','steps']).any()
