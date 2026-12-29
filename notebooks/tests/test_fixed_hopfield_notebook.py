"""Exercise the delivered notebook's own cells; no duplicate implementation."""
import ast
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

import nbformat
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_NOTEBOOK = ROOT/'notebooks/fixed_hopfield_retrieval_analysis.ipynb'


def comparison_notebook():
    """The original comparison is preserved inside the analysis notebook."""
    nb=nbformat.read(ANALYSIS_NOTEBOOK,as_version=4)
    nb.cells=nb.cells[1:35]
    return nb


@pytest.fixture(scope='module')
def runtime(tmp_path_factory):
    path = tmp_path_factory.mktemp('fixed-notebook-runtime')
    nb = comparison_notebook()
    for cell in nb.cells:
        if cell.cell_type == 'code' and 'runtime' in cell.metadata.get('tags', []):
            filename = cell.metadata['tags'][1]
            (path/filename).write_text(cell.source.split('\n',1)[1], encoding='utf-8')
    previous = os.environ.get('FH_REFERENCE_ROOT')
    os.environ['FH_REFERENCE_ROOT'] = str(ROOT)
    sys.path.insert(0, str(path))
    modules = {name: importlib.import_module('fh_'+name) for name in
               ('common','builders','diagnostics','checks','visuals','pipeline','reports')}
    try:
        yield modules
    finally:
        sys.path.remove(str(path))
        for name in modules: sys.modules.pop('fh_'+name, None)
        if previous is None: os.environ.pop('FH_REFERENCE_ROOT', None)
        else: os.environ['FH_REFERENCE_ROOT'] = previous


@pytest.fixture(autouse=True)
def threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def candidates():
    rng=np.random.default_rng(24)
    labels=np.repeat(np.arange(3),24)
    x=rng.normal(size=(72,6)).astype(np.float32)+labels[:,None].astype(np.float32)*3
    ids=np.arange(72)*5+100
    return x,labels,ids


def test_embedded_comparison_is_valid_and_matches_protocol():
    nb=comparison_notebook();nbformat.validate(nb)
    meta=nb.metadata.fixed_hopfield_protocol
    assert meta.full_seeds==[0,1,2]
    assert meta.capacity_grid==[1,4,8,16] and meta.beta_grid==[5,20,50,100]
    assert meta.main_beta==20 and meta.main_k==8 and meta.frozen_memory
    assert meta.default_epochs==5 and meta.default_profile=='full_v2_5ep'
    assert meta.baseline_epochs==3 and meta.protocol_version==2
    tags=[c.metadata.get('tags',[]) for c in nb.cells if c.cell_type=='code']
    assert next(i for i,t in enumerate(tags) if 'correctness' in t)<next(i for i,t in enumerate(tags) if 'prepare' in t)
    runtime_files=[]
    for cell in nb.cells:
        if cell.cell_type!='code': continue
        source=cell.source
        if source.startswith('%%writefile'):
            runtime_files.append(cell.metadata.tags[1]);source=source.split('\n',1)[1]
        ast.parse(source)
    assert set(runtime_files)=={'fh_common.py','fh_builders.py','fh_diagnostics.py','fh_checks.py',
                                'fh_visuals.py','fh_pipeline.py','fh_reports.py'}


@pytest.mark.parametrize('method',['kmeans','herding','kcenter','kmedoids'])
def test_builders_counts_provenance_repeatability_and_no_input_mutation(runtime,method):
    x,y,ids=candidates(); original=x.copy()
    build=runtime['builders'].build_bank
    a=build(x,y,ids,method,4,3,classes=3)
    b=build(x,y,ids,method,4,3,classes=3)
    np.testing.assert_array_equal(x,original)
    np.testing.assert_array_equal(a['values'],b['values'])
    assert a['values'].shape==(12,6)
    assert np.bincount(a['labels']).tolist()==[4,4,4]
    assert [r['candidate_count'] for r in a['class_records']]==[24]*3
    if method=='kmeans': assert (a['source_ids']==-1).all()
    else:
        assert len(np.unique(a['source_ids']))==12
        loc={v:i for i,v in enumerate(ids)}
        rows=np.array([loc[v] for v in a['source_ids']])
        np.testing.assert_array_equal(a['values'],x[rows])
        np.testing.assert_array_equal(a['labels'],y[rows])
    perm=np.random.default_rng(8).permutation(len(x))
    reordered=build(x[perm],y[perm],ids[perm],method,4,3,classes=3)
    np.testing.assert_array_equal(a['values'],reordered['values'])


def test_herding_minimizes_each_mean_matching_step(runtime):
    x=np.array([[0.,0.],[1.,0.],[0.,2.],[4.,3.],[2.,2.]],dtype=np.float32)
    _,ids,_=runtime['builders'].select_class(x,4,'herding',0)
    chosen=[]
    for actual in ids:
        scores=[np.linalg.norm(np.mean(x[chosen+[i]].astype(float),axis=0)-x.astype(float).mean(0))
                if i not in chosen else np.inf for i in range(len(x))]
        assert actual==int(np.argmin(scores))
        chosen.append(int(actual))


def test_kcenter_farthest_first_and_stable_ties(runtime):
    x=np.array([[0.,0.],[0.,2.],[2.,0.],[2.,2.],[1.,1.]],dtype=np.float32)
    _,ids,_=runtime['builders'].select_class(x,4,'kcenter',0)
    assert ids[0]==4
    for step in range(1,len(ids)):
        distances=np.linalg.norm(x[:,None]-x[ids[:step]][None,:],axis=2).min(1)
        distances[ids[:step]]=-np.inf
        assert ids[step]==int(distances.argmax())


def test_single_medoid_is_exact_minimum_sum_distance(runtime):
    x=np.array([[0.,0.],[1.,0.],[2.,0.],[20.,1.]],dtype=np.float32)
    _,ids,meta=runtime['builders'].select_class(x,1,'kmedoids',0)
    distances=np.linalg.norm(x[:,None].astype(float)-x[None,:].astype(float),axis=2)
    assert ids.tolist()==[int(distances.sum(1).argmin())]
    assert meta['full_candidate_pool']


def test_medoid_solver_failure_does_not_substitute_another_method(runtime,monkeypatch):
    x,_,_=candidates()
    def unavailable(*args,**kwargs):
        raise RuntimeError('solver unavailable for this fixture')
    monkeypatch.setattr(runtime['builders'].kmedoids,'fasterpam',unavailable)
    with pytest.raises(RuntimeError,match='solver unavailable'):
        runtime['builders'].select_class(x,4,'kmedoids',0)


def test_medoid_memory_preflight_fails_before_pairwise_allocation(runtime,monkeypatch):
    from types import SimpleNamespace
    x,_,_=candidates()
    monkeypatch.setattr(runtime['builders'].psutil,'virtual_memory',lambda:SimpleNamespace(available=1))
    def forbidden(*args,**kwargs):
        raise AssertionError('Allocation should not occur after failed preflight')
    monkeypatch.setattr(runtime['builders'],'cdist',forbidden)
    with pytest.raises(MemoryError,match='memory preflight'):
        runtime['builders'].select_class(x,4,'kmedoids',0)


def test_kmeans_single_centroid_is_class_mean(runtime):
    x,y,ids=candidates()
    b=runtime['builders'].build_bank(x,y,ids,'kmeans',1,0,classes=3)
    for c in range(3): np.testing.assert_allclose(b['values'][c],x[y==c].mean(0),rtol=1e-6)


def test_centered_retrieval_matches_independent_raw_weighted_expression(runtime):
    rng=np.random.default_rng(9)
    q=torch.tensor(rng.normal(size=(7,6)),dtype=torch.float32)
    m=torch.tensor(rng.normal(size=(12,6)),dtype=torch.float32)
    c=torch.tensor(rng.normal(size=(6,)),dtype=torch.float32)
    actual=runtime['common'].retrieve(q,m,c,20.)
    qq,mm=(q-c).double().numpy(),(m-c).double().numpy()
    qq/=np.linalg.norm(qq,axis=1,keepdims=True); mm/=np.linalg.norm(mm,axis=1,keepdims=True)
    s=20*qq@mm.T;s-=s.max(1,keepdims=True)
    weights=np.exp(s);weights/=weights.sum(1,keepdims=True)
    np.testing.assert_allclose(actual.numpy(),weights@m.numpy(),rtol=4e-5,atol=3e-6)
    zero=runtime['common'].retrieve(c[None],m,c,20.)
    torch.testing.assert_close(zero,m.mean(0,keepdim=True))
    assert 'labels' not in inspect.signature(runtime['common'].retrieve).parameters


def test_retrieval_is_detached_and_preserves_direct_gradients(runtime):
    z=torch.randn(8,6,requires_grad=True); target=torch.arange(8)%3
    head=torch.nn.Linear(6,3); m=torch.randn(10,6); c=torch.randn(6)
    direct=torch.nn.functional.cross_entropy(head(z),target)
    before=torch.autograd.grad(direct,(z,*head.parameters()),retain_graph=True)
    h=runtime['common'].retrieve(z,m,c,20.)
    assert not h.requires_grad and h.grad_fn is None
    after=torch.autograd.grad(direct,(z,*head.parameters()))
    for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_same_class_coverage_is_diagnostic_and_read_only(runtime):
    bank=dict(values=torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]),
              labels=torch.tensor([0,0,1,1]),center=torch.zeros(2))
    q=torch.tensor([[1.,0.],[0.,-1.]])
    before=bank['values'].clone()
    assert runtime['common'].coverage(q,torch.tensor([0,1]),bank)==0.
    assert runtime['common'].coverage(q,torch.tensor([1,0]),bank)>0.
    assert torch.equal(before,bank['values'])


@pytest.mark.parametrize('change',[{'main_beta':-1.},{'learning_rate':float('nan')},{'capacities':[1,1]},
                                  {'seeds':[0,0]},{'surprise':1},{'medoid_restarts':2}])
def test_invalid_configurations_fail(runtime,change):
    cfg=runtime['common'].make_config('smoke');cfg.update(change)
    with pytest.raises(ValueError):runtime['common'].validate_config(cfg)


def test_full_profile_cannot_silently_reduce_research_scope(runtime):
    cfg=runtime['common'].make_config('full');cfg['train_per_class']=50
    with pytest.raises(ValueError,match='Full profile'):runtime['common'].validate_config(cfg)


def test_nonfinite_and_degenerate_bank_fail(runtime):
    f=runtime['common'].retrieve
    with pytest.raises(FloatingPointError):f(torch.ones(2,3),torch.zeros(2,3),torch.zeros(3),5.)
    with pytest.raises(FloatingPointError):f(torch.full((2,3),float('nan')),torch.ones(2,3),torch.zeros(3),5.)


def test_accuracy_auc_and_paired_identities(runtime):
    c=runtime['common']
    assert c.robust_auc([0.,.1,.7,1.],[.42]*4)==pytest.approx(.42)
    m=c.paired_metrics([0,1,2,3],[0,0,0,3],[0,1,2,2])
    assert m['helped']==2 and m['harmed']==0
    assert m['delta_vs_direct']==.5


def test_cache_corruption_is_detected(runtime,tmp_path):
    p=tmp_path/'data.npz';p.write_bytes(b'original')
    runtime['pipeline']._commit_metadata(tmp_path/'cache.json','key',[p.name])
    assert runtime['pipeline']._cache_metadata(tmp_path/'cache.json','key')
    with pytest.raises(ValueError,match='mismatch'):runtime['pipeline']._cache_metadata(tmp_path/'cache.json','wrong')
    p.write_bytes(b'changed')
    with pytest.raises(ValueError,match='corrupt'):runtime['pipeline']._cache_metadata(tmp_path/'cache.json','key')


@pytest.fixture(scope='module')
def toy_run(runtime,tmp_path_factory):
    cfg=runtime['common'].make_config('smoke')
    cfg.update(device='cpu',threads=1,epochs=5)
    rng=torch.Generator().manual_seed(44)
    y=torch.arange(10).repeat_interleave(40)
    ty=torch.arange(10).repeat_interleave(10)
    x=torch.rand((400,1,28,28),generator=rng)*.15
    tx=torch.rand((100,1,28,28),generator=rng)*.15
    for images,labels in ((x,y),(tx,ty)):
        for c in range(10): images[labels==c,:,2+c:5+c,4:22]+=.65
    data=(x,y,tx,ty)
    root=tmp_path_factory.mktemp('fixed-toy-run')
    exp=runtime['pipeline'].Experiment(cfg,root,root/'data',data=data)
    report=exp.run()
    return exp,report,data


def test_download_free_pipeline_reaches_all_builders_ablations_and_exports(runtime,toy_run):
    exp,report,data=toy_run
    manifest=json.loads((exp.root/'manifest.json').read_text())
    assert manifest['status']=='complete'
    assert len(report['figures'])==6 and all(p.is_file() for p in report['figures'])
    metrics=json.loads((exp.root/'seed_0/metrics.json').read_text())
    assert metrics['candidate_count']==320 and metrics['read_only_verified']
    assert len(metrics['rows'])==29*15
    assert len(metrics['costs'])==4 and len(metrics['coverage'])==16
    assert len(metrics['memory_quality'])==4 and len(metrics['attention_summary'])==60
    assert [r['epoch'] for r in metrics['training_history']]==[1,2,3,4,5]
    assert json.loads((exp.root/'seed_0/model.json').read_text())['selected_epoch']==5
    assert manifest['correctness_preflight']['passed']==6
    assert set(r['method'] for r in metrics['rows'])=={'direct',*runtime['common'].METHODS}
    for method in runtime['common'].METHODS:
        meta=json.loads((exp.root/f'seed_0/banks/{method}_k8.json').read_text())
        assert [r['candidate_count'] for r in meta['class_records']]==[32]*10
        assert meta['costs']['construction_seconds']>0
        assert meta['costs']['peak_rss_bytes']>=meta['costs']['baseline_rss_bytes']>0
    exports=json.loads((exp.root/'export_manifest.json').read_text())['files']
    assert all(hashlib.sha256((exp.root/name).read_bytes()).hexdigest()==sha for name,sha in exports.items())
    assert len(report['conclusions'])>=8 and 'SMOKE TEST ONLY' in ' '.join(report['conclusions'])


def test_completed_stages_resume_without_retraining_or_rebuilding(runtime,toy_run,monkeypatch):
    exp,report,data=toy_run
    def forbidden(*a,**kw):raise AssertionError('A committed stage was unnecessarily recomputed')
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'measured_build',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'build_bank',forbidden)
    before=(exp.root/'seed_0/metrics.json').read_bytes()
    resumed=runtime['pipeline'].Experiment(exp.cfg,exp.root.parent,exp.root/'unused',resume_run=exp.root,data=data)
    resumed.run()
    assert (exp.root/'seed_0/metrics.json').read_bytes()==before
    assert json.loads((exp.root/'manifest.json').read_text())['status']=='complete'


def test_resume_rejects_changed_protocol(runtime,toy_run):
    exp,report,data=toy_run
    cfg=dict(exp.cfg,learning_rate=.002)
    with pytest.raises(ValueError,match='Resume'):
        runtime['pipeline'].Experiment(cfg,exp.root.parent,exp.root/'unused',resume_run=exp.root,data=data)


def test_versioned_profiles_separate_five_epochs_from_preserved_baseline(runtime):
    c=runtime['common']
    five=c.make_config();three=c.make_config('baseline_v1_3ep')
    assert (five['profile'],five['epochs'],five['seeds'])==('full_v2_5ep',5,[0,1,2])
    assert (three['profile'],three['epochs'])==('baseline_v1_3ep',3)
    assert c.make_config('full')==three
    assert c.digest(five)!=c.digest(three)
    assert {k:v for k,v in five.items() if k not in ('profile','epochs')}=={k:v for k,v in three.items() if k not in ('profile','epochs')}
    for profile,wrong in [('full_v2_5ep',3),('baseline_v1_3ep',5)]:
        cfg=c.make_config(profile);cfg['epochs']=wrong
        with pytest.raises(ValueError,match='Full profile'):c.validate_config(cfg)


def test_notebook_preflight_preserves_rng_and_reports_hand_checkable_checks(runtime):
    before=torch.get_rng_state().clone();np_before=np.random.get_state()
    result=runtime['checks'].run_correctness_checks()
    torch.testing.assert_close(torch.get_rng_state(),before,rtol=0,atol=0)
    np_after=np.random.get_state()
    assert np_before[0]==np_after[0] and np_before[2:]==np_after[2:]
    np.testing.assert_array_equal(np_before[1],np_after[1])
    assert result['passed']==6 and len(result['checks'])==6


def test_preflight_failure_prevents_data_loading_and_training(runtime,tmp_path,monkeypatch):
    def fail():raise AssertionError('fixture correctness failure')
    def forbidden(*args,**kwargs):raise RuntimeError('Expensive work should not run')
    monkeypatch.setattr(runtime['pipeline'],'run_correctness_checks',fail)
    monkeypatch.setattr(runtime['pipeline'],'load_mnist',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'build_baseline_net',forbidden)
    with pytest.raises(AssertionError,match='correctness failure'):
        runtime['pipeline'].Experiment(runtime['common'].make_config(),tmp_path,tmp_path/'data')


def test_attention_is_optional_label_free_and_preserves_predictions(runtime):
    model=torch.nn.Module();model.head=torch.nn.Linear(4,3)
    model.eval().requires_grad_(False)
    bank={'values':torch.randn(6,4),'center':torch.randn(4),'labels':torch.arange(3).repeat_interleave(2)}
    queries=torch.randn(9,4)
    default=runtime['common'].predict(model,queries,'cpu',4,bank,20.)
    pred,mass=runtime['common'].predict(model,queries,'cpu',4,bank,20.,return_class_attention=True)
    np.testing.assert_array_equal(default,pred)
    np.testing.assert_allclose(mass.sum(1),np.ones(9),atol=2e-6)
    output,weights=runtime['common'].retrieve(queries,bank['values'],bank['center'],20.,return_attention=True)
    torch.testing.assert_close(output,weights @ bank['values'],rtol=0,atol=0)
    assert 'labels' not in inspect.signature(runtime['diagnostics'].attention_example).parameters
    # Changing analysis targets cannot change any weights/predictions already computed.
    one=runtime['diagnostics'].summarize_attention(mass,pred,np.zeros(9,dtype=int))
    two=runtime['diagnostics'].summarize_attention(mass,pred,np.ones(9,dtype=int))
    assert one['evaluated']==two['evaluated']==9
    np.testing.assert_array_equal(default,pred)


def test_training_geometry_uses_consistent_same_class_raw_euclidean_definitions(runtime):
    x=np.array([[0.,0.],[2.,0.],[10.,0.],[14.,0.]],dtype=np.float32)
    labels=np.array([0,0,1,1])
    bank={'values':torch.tensor([[1.,0.],[11.,0.]]),'labels':torch.tensor([0,1]),'center':torch.zeros(2)}
    result=runtime['diagnostics'].euclidean_quality(x,labels,bank,np.array([0,0]))
    # Nearest distances 1,1,1,3; class mean errors 0 and 1; one of two vectors classifies correctly.
    assert result['mean_nearest_euclidean']==pytest.approx(1.5)
    assert result['covering_radius']==3.
    assert result['mean_matching_error']==.5
    assert result['memory_classification_percent']==50.
    assert [r['covering_radius'] for r in result['per_class']]==[1.,3.]


def test_pca_uses_one_training_only_projection_and_limits_for_every_method(runtime):
    x,y,ids=candidates();banks={}
    for method in runtime['common'].METHODS:
        b=runtime['builders'].build_bank(x,y,ids,method,4,0,classes=3)
        banks[method]={'values':torch.from_numpy(b['values']),'labels':torch.from_numpy(b['labels'])}
    result=runtime['diagnostics'].shared_pca(x,y,ids,banks,1)
    expected=(x[y==1].astype(float)-result['mean']) @ result['components'].T
    np.testing.assert_allclose(result['background'],expected)
    np.testing.assert_array_equal(result['source_ids'],ids[y==1])
    for i,b in enumerate(banks.values()):
        projected=(b['values'][b['labels']==1].numpy()-result['mean']) @ result['components'].T
        np.testing.assert_allclose(result['representatives'][i],projected)
    points=np.concatenate([result['background'],result['representatives'].reshape(-1,2)])
    assert (points>=result['limits'][0]).all() and (points<=result['limits'][1]).all()


def test_diagnostic_example_matches_cached_full_test_noise_and_stays_read_only(runtime,toy_run):
    exp,report,data=toy_run
    p=exp.prepare_seed(0)
    with np.load(exp.root/'seed_0/diagnostics/attention_example.npz') as z:
        gen=torch.Generator().manual_seed(runtime['common'].corruption_seed(0,'gaussian',.5,stream=0))
        expected=runtime['common'].corrupt_images(p['test_images'],'gaussian',.5,gen)[0].numpy()
        np.testing.assert_array_equal(z['images'][1],expected)
        np.testing.assert_allclose(z['attention'].sum(2),np.ones((4,2)),atol=2e-6)
        np.testing.assert_allclose(z['class_attention'].sum(2),np.ones((4,2)),atol=2e-6)
    evaluation=json.loads((exp.root/'seed_0/evaluation.json').read_text())
    assert 'diagnostics/pca.npz' in evaluation['files'] and 'diagnostics/attention_example.npz' in evaluation['files']
    assert len([name for name in evaluation['files'] if name.startswith('predictions/')])==15


def test_conclusions_use_all_noise_families_and_preserve_research_limits(runtime,toy_run):
    _,report,_=toy_run
    text=' '.join(report['conclusions'])
    for phrase in ('gaussian','salt pepper','occlusion','Clean accuracy','Attention and robustness',
                   'Construction trade-off','not a significance test','cannot establish a universally best'):
        assert phrase in text


def test_uncertainty_band_is_sample_seed_sd_and_not_standard_error(runtime):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots()
    try:
        runtime['reports']._line(ax,[1,2],[[.80,.81,.82],[.89,.90,.91]],'kmeans')
        np.testing.assert_allclose(ax.lines[0].get_ydata(),[.81,.90])
        vertices=ax.collections[0].get_paths()[0].vertices
        for x,low,high in [(1,.80,.82),(2,.89,.91)]:
            y=vertices[vertices[:,0]==x,1]
            assert y.min()==pytest.approx(low) and y.max()==pytest.approx(high)
    finally:plt.close(fig)
    fig,ax=plt.subplots()
    try:
        runtime['reports']._line(ax,[1,2],[[.81],[.90]],'kmeans')
        assert len(ax.collections)==0
    finally:plt.close(fig)


@pytest.fixture(scope='module')
def analysis_runtime(runtime):
    nb=nbformat.read(ANALYSIS_NOTEBOOK,as_version=4)
    cell=next(c for c in nb.cells if 'analysis-module' in c.metadata.get('tags',[]))
    path=Path(runtime['common'].__file__).parent/'fixed_memory_analysis.py'
    path.write_text(cell.source.split('\n',1)[1],encoding='utf-8')
    module=importlib.import_module('fixed_memory_analysis')
    yield module
    sys.modules.pop('fixed_memory_analysis',None)


def test_analysis_notebook_preserves_original_sources_outputs_and_exact_helpers():
    nb=nbformat.read(ANALYSIS_NOTEBOOK,as_version=4);nbformat.validate(nb)
    original=comparison_notebook()
    preserved=nb.cells[1:35]
    assert hashlib.sha256(json.dumps([c.source for c in preserved],ensure_ascii=False).encode()).hexdigest()==(
        '7fcf65239a5f4573ba559d851b821add0ee9f0c1f113a8bd84bdeafa8eeea6e9')
    assert sum(len(c.get('outputs',[])) for c in preserved)==27
    assert nb.metadata.fixed_hopfield_analysis.read_only
    for cell in nb.cells[35:]:
        if cell.cell_type!='code':continue
        assert cell.execution_count is None and not cell.outputs
        source=cell.source.split('\n',1)[1] if cell.source.startswith('%%writefile') else cell.source
        ast.parse(source)
    setup=next(c.source for c in nb.cells if 'analysis-setup' in c.metadata.get('tags',[]))
    assert setup==original.cells[2].source
    readable={c.metadata['tags'][1]:c.source.split('\n',1)[1] for c in nb.cells if 'reference-module' in c.metadata.get('tags',[])}
    assert not any('base64' in c.source for c in nb.cells)
    for cell in original.cells:
        if cell.source.startswith('%%writefile'):
            first,body=cell.source.split('\n',1)
            assert readable[first.split('/')[-1].strip('"')]==body


def test_analysis_arithmetic_and_invalid_inputs(analysis_runtime):
    a=analysis_runtime
    assert len(a.run_analysis_checks())==4
    with pytest.raises(ValueError,match='Recovery'):
        a.recovery_metrics(np.ones((2,3)),np.ones((1,3)),np.ones((2,3)),np.zeros(3))
    with pytest.raises(ValueError,match='Nonfinite'):
        a.recovery_metrics(np.array([[np.nan,0]]),np.ones((1,2)),np.ones((1,2)),np.zeros(2))
    with pytest.raises(ValueError,match='probability'):
        a.attention_metrics([[.6,.6]],[0],[0])
    with pytest.raises(ValueError,match='Agreement'):
        a.prediction_agreement([0,1],[0])
    zero=a.recovery_metrics(np.zeros((1,2)),np.zeros((1,2)),np.zeros((1,2)),np.zeros(2))
    assert zero['distance_delta'].tolist()==[0.]
    assert zero['centered_cosine_delta'].tolist()==[0.]


def test_analysis_missing_artifacts_stop_without_training(analysis_runtime,tmp_path,monkeypatch):
    def forbidden(*a,**kw):raise AssertionError('Analysis must not start training or data loading')
    monkeypatch.setattr(analysis_runtime,'load_mnist',forbidden)
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    analysis=analysis_runtime.RetrievalAnalysis(tmp_path,tmp_path/'data')
    assert not analysis.audit()['ready']
    with pytest.raises(FileNotFoundError,match='ORIGINAL completed run'):
        analysis.run()
    assert not (tmp_path/'retrieval_memory_analysis').exists()


@pytest.fixture(scope='module')
def analysis_cached_run(runtime,tmp_path_factory):
    """Small cached-artifact fixture, not a trained model or a selection benchmark.

    Deliberately constructs simple synthetic banks without invoking any solver.
    This isolates the read-only analysis from platform-specific builder DLLs.
    """
    from types import SimpleNamespace
    c=runtime['common'];pipe=runtime['pipeline']
    cfg=c.make_config('smoke');cfg.update(device='cpu',threads=1)
    root=tmp_path_factory.mktemp('analysis-cached-fixture')
    seed_root=root/'seed_0';seed_root.mkdir()
    g=torch.Generator().manual_seed(61)
    data=(torch.rand(400,1,28,28,generator=g),torch.arange(10).repeat_interleave(40),
          torch.rand(100,1,28,28,generator=g),torch.arange(10).repeat_interleave(10))
    ids={'train':np.concatenate([np.arange(i*40,i*40+32) for i in range(10)]),
         'val':np.concatenate([np.arange(i*40+32,i*40+40) for i in range(10)]),'test':np.arange(100)}
    c.atomic_npz(seed_root/'split_ids.npz',**ids)
    model=c.build_baseline_net(0).eval().requires_grad_(False)
    model_hash=c.state_hash(model)
    protocol=dict(config=cfg,source=c.implementation_identity(),data_sha256=c.array_hash(*data),
                  resolved_device='cpu',dataset='synthetic_artifact_fixture')
    protocol_hash=c.digest(protocol)
    split_hash=c.array_hash(ids['train'],ids['val'],ids['test'])
    key=c.digest(dict(protocol=protocol_hash,seed=0,splits=split_hash))
    torch.save({'model':model.state_dict(),'selected_epoch':cfg['epochs']},seed_root/'model.pt')
    pipe._commit_metadata(seed_root/'model.json',key,['model.pt'],model_sha256=model_hash)
    rng=np.random.default_rng(41)
    labels=data[1][ids['train']].numpy()
    features=rng.normal(size=(320,64)).astype(np.float32)
    arrays=dict(embeddings=features,labels=labels,source_ids=ids['train'],
                center=features.astype(float).mean(0).astype(np.float32))
    c.atomic_npz(seed_root/'embeddings.npz',**arrays)
    pipe._commit_metadata(seed_root/'embeddings.json','fixture',['embeddings.npz'])
    banks={};quality=[]
    for method in c.METHODS:
        for k in cfg['capacities']:
            positions=np.concatenate([np.flatnonzero(labels==digit)[:k] for digit in range(10)])
            values=features[positions].copy()
            if method=='kmeans':
                values=np.concatenate([np.stack([chunk.mean(0) for chunk in np.array_split(features[labels==digit],k)]) for digit in range(10)])
            bank=dict(values=torch.from_numpy(values),labels=torch.from_numpy(labels[positions]),
                      center=torch.from_numpy(arrays['center']),
                      source_ids=np.full(len(positions),-1) if method=='kmeans' else ids['train'][positions])
            banks[(method,k)]=bank
            dest=seed_root/f'banks/{method}_k{k}.npz'
            c.atomic_npz(dest,values=values,labels=labels[positions],source_ids=bank['source_ids'])
            pipe._commit_metadata(dest.with_suffix('.json'),'fixture',[dest.name])
            if k==8:
                quality.append(dict(method=method,**runtime['diagnostics'].euclidean_quality(features,labels,bank,
                    model.head(bank['values']).argmax(1).numpy())))
    conditions=[('clean',0.)]+[(f,l) for f in c.FAMILIES for l in c.GRIDS[f] if l!=0]
    clean=rng.normal(size=(100,64)).astype(np.float32)
    filenames=['metrics.json']
    for kind,level in conditions:
        q=clean.copy() if kind=='clean' else clean+rng.normal(size=clean.shape).astype(np.float32)*float(level)
        query=seed_root/f'queries/test_{kind}_{float(level):g}.npz'
        c.atomic_npz(query,embeddings=q)
        querykey=c.digest(dict(seed_key=key,model=model_hash,split='test',kind=kind,level=level,stream=0))
        pipe._commit_metadata(query.with_suffix('.json'),querykey,[query.name])
        predictions={'direct':c.predict(model,torch.from_numpy(q),'cpu',256)}
        for (method,k),bank in banks.items():
            pred,mass=c.predict(model,torch.from_numpy(q),'cpu',256,bank,20.,return_class_attention=True)
            predictions[f'{method}_k{k}_beta20']=pred
            if k==8:predictions[method+'_class_attention']=mass
        name=f'predictions/{kind}_{float(level):g}.npz'
        c.atomic_npz(seed_root/name,source_ids=ids['test'],labels=data[3].numpy(),**predictions)
        filenames.append(name)
    c.atomic_json(seed_root/'metrics.json',dict(split_sha256=split_hash,model_sha256=model_hash,memory_quality=quality))
    example=runtime['diagnostics'].attention_example(model,torch.from_numpy(np.stack([clean[0],q[0]])),
        {m:banks[(m,8)] for m in c.METHODS},20.,'cpu',256,c.EPSILON)
    c.atomic_npz(seed_root/'diagnostics/attention_example.npz',true_label=np.array(0),source_id=np.array(0),**example)
    filenames.append('diagnostics/attention_example.npz')
    pipe._commit_metadata(seed_root/'evaluation.json','fixture',filenames)
    c.atomic_json(root/'manifest.json',dict(status='complete',protocol=protocol,protocol_sha256=protocol_hash))
    return SimpleNamespace(root=root,cfg=cfg),data


def test_analysis_full_read_only_exports_match_predictions_and_preserve_rng(
        runtime,analysis_runtime,analysis_cached_run,monkeypatch):
    import random
    exp,data=analysis_cached_run
    def forbidden(*a,**kw):raise AssertionError('Analysis tried to train or construct memories')
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'build_bank',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'measured_build',forbidden)
    analysis=analysis_runtime.RetrievalAnalysis(exp.root,exp.root/'unused',allow_smoke=True,data=data)
    assert analysis.audit()['ready']
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in exp.root.rglob('*') if p.is_file()}
    rng=torch.get_rng_state().clone();numpy_rng=np.random.get_state();python_rng=random.getstate()
    report=analysis.run()
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
    np.testing.assert_array_equal(np.random.get_state()[1],numpy_rng[1])
    assert np.random.get_state()[2:]==numpy_rng[2:] and random.getstate()==python_rng
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in before.items())
    manifest=json.loads((report['root']/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['read_only_verified']
    assert len(report['figures'])==7 and all(p.is_file() for p in report['figures'])
    recovery=report['tables']['recovery_per_seed']
    assert len(recovery)==4*15 and (recovery.evaluated==100).all()
    np.testing.assert_allclose(recovery.delta_vs_direct,(recovery.helped-recovery.harmed)/100,atol=1e-12)
    assert (recovery[['helped','harmed','both_correct','both_wrong']].sum(axis=1)==100).all()
    agreement=report['tables']['agreement_k1_k8']
    np.testing.assert_allclose(agreement.agreement_percent+agreement.changed_percent,100.)
    assert len(report['tables']['capacity_per_seed'])==4*4
    assert len(report['tables']['pairwise_method_agreement'])==6*15
    assert set(report['tables']['memory_entries'].vector_kind)=={'training_exemplar','synthetic_centroid'}
    assert all(hashlib.sha256((report['root']/name).read_bytes()).hexdigest()==sha for name,sha in manifest['files'].items())
    assert 'SMOKE ANALYSIS ONLY' in ' '.join(report['findings'])
    # Execute the notebook's display/export cells too, so table-column mistakes are caught.
    from IPython.display import Image,Markdown
    shown=[]
    scope=dict(ANALYSIS_REPORT=report,ANALYSIS_TABLES=report['tables'],display=shown.append,
               Image=Image,Markdown=Markdown)
    nb=nbformat.read(ANALYSIS_NOTEBOOK,as_version=4)
    for cell in nb.cells[35:]:
        if cell.cell_type=='code' and not cell.metadata.get('tags'):
            exec(compile(cell.source,'<analysis display cell>','exec'),scope)
    assert len(shown)>=15


SWEEP_NOTEBOOK=ROOT/'notebooks/fixed_hopfield_prototype_comparison.ipynb'


@pytest.fixture(scope='module')
def sweep_runtime(runtime):
    nb=nbformat.read(SWEEP_NOTEBOOK,as_version=4)
    cell=next(c for c in nb.cells if 'sweep-module' in c.metadata.get('tags',[]))
    path=Path(runtime['common'].__file__).parent/'fixed_memory_sweep.py'
    path.write_text(cell.source.split('\n',1)[1],encoding='utf8')
    module=importlib.import_module('fixed_memory_sweep')
    yield module
    sys.modules.pop('fixed_memory_sweep',None)


def test_sweep_notebook_uses_attached_original_and_reports_all_combinations():
    nb=nbformat.read(SWEEP_NOTEBOOK,as_version=4);nbformat.validate(nb)
    assert nb.cells[1:35]==comparison_notebook().cells
    assert sum(len(c.get('outputs',[])) for c in nb.cells[1:35])==27
    meta=nb.metadata.fixed_hopfield_sweep
    assert meta.betas==[5,20,50,100] and meta.gaussian_sigmas==[.1,.3,.5,.8]
    assert meta.steps==[1,2,3,4] and meta.seeds==[0,1,2]
    assert meta.capacity==8 and not meta.selection_performed
    for cell in nb.cells[35:]:
        if cell.cell_type!='code':continue
        assert cell.execution_count is None and not cell.outputs
        source=cell.source.split('\n',1)[1] if cell.source.startswith('%%writefile') else cell.source
        ast.parse(source)


def test_sweep_multi_step_formula_and_label_free_queries(sweep_runtime,runtime):
    s=sweep_runtime
    assert len(s.run_sweep_checks())==4
    q=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True)
    m=torch.tensor([[2.,1.],[-1.,2.],[-2.,-1.]])
    center=torch.tensor([.1,.4]);before=m.clone()
    trace=s.retrieval_trace(q,m,center,20.,[1,2,3,4],1e-8)
    ref=q.detach()
    for step in (1,2,3,4):
        ref=runtime['common'].retrieve(ref,m,center,20.)
        torch.testing.assert_close(trace[step],ref,rtol=0,atol=0)
        assert not trace[step].requires_grad
    torch.testing.assert_close(m,before,rtol=0,atol=0)
    assert 'labels' not in inspect.signature(s.retrieval_trace).parameters


@pytest.mark.parametrize('change',[{'betas':[0,20]},{'betas':[20,20]},
    {'steps':[0,1]},{'steps':[2,3]},{'gaussian_sigmas':[.1,.5]},
    {'gaussian_sigmas':[0.]},{'gaussian_sigmas':[0.,float('nan')]},
    {'capacity':16},{'unknown':1}])
def test_sweep_rejects_invalid_settings(sweep_runtime,change):
    cfg=sweep_runtime.default_sweep_config();cfg.update(change)
    with pytest.raises(ValueError):sweep_runtime.validate_sweep_config(cfg)


def test_sweep_summary_uses_sample_seed_sd_and_never_filters_bad_results(sweep_runtime):
    rows=[]
    for seed,accuracy in enumerate((.7,.8,.9)):
        for sigma in (0.,.1):
            rows.append(dict(seed=seed,sigma=sigma,method='kmeans',beta=20.,steps=1,
                accuracy=accuracy,direct_accuracy=.9,delta_vs_direct=accuracy-.9,
                helped=0,harmed=int(round((.9-accuracy)*10)),both_correct=7,both_wrong=1,evaluated=10))
    _,summary,direct=sweep_runtime.summarize_sweep(rows)
    assert len(summary)==2 and summary.seed_count.tolist()==[3,3]
    np.testing.assert_allclose(summary.accuracy_mean,[.8,.8])
    np.testing.assert_allclose(summary.accuracy_sd,[.1,.1])
    assert summary.clean_loss_over_0_5pp.all()  # Still present, not filtered.
    assert len(direct)==2 and direct['count'].tolist()==[3,3]


def test_sweep_finds_moved_original_but_does_not_substitute_other_models(sweep_runtime,tmp_path):
    s=sweep_runtime
    missing=tmp_path/'old_location'/'original_id'
    reports=tmp_path/'mounted_reports'
    def manifest(directory):
        directory.mkdir(parents=True)
        (directory/'manifest.json').write_text(json.dumps(dict(status='complete',protocol={'config':dict(
            profile='full_v2_5ep',epochs=5,seeds=[0,1,2],main_capacity=8)})))
    another=reports/'full_v2_5ep'/'different_id';manifest(another)
    result=s.discover_source_run(missing,search_roots=[reports])
    assert result['path']==missing.resolve() and result['candidates']==[another.resolve()]
    moved=reports/'full_v2_5ep'/'original_id';manifest(moved)
    assert s.discover_source_run(missing,search_roots=[reports])['path']==moved.resolve()
    assert s.discover_source_run(missing,active_run=another,search_roots=[reports])['path']==another.resolve()
    explicit=tmp_path/'explicit_missing'
    assert s.discover_source_run(missing,source_run=explicit,active_run=another,search_roots=[reports])['path']==explicit.resolve()


def test_sweep_audit_distinguishes_missing_models_from_only_missing_dataset(
        sweep_runtime,analysis_cached_run,tmp_path):
    s=sweep_runtime;exp,data=analysis_cached_run
    absent=s.FixedMemorySweep(tmp_path/'absent',tmp_path/'data',allow_smoke=True)
    audit=absent.audit();message=s.audit_message(audit)
    assert not audit['ready'] and audit['missing_artifacts'] and not audit['missing_data']
    assert str(tmp_path/'absent/manifest.json') in message and 'downloaded .ipynb' in message
    available=s.FixedMemorySweep(exp.root,tmp_path/'data',allow_smoke=True)
    audit=available.audit()
    assert not audit['missing_artifacts'] and len(audit['missing_data'])==4
    assert 'retraining is unnecessary' in s.audit_message(audit)
    for name in ('train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte'):
        path=tmp_path/'existing_data/MNIST/raw'/name;path.parent.mkdir(parents=True,exist_ok=True);path.touch()
    assert s.discover_data_directory(tmp_path/'missing_data',[tmp_path/'existing_data'])==tmp_path/'existing_data'


def test_sweep_audit_reports_missing_committed_dependencies(sweep_runtime,analysis_cached_run,tmp_path):
    import shutil
    s=sweep_runtime;exp,data=analysis_cached_run
    source=tmp_path/'saved_run'
    shutil.copytree(exp.root/'seed_0',source/'seed_0')
    shutil.copyfile(exp.root/'manifest.json',source/'manifest.json')
    meta_path=source/'seed_0/model.json'
    meta=json.loads(meta_path.read_text());meta['files']['missing_training_history.json']='not_available'
    meta_path.write_text(json.dumps(meta))
    audit=s.FixedMemorySweep(source,tmp_path/'data',allow_smoke=True,data=data).audit()
    assert str(source/'seed_0/missing_training_history.json') in audit['missing_artifacts']


def test_sweep_fresh_source_requires_explicit_enable_and_preserves_original_runs(
        sweep_runtime,runtime,analysis_cached_run,tmp_path,monkeypatch):
    s=sweep_runtime;exp,_=analysis_cached_run
    def forbidden(*a,**kw):raise AssertionError('No source creation should occur here')
    monkeypatch.setattr(runtime['pipeline'],'Experiment',forbidden)
    with pytest.raises(RuntimeError,match='CREATE_NEW_SOURCE = True'):
        s.prepare_fresh_source(tmp_path,tmp_path/'data')
    before=(exp.root/'manifest.json').read_bytes()
    with pytest.raises(ValueError,match='original comparison runs are read-only'):
        s.prepare_fresh_source(tmp_path,tmp_path/'data',enabled=True,resume_run=exp.root)
    assert (exp.root/'manifest.json').read_bytes()==before
    assert not s.source_ready({'status':'source_ready'})


def test_sweep_fresh_source_prepares_three_cnns_and_only_four_main_banks(
        sweep_runtime,runtime,tmp_path,monkeypatch):
    """Exercise orchestration with a stub, without claiming a local FasterPAM benchmark."""
    s=sweep_runtime;calls=[]
    class SourceStages:
        def __init__(self,cfg,root,data_dir,**kw):
            self.root=Path(root)/'prepared_source';self.root.mkdir(parents=True,exist_ok=True)
            self.manifest={};calls.append(('settings',cfg['epochs'],tuple(cfg['seeds'])))
        def prepare_seed(self,seed):
            calls.append(('prepare',seed));return {'seed':seed}
        def bank(self,p,method,k):calls.append(('bank',p['seed'],method,k))
        def run(self):raise AssertionError('The old full capacity/test benchmark should not be run')
    monkeypatch.setattr(runtime['pipeline'],'Experiment',SourceStages)
    before=torch.get_rng_state().clone()
    root=s.prepare_fresh_source(tmp_path,tmp_path/'data',enabled=True)
    torch.testing.assert_close(torch.get_rng_state(),before,rtol=0,atol=0)
    assert calls[0]==('settings',5,(0,1,2))
    assert [c for c in calls if c[0]=='prepare']==[('prepare',0),('prepare',1),('prepare',2)]
    assert [c for c in calls if c[0]=='bank']==[('bank',seed,m,8) for seed in (0,1,2) for m in runtime['common'].METHODS]
    manifest=json.loads((root/'manifest.json').read_text())
    assert manifest['status']=='source_ready' and s.source_ready(manifest)
    assert manifest['source_role']==s.SOURCE_ROLE and not manifest['original_comparison_completed']


def test_sweep_fresh_source_failure_is_recorded_for_explicit_resume(
        sweep_runtime,runtime,tmp_path,monkeypatch):
    s=sweep_runtime
    class FailedSource:
        def __init__(self,*args,**kw):
            self.root=tmp_path/'failed_source';self.root.mkdir();self.manifest={}
        def prepare_seed(self,seed):return {'seed':seed}
        def bank(self,*args):raise RuntimeError('fixture bank construction failure')
    monkeypatch.setattr(runtime['pipeline'],'Experiment',FailedSource)
    with pytest.raises(RuntimeError,match='fixture bank construction failure'):
        s.prepare_fresh_source(tmp_path,tmp_path/'data',enabled=True)
    manifest=json.loads((tmp_path/'failed_source/manifest.json').read_text())
    assert manifest['status']=='source_failed' and not s.source_ready(manifest)
    assert manifest['source_role']==s.SOURCE_ROLE
    assert manifest['error_type']=='RuntimeError'


def test_sweep_cached_end_to_end_cross_product_new_noise_exports_and_resume(
        runtime,sweep_runtime,analysis_cached_run,monkeypatch):
    from IPython.display import Image,Markdown
    s=sweep_runtime;exp,data=analysis_cached_run
    cfg=s.default_sweep_config()
    sweep=s.FixedMemorySweep(exp.root,exp.root/'unused',cfg,allow_smoke=True,data=data,device='cpu')
    def forbidden(*a,**kw):raise AssertionError('Sweep must not train or build memories')
    monkeypatch.setattr(torch.optim,'Adam',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'build_bank',forbidden)
    monkeypatch.setattr(runtime['pipeline'],'measured_build',forbidden)
    before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in exp.root.rglob('*') if p.is_file()}
    rng=torch.get_rng_state().clone()
    report=sweep.run()
    torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
    assert len(report['per_seed'])==4*4*4*5
    assert len(report['summary'])==4*4*4*5
    assert len(report['summary'][report['summary'].sigma.ne(0)])==256
    assert set(report['per_seed'].steps)=={1,2,3,4}
    assert set(report['per_seed'].sigma)=={0.,.1,.3,.5,.8}
    assert not report['per_seed'].duplicated(['seed','sigma','method','beta','steps']).any()
    assert (report['per_seed'].evaluated==100).all()
    np.testing.assert_allclose(report['per_seed'].delta_vs_direct,
        (report['per_seed'].helped-report['per_seed'].harmed)/100,atol=1e-12)
    assert len(report['figures'])==4 and all(p.is_file() for p in report['figures'])
    assert (report['root']/'queries/seed_0/test_gaussian_0.8.npz').is_file()
    assert not (report['root']/'queries/seed_0/test_gaussian_0.1.npz').exists()  # Reused original cache.
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in before.items())
    manifest=json.loads((report['root']/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['read_only_verified']
    assert not manifest['selection_performed']
    assert all(hashlib.sha256((report['root']/name).read_bytes()).hexdigest()==sha for name,sha in manifest['files'].items())
    resumed=s.FixedMemorySweep(exp.root,exp.root/'unused',cfg,allow_smoke=True,data=data,device='cpu',resume=report['root'])
    monkeypatch.setattr(resumed,'_condition',forbidden)
    assert resumed.run()['per_seed'].equals(report['per_seed'])
    scope=dict(SWEEP_REPORT=report,SUMMARY=report['summary'],SWEEP_CONFIG=cfg,
               display=lambda *args:None,Image=Image,Markdown=Markdown)
    nb=nbformat.read(SWEEP_NOTEBOOK,as_version=4)
    for cell in nb.cells:
        if cell.cell_type=='code' and any(t in cell.metadata.get('tags',[]) for t in (
                'sweep-direct-display','sweep-beta-display','sweep-step-display','sweep-error-display','sweep-export')):
            exec(compile(cell.source,'<sweep display cell>','exec'),scope)
