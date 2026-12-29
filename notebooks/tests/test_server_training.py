"""Exercise the real server workflow and epoch-resume path without downloads."""
from pathlib import Path
import subprocess
import sys
import pytest

ROOT = Path(__file__).resolve().parents[2]


COMMON = r'''
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
import torch
root, work = map(Path, sys.argv[1:])
spec=importlib.util.spec_from_file_location('server_workflow',root/'notebooks/prepare_full_experiment.py')
server=importlib.util.module_from_spec(spec); spec.loader.exec_module(server)
from fh_common import make_config, state_hash
from fh_pipeline import Experiment
import fh_pipeline

cfg=make_config('full_v2_5ep')
assert cfg['train_per_class'] is None and cfg['val_size']==5000
assert cfg['epochs']==5 and cfg['seeds']==[0,1,2]
server_cfg=make_config('server_v1')
assert server_cfg['epochs']==20 and server_cfg['train_per_class'] is None
assert server.conditions()[0]==('clean',0.)
g=torch.Generator().manual_seed(410)
train_y=torch.arange(10).repeat_interleave(40)
test_y=torch.arange(10).repeat_interleave(10)
data=(torch.rand(400,1,28,28,generator=g),train_y,torch.rand(100,1,28,28,generator=g),test_y)

'''

def run_case(code, tmp_path):
    return subprocess.run([sys.executable, '-X', 'faulthandler', "-c", COMMON+code, str(ROOT), str(tmp_path)],
                          cwd=ROOT, text=True, capture_output=True, timeout=180)

def test_deterministic_epoch_resume(tmp_path):
    code = r'''
fh_pipeline.run_correctness_checks=lambda: dict(unit_test_training_only=True)
# Interrupt immediately after committing an epoch, then compare to an uninterrupted run.
cfg=make_config('smoke_v2'); cfg.update(epochs=2,device='cpu',capacities=[8],betas=[20.],threads=1)
reference=Experiment(cfg,work/'reference',work,data=data)
expected=reference.prepare_seed(0)
expected_hash=state_hash(expected['model'])
crashed=Experiment(cfg,work/'crashed',work,data=data)
save=fh_pipeline.torch.save
def interrupted(obj,path,*args,**kwargs):
    if Path(path).name=='training_resume.pending.pt' and obj['completed_epoch']==2:
        raise KeyboardInterrupt('Synthetic interruption before epoch-2 checkpoint commit')
    return save(obj,path,*args,**kwargs)
fh_pipeline.torch.save=interrupted
try:
    try: crashed.prepare_seed(0)
    except KeyboardInterrupt: pass
    else: raise AssertionError('Expected interruption')
finally: fh_pipeline.torch.save=save
partial=torch.load(crashed.root/'seed_0/training_resume.pt',weights_only=True)
assert partial['completed_epoch']==1
resumed=Experiment(cfg,work/'crashed',work,resume_run=crashed.root,data=data)
actual=resumed.prepare_seed(0)
assert state_hash(actual['model'])==expected_hash
np.testing.assert_array_equal(actual['arrays']['embeddings'],expected['arrays']['embeddings'])

'''
    result = run_case(code, tmp_path)
    assert result.returncode == 0, result.stdout[-5000:]+'\n'+result.stderr[-5000:]

def test_full_server_integration(tmp_path):
    code = r'''
try:
    import kmedoids
    kmedoids.fasterpam(np.array([[0.,1.],[1.,0.]],dtype=np.float64),1)
except ImportError as error:
    if 'Application Control' in str(error):
        print('WINDOWS_APPLICATION_CONTROL_BLOCK',flush=True)
        sys.exit(77)
    raise
# End-to-end preparation uses the actual four builders and exports reader-compatible artifacts.
try:
    server.prepare(work/'gated',work,device='cpu',smoke=True,data=data,min_validation=1.)
except ValueError as error: assert 'Validation accuracy below' in str(error)
else: raise AssertionError('Weak synthetic model passed the validation export gate')
gated=Path(json.loads((work/'gated/latest_run.json').read_text())['run_dir'])
assert json.loads((gated/'manifest.json').read_text())['status']=='source_failed'
assert (gated/'seed_0/model.pt').exists() and not (work/'gated/portable').exists()
run=server.prepare(work/'bundle',work,device='cpu',smoke=True,data=data,resume='latest')
manifest=json.loads((run/'manifest.json').read_text())
assert manifest['status']=='source_ready' and manifest['prepared_seeds']==[0]
assert (run/'seed_0/model.pt').is_file()
with np.load(run/'seed_0/embeddings.npz') as a: assert a['embeddings'].shape==(320,64)
for name in ['kmeans','herding','kcenter','kmedoids']:
    with np.load(run/f'seed_0/banks/{name}_k8.npz') as a: assert a['values'].shape==(80,64)
import pandas as pd
from dashboard.service import DashboardService
rows=pd.read_csv(run/'accuracy.csv')
assert len(rows)==50 and set(rows['n'])=={100}
assert set(rows['method'])=={'direct','kmeans','herding','kcenter','kmedoids'}
# The desktop can load the generated source and its freshly encoded query conditions.
service=DashboardService(run,work,allow_smoke=True,data=data)
assert len(service.rows)==50
preview=service.preview_query(index=0,kind='salt_pepper',level=.15,noise_seed=1729)
result=service.query_memory(preview,0,8,20.,1)
assert len(result['methods'])==4
from hopfieldpc.bundles import import_bundle, validate_bundle
from dashboard.service import open_service
archive=next((work/'bundle/portable').glob('*.zip'))
installed=import_bundle(archive,work/'local/bundles')
offline=open_service(installed,work/'no_dataset_here',allow_smoke=True)
assert offline.dataset_name=='MNIST'
offline_preview=offline.preview_query(index=0,kind='salt_pepper',level=.15,noise_seed=1729)
np.testing.assert_array_equal(preview['noisy'],offline_preview['noisy'])
offline_result=offline.query_memory(offline_preview,0,8,20.,1)
from dashboard.app import prepare_view
for view in offline.supported_views:
    rendered=prepare_view(offline,view,offline.settings[0],0,None,'all','kmeans',False,'level',
        query=dict(index=0,kind='clean',level=0))
    assert rendered.figure() is not None,view
for method in result['methods']:
    np.testing.assert_allclose(result['methods'][method]['retrieved_vector'],offline_result['methods'][method]['retrieved_vector'],atol=1e-6)
assert all(not p.requires_grad for p in offline.model.parameters())
# The second dataset gets its own normalization, classes, weights and banks.
fashion_run=server.prepare(work/'fashion',work,device='cpu',smoke=True,data=data,dataset='fashion-mnist')
fashion_archive=next((work/'fashion/portable').glob('*.zip'))
fashion_folder=import_bundle(fashion_archive,work/'local/bundles')
fashion=open_service(fashion_folder,work/'no_dataset_here',allow_smoke=True)
assert fashion.class_names[0]=='T-shirt/top'
assert fashion.model.encoder.pixel_mean==.5 and fashion.model.encoder.pixel_std==.5
fp=fashion.preview_query(index=0,kind='clean',level=0)
fq=fashion.query_memory(fp,0,8,20.,1)
assert fq['direct']['prediction_name']==fashion.class_names[fq['direct']['prediction']]
assert fashion.cfg['seeds']==[0]
data_path=fashion_folder/'banks/kmeans.npz'
original_bytes=data_path.read_bytes();data_path.write_bytes(original_bytes+b'corrupt')
try: validate_bundle(fashion_folder)
except ValueError: pass
else: raise AssertionError('Corrupt bundle was accepted')
data_path.write_bytes(original_bytes)
again=server.prepare(work/'bundle',work,device='cpu',resume='latest',smoke=True,data=data)
assert again==run
print('Server workflow, all builders, UI reader, and deterministic epoch resume passed.')'''
    result = run_case(code, tmp_path)
    if result.returncode == 77 and 'WINDOWS_APPLICATION_CONTROL_BLOCK' in result.stdout:
        pytest.skip('Windows Application Control blocks K-medoids; run integration on Linux')
    assert result.returncode == 0, result.stdout[-5000:]+'\n'+result.stderr[-5000:]
