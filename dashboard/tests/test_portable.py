"""Offline artifact integrity and dataset switching without training/downloads."""
import csv
import json
from pathlib import Path
import sys
import time
import tkinter as tk
import zipfile

import numpy as np
import pytest
import torch

from benchmarks.datasets import DATASETS, build_dataset_model
from hopfieldpc.bundles import FORMAT, import_bundle, sha, validate_bundle


@pytest.fixture(scope='module')
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp('portable-ui')
    for key, spec in DATASETS.items():
        folder = root/'bundles'/key; (folder/'banks').mkdir(parents=True)
        g = torch.Generator().manual_seed(24)
        images = torch.randint(0,256,(100,1,28,28),generator=g,dtype=torch.uint8)
        labels = np.repeat(np.arange(10),10)
        model = build_dataset_model(0,key).eval().requires_grad_(False)
        with torch.inference_mode(): z = model.encoder(images.float()/255).numpy()
        center=z.mean(0)
        np.savez_compressed(folder/'pixels.npz',train_images=images.numpy(),train_labels=labels,
                            test_images=images[:10].numpy(),test_labels=labels[:10])
        np.savez_compressed(folder/'embeddings.npz',embeddings=z,labels=labels,source_ids=np.arange(100),center=center)
        ids=np.concatenate([np.arange(c*10,c*10+8) for c in range(10)])
        for method in ('kmeans','herding','kcenter','kmedoids'):
            np.savez_compressed(folder/f'banks/{method}.npz',values=z[ids],labels=labels[ids],
                                source_ids=np.full(80,-1) if method=='kmeans' else ids,preview_source_ids=ids)
        torch.save(model.state_dict(),folder/'weights.pt')
        tables = {
            'accuracy.csv': [dict(seed=0,method=method,kind=kind,level=level,k=0 if method=='direct' else 8,
                                  beta=0 if method=='direct' else 20.,accuracy=.5)
                             for method in ('direct','kmeans','herding','kcenter','kmedoids')
                             for kind,level in [('clean',0.),('gaussian',.1)]],
            'training_history.csv': [dict(seed=0,epoch=1,direct_loss=1.,clean_val_accuracy=.5)],
            'construction.csv': [dict(seed=0,method=method,k=8,construction_seconds=.1,
                                      incremental_peak_rss_bytes=1024,prototype_vector_bytes=80*64*4)
                                 for method in ('kmeans','herding','kcenter','kmedoids')],
        }
        for name,rows in tables.items():
            with (folder/name).open('w',newline='',encoding='utf8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        files={p.relative_to(folder).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in folder.rglob('*') if p.is_file()}
        config=dict(profile='smoke_v2',epochs=1,seeds=[0],main_capacity=8,main_beta=20.,
                    capacities=[8],betas=[5.,20.,50.,100.],num_classes=10,epsilon=1e-8,threads=1)
        manifest=dict(format=FORMAT,architecture='cnn-28x28-64-v1',dataset_key=key,dataset=spec['name'],
                      class_names=spec['classes'],normalization=spec['normalization'],config=config,
                      seed=0,training_embeddings=100,source_run='synthetic_ui_fixture',files=files)
        (folder/'bundle.json').write_text(json.dumps(manifest),encoding='utf8')
    return root


def test_offline_model_and_labels_match_dataset(bundles, monkeypatch):
    import benchmarks.datasets as datasets
    from dashboard.service import open_service
    from dashboard.app import prepare_view
    monkeypatch.setattr(datasets,'load_dataset',lambda *a,**k:pytest.fail('Offline query attempted a dataset load'))
    for key, spec in DATASETS.items():
        service=open_service(bundles/'bundles'/key, bundles/'missing_data', allow_smoke=True)
        preview=service.preview_query(kind='gaussian',level=.2,noise_seed=2)
        result=service.query_memory(preview,0,8,20.,1)
        assert service.class_names==spec['classes']
        assert result['direct']['prediction_name']==spec['classes'][result['direct']['prediction']]
        assert all(not p.requires_grad for p in service.model.parameters())
        for view in service.supported_views:
            rendered=prepare_view(service,view,service.settings[0],0,None,'all','kmeans',False,'level',
                                  query=dict(index=0,kind='clean',level=0))
            assert rendered.figure() is not None,view


def test_corruption_and_archive_traversal_are_rejected(bundles,tmp_path):
    folder=bundles/'bundles/mnist'
    path=folder/'weights.pt'; content=path.read_bytes()
    try:
        path.write_bytes(content+b'x')
        with pytest.raises(ValueError,match='checksum'): validate_bundle(folder)
    finally: path.write_bytes(content)
    archive=tmp_path/'bad.zip'
    manifest=dict(files={'../outside':dict(bytes=1,sha256='x')})
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('bundle.json',json.dumps(manifest)); z.writestr('../outside',b'x')
    with pytest.raises(ValueError,match='Unsafe'): import_bundle(archive,tmp_path/'installed')
    assert not (tmp_path/'outside').exists()


def save_recall(folder, model, seed, *, runtime='test'):
    path = folder / model['dataset_key'] / f'seed_{seed}' / 'full'
    path.mkdir(parents=True)
    methods = ('kmeans', 'herding', 'kcenter', 'kmedoids')
    source = f'training/seed_{seed}'
    cfg = dict(profile='full', reads=3, scores=['centered_cosine'], seed=0, noise_seed=1729,
               source=f'{source}/embeddings.npz',
               extra_banks={m:dict(path=f'{source}/banks/{m}_k8.npz') for m in methods})
    manifest = dict(config=cfg, runtime_sha256=runtime, center_policy='fixed', row_identity='row',
                    noise_definition='q=x+sigma*norm(x)*unit_gaussian_direction',
                    input_sha256=dict(original=model['files']['embeddings.npz']['sha256'],
                                      **{m:'test' for m in methods}))
    (path/'manifest.json').write_text(json.dumps(manifest))
    rows = []
    for method in ('original', *methods):
        for noise in [0., .35]:
            for n in ([10,100] if not noise else [100]) if method == 'original' else [80]:
                for read in range(1,4):
                    rows.append(dict(bank=method, n=n, score='centered_cosine', beta=200., noise=noise,
                                     read=read, tested_rows=n, complete=True, top1_row=1.-.1*(read-1)-.2*seed,
                                     relative_l2=.01*read))
    with (path/'summary.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_recall_uses_matched_seeds_and_rejects_bad_rows(tmp_path, bundles):
    from dashboard.recall import load_recall
    from dashboard.service import Unavailable
    model=json.loads((bundles/'bundles/mnist/bundle.json').read_text())
    model['config']['seeds']=[0,1,2]
    base=tmp_path/'artifacts/recall_results_test'
    for seed in range(3):
        current=dict(model, seed=seed, files={'embeddings.npz':dict(sha256=f'features-{seed}')})
        dest=tmp_path/'bundles'/str(seed)
        dest.mkdir(parents=True)
        (dest/'bundle.json').write_text(json.dumps(current))
        folder=save_recall(base,current,seed)
        if seed==0:
            selected=current
            csv_path=folder/'summary.csv'
            assert load_recall(selected,tmp_path).seeds==(0,)
    report=load_recall(selected,tmp_path)
    settings=dict(noise=0.,size=100,beta=200.,prototypes=False)
    mean=report.summary(**settings,average=True)
    np.testing.assert_allclose(mean.selection,[.8,.7,.6])
    np.testing.assert_allclose(mean.selection_sd,[.2,.2,.2])
    np.testing.assert_allclose(report.summary(**settings,average=False).selection,[1.,.9,.8])
    with pytest.raises(Unavailable,match='no complete'):
        report.summary(prototypes=False,noise=.35,size=10,beta=200,average=True)
    meta=folder/'manifest.json'
    altered=json.loads(meta.read_text())
    altered['runtime_sha256']='other'
    meta.write_text(json.dumps(altered))
    assert load_recall(selected,tmp_path).seeds==(0,)
    with pytest.raises(Unavailable,match='different training embeddings'):
        load_recall(model,tmp_path)
    source=csv_path.read_text()
    for bad in (source.replace('True','False',1),source+source.splitlines()[1]+'\n',source.replace('1.0,0.01','nan,0.01',1)):
        csv_path.write_text(bad)
        with pytest.raises(Unavailable,match='invalid measurements'):
            load_recall(selected,tmp_path)


def test_ui_switches_models_and_class_names(bundles,monkeypatch,tmp_path):
    from dashboard import app as ui
    monkeypatch.setattr(ui,'ROOT',bundles)
    try: root=tk.Tk()
    except tk.TclError as error: pytest.skip(str(error))
    root.withdraw(); app=ui.DashboardApp(root)
    def wait():
        until=time.monotonic()+40
        while app.busy and time.monotonic()<until: root.update(); time.sleep(.01)
        root.update(); assert not app.busy,app.caption.get()
    try:
        app.source.set(str(bundles/'bundles/mnist')); app.allow_smoke.set(True)
        app.load_button.invoke(); wait()
        assert app.service.dataset_key=='mnist',app.caption.get()
        assert app.view.get()=='Live query'
        label=next(label for label,path in app.dataset_lookup.items() if path==bundles/'bundles/fashion-mnist')
        app.dataset_choice.set(label); app._dataset_changed(); wait()
        assert app.service.dataset_key=='fashion-mnist',app.caption.get()
        assert '0 · T-shirt/top' in app.live_class_combo['values']
        assert app.current_result.detail['result']['direct']['prediction_name'] in DATASETS['fashion-mnist']['classes']
        assert app.live_noise.get()=='None'
        assert not app.paths_panel.winfo_manager()
        assert not app.toolbar.winfo_manager()
        app.tabs['Recall'].invoke(); wait()
        assert 'No saved recall results' in app.caption.get()
        assert app.current_figure is None
        save_recall(tmp_path,app.service.bundle,0)
        monkeypatch.setattr(ui.filedialog,'askdirectory',lambda **kwargs:str(tmp_path))
        app._choose_recall_folder(); wait()
        assert app.view.get()=='Recall'
        assert app.current_table.attrs['dataset']=='Fashion-MNIST'
        assert app.current_table.attrs['seeds']==(0,)
        assert app.recall_fields['size']['values']==('100','10')
        np.testing.assert_allclose([b.get_height() for b in app.current_figure.axes[0].patches],[1.,.9,.8])
        app.recall_fields['noise'].set('0.35')
        app._recall_changed()
        assert app.recall_fields['size']['values']==('100',)
        app.recall_fields['bank'].set('Prototype banks')
        app._recall_changed()
        assert len(app.current_table)==12
        assert app.current_table.attrs['size']==80
        assert len(app.current_figure.axes[0].texts)==12
        app.tabs['Training'].invoke(); wait()
        assert not app.view_controls.winfo_manager()
        app.tabs['Live query'].invoke(); wait()
        assert app.current_result.detail['result']['preview']['kind']=='clean'
    finally: app.close()
