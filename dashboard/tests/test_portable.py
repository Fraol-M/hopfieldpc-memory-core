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


def test_ui_switches_models_and_class_names(bundles,monkeypatch):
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
    finally: app.close()
