"""Tiny independent numerical checks run before any MNIST download or training."""
import numpy as np
import torch
from fh_common import METHODS, array_hash, retrieve, state_hash
from fh_builders import select_class, build_bank


def run_correctness_checks():
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            return _checks()
    finally:
        torch.set_num_threads(previous_threads)


def _checks():
    results = []
    x = np.array([[-4.,0.],[-2.,0.],[2.,0.],[4.,0.]],dtype=np.float32)
    centroids,_,_ = select_class(x,2,'kmeans',0)
    np.testing.assert_allclose(centroids[np.argsort(centroids[:,0])], [[-3.,0.],[3.,0.]],atol=1e-6)
    results.append('K-means: expected two centroids (-3,0) and (3,0)')

    x = np.array([[0.,0.],[1.,0.],[2.,0.],[10.,0.],[11.,0.],[12.,0.]],dtype=np.float32)
    medoids,ids,_ = select_class(x,2,'kmedoids',0)
    np.testing.assert_array_equal(medoids,x[ids])
    objective = np.linalg.norm(x[:,None]-medoids[None],axis=2).min(1).sum()
    initial = np.linalg.norm(x[:,None]-x[[0,1]][None],axis=2).min(1).sum()
    assert objective < initial and objective <= 4.00001
    results.append('K-medoids: actual exemplars, sum-distance objective 4 versus poor reference 32')

    h = np.array([[0.,0.],[1.,0.],[3.,0.],[4.,0.]],dtype=np.float32)
    representatives,_,_ = select_class(h,2,'herding',0)
    np.testing.assert_allclose(representatives.mean(0),h.mean(0),atol=1e-7)
    results.append('Herding: two exemplars exactly match this fixture mean')

    k = np.array([[0.,0.],[1.,0.],[4.,0.],[10.,0.]],dtype=np.float32)
    _,ids,_ = select_class(k,3,'kcenter',0)
    assert ids.tolist()==[2,3,0]
    for step in range(1,len(ids)):
        distances = np.linalg.norm(k[:,None]-k[ids[:step]][None],axis=2).min(1)
        distances[ids[:step]] = -np.inf
        assert ids[step]==distances.argmax()
    results.append('K-center: starts at 4, then farthest uncovered 10, then 0')

    m = torch.tensor([[2.,0.],[0.,2.],[-2.,0.],[0.,-2.]])
    c = torch.tensor([.2,-.1]); q = torch.tensor([[1.,1.],[-1.,2.]])
    actual, weights = retrieve(q,m,c,5.,return_attention=True)
    qq=(q-c).double().numpy(); mm=(m-c).double().numpy()
    qq/=np.linalg.norm(qq,axis=1,keepdims=True);mm/=np.linalg.norm(mm,axis=1,keepdims=True)
    scores=5*qq @ mm.T;scores-=scores.max(1,keepdims=True)
    independent=np.exp(scores);independent/=independent.sum(1,keepdims=True)
    np.testing.assert_allclose(weights.numpy(),independent,atol=2e-6)
    np.testing.assert_allclose(actual.numpy(),independent @ m.numpy(),atol=2e-6)
    torch.testing.assert_close(actual,retrieve(q,m,c,5.),rtol=0,atol=0)
    results.append('Hopfield: independent centered-cosine softmax and raw weighted sum; optional weights preserve output')

    z=np.concatenate([x+np.array([20*j,0],dtype=np.float32) for j in range(3)])
    labels=np.repeat(np.arange(3),len(x)); source=np.arange(len(z))
    head=torch.nn.Linear(2,3).eval().requires_grad_(False)
    before_model=state_hash(head)
    for method in METHODS:
        bank=build_bank(z,labels,source,method,2,0,classes=3)
        assert bank['values'].shape==(6,2) and np.bincount(bank['labels']).tolist()==[2,2,2]
        before=array_hash(bank['values'],bank['labels'],bank['source_ids'])
        with torch.no_grad():
            head(retrieve(torch.from_numpy(z[:2]),torch.from_numpy(bank['values']),
                          torch.from_numpy(z.mean(0)),5.))
        assert before==array_hash(bank['values'],bank['labels'],bank['source_ids'])
        assert before_model==state_hash(head)
    results.append('All four banks: exact per-class counts; frozen classifier and vectors unchanged by evaluation')
    return dict(passed=len(results), checks=results, data='manually verifiable synthetic fixtures')
