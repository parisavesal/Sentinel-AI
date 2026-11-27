import numpy as np
import pytest
from fastapi.testclient import TestClient
from sentinel.data import simulate,split_machines,make_windows,features,WINDOW,HORIZON
from sentinel.model import Predictor,ARTIFACTS
from sentinel.api import app

def test_disjoint_machine_groups():
    splits=split_machines(simulate(60)); ids=[{r[0] for r in h} for h in splits.values()]
    assert sum(map(len,ids))==len(set.union(*ids))==60

def test_windows_labels_and_censoring():
    x=np.ones((60,6),dtype=np.float32)
    a,y,ids,t=make_windows([('fail',x,60,'bearing'),('healthy',x,None,'none')])
    assert a.shape[1:]==(24,6)
    assert np.array_equal(y[ids=='fail'],(60-t[ids=='fail']<=HORIZON).astype(int))
    assert (t[ids=='healthy']+HORIZON<60).all()
    assert features(a).shape==(len(y),42)

def test_reproducibility():
    assert np.array_equal(simulate(2)[0][1],simulate(2)[0][1])

def test_inference_and_explanation():
    p=Predictor(); x=make_windows(simulate(2))[0][:3]
    for name in p.bundle['calibrators']:
        result=p.predict(x,name); assert result.shape==(3,) and ((result>=0)&(result<=1)).all()
    assert len(p.explain(x[0]))==6

def test_api_valid_invalid():
    client=TestClient(app); x=make_windows(simulate(1))[0][0].tolist()
    result=client.post('/predict',json={'readings':x}); assert result.status_code==200
    assert 0<=result.json()['risk']<=1
    assert result.json()['alert']==(result.json()['risk']>=result.json()['threshold'])
    assert client.post('/predict',json={'readings':[[1,2]]}).status_code==422
    assert client.get('/health').json()['model_ready']
    assert client.get('/metrics').status_code==200

def test_dashboard():
    response=TestClient(app).get('/')
    assert response.status_code==200 and 'Maintenance intelligence' in response.text and '__METRICS__' not in response.text
