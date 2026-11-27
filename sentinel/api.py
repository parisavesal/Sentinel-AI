"""Local inference service. Never load untrusted serialized model files."""
import json
from functools import lru_cache
import numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, field_validator
from .model import Predictor,ARTIFACTS
from .data import WINDOW,HORIZON,SENSORS
app=FastAPI(title='Sentinel AI',version='1.0.0')
@lru_cache(maxsize=1)
def model(): return Predictor()
class Request(BaseModel):
    readings:list[list[float]]
    @field_validator('readings')
    @classmethod
    def validate_readings(cls,v):
        if len(v)!=WINDOW or any(len(r)!=len(SENSORS) for r in v): raise ValueError('Expected 24 hourly rows, each with six sensors in documented order')
        a=np.asarray(v,dtype=float)
        if not np.isfinite(a).all() or np.abs(a).max()>1e6: raise ValueError('Readings must be finite and within numeric bounds')
        return v
@app.get('/health')
def health(): return {'status':'ok','model_ready':(ARTIFACTS/'models.joblib').exists() and (ARTIFACTS/'cnn.pt').exists()}
@app.get('/metrics')
def metrics(): return json.loads((ARTIFACTS/'metrics.json').read_text())
@app.post('/predict')
def predict(request:Request):
    try: m=model()
    except FileNotFoundError: raise HTTPException(503,'Train the models first: python -m sentinel.train')
    x=np.array(request.readings,dtype=np.float32); p=float(m.predict(x[None])[0]); alert=p>=m.threshold
    return {'risk':p,'threshold':m.threshold,'alert':alert,'horizon_hours':HORIZON,'model':m.selected,'explanation':m.explain(x),'suggestion':'Prioritize human inspection' if alert else 'Continue routine monitoring','warning':'Synthetic-data demonstration; not validated for operational use.'}
@app.get('/',response_class=HTMLResponse)
def home(): return (ARTIFACTS.parent/'docs'/'dashboard.html').read_text()
