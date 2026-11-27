from pathlib import Path
import numpy as np
import torch
from torch import nn
import joblib
from .data import features,SENSORS,WINDOW
ARTIFACTS=Path(__file__).resolve().parents[1]/'artifacts'

class TemporalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(6,32,5,padding=2),nn.BatchNorm1d(32),nn.ReLU(),nn.Conv1d(32,48,3,padding=1),nn.BatchNorm1d(48),nn.ReLU(),nn.Conv1d(48,64,3,padding=2,dilation=2),nn.ReLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(256,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1))
    def forward(self,x): return self.net(x.transpose(1,2)).squeeze(1)

def logit(p):
    p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))

class Predictor:
    def __init__(self,directory=ARTIFACTS):
        directory=Path(directory); self.bundle=joblib.load(directory/'models.joblib')
        self.cnn=TemporalCNN(); self.cnn.load_state_dict(torch.load(directory/'cnn.pt',map_location='cpu',weights_only=True)); self.cnn.eval()
        self.selected=self.bundle['selected']; self.threshold=self.bundle['threshold']
    def raw(self,x,name):
        x=np.asarray(x,dtype=np.float32)
        if name=='temporal_cnn':
            with torch.inference_mode(): return self.cnn(torch.tensor((x-self.bundle['mean'])/self.bundle['std'])).numpy()
        return logit(self.bundle['models'][name].predict_proba(features(x))[:,1])
    def predict(self,x,name=None):
        name=name or self.selected
        return self.bundle['calibrators'][name].predict_proba(self.raw(x,name).reshape(-1,1))[:,1]
    def explain(self,x):
        """Sensor median replacement sensitivity; not causal or SHAP."""
        x=np.asarray(x,dtype=np.float32).reshape(1,WINDOW,len(SENSORS)); variants=np.repeat(x,len(SENSORS)+1,axis=0)
        for j in range(len(SENSORS)): variants[j+1,:,j]=self.bundle['median'][j]
        p=self.predict(variants)
        return sorted([{'sensor':s,'risk_change':float(p[0]-p[j+1])} for j,s in enumerate(SENSORS)],key=lambda a:abs(a['risk_change']),reverse=True)
