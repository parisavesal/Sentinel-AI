"""Train and select on independent machine groups, then evaluate once."""
import json,os
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,precision_score,recall_score,f1_score,fbeta_score,confusion_matrix,precision_recall_curve,roc_curve
from sklearn.calibration import calibration_curve
import joblib
from .data import simulate,make_windows,split_machines,features,SENSORS,WINDOW,HORIZON
from .model import TemporalCNN,Predictor,ARTIFACTS

def measure(y,p,t):
    z=p>=t
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z,zero_division=0)),f1=float(f1_score(y,z,zero_division=0)),f2=float(fbeta_score(y,z,beta=2,zero_division=0)),confusion=confusion_matrix(y,z,labels=[0,1]).tolist())

def choose_threshold(y,p):
    return float(max(np.linspace(.02,.95,94),key=lambda t:fbeta_score(y,p>=t,beta=2,zero_division=0)))

def main():
    torch.manual_seed(42); torch.set_num_threads(2); ARTIFACTS.mkdir(exist_ok=True)
    splits=split_machines(simulate()); data={k:make_windows(v) for k,v in splits.items()}; data['shifted']=make_windows(simulate(60,seed=99,shifted=True))
    x,y,*_=data['train']; mean=x.mean((0,1)); std=x.std((0,1)); median=np.median(x,axis=(0,1))
    models={'logistic':make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)), 'gradient_boosting':HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=23,l2_regularization=2,class_weight='balanced',random_state=42)}
    for m in models.values(): m.fit(features(x),y)
    cnn=TemporalCNN(); optim=torch.optim.AdamW(cnn.parameters(),lr=.001,weight_decay=.001)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y==0).sum()/(y==1).sum())))
    ds=TensorDataset(torch.tensor((x-mean)/std),torch.tensor(y,dtype=torch.float32)); loader=DataLoader(ds,batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(42))
    losses=[]
    for epoch in range(20):
        cnn.train(); total=0
        for xb,yb in loader:
            optim.zero_grad(); loss=loss_fn(cnn(xb),yb); loss.backward(); optim.step(); total+=loss.item()*len(xb)
        losses.append(total/len(ds))
    torch.save(cnn.state_dict(),ARTIFACTS/'cnn.pt')
    joblib.dump(dict(models=models,mean=mean,std=std,median=median,selected='temporal_cnn',threshold=.5,calibrators={}),ARTIFACTS/'models.joblib')
    predictor=Predictor(); names=[*models,'temporal_cnn']; xc,yc,*_=data['calibration']; xv,yv,*_=data['validation']
    for name in names: predictor.bundle['calibrators'][name]=LogisticRegression(C=1e3).fit(predictor.raw(xc,name).reshape(-1,1),yc)
    validation={name:float(average_precision_score(yv,predictor.predict(xv,name))) for name in names}; selected=max(validation,key=validation.get)
    thresholds={name:choose_threshold(yv,predictor.predict(xv,name)) for name in names}
    predictor.bundle.update(selected=selected,threshold=thresholds[selected],thresholds=thresholds); predictor.selected=selected; predictor.threshold=thresholds[selected]
    joblib.dump(predictor.bundle,ARTIFACTS/'models.joblib')
    report={'selected':selected,'threshold':thresholds[selected],'thresholds':thresholds,'validation_ap':validation,'splits':{k:{'machines':int(len(np.unique(d[2]))),'windows':len(d[1]),'positives':int(d[1].sum())} for k,d in data.items()},'train_loss':losses,'test':{},'shifted':{},'curves':{},'window':WINDOW,'horizon':HORIZON,'sensors':SENSORS}
    for split in ('test','shifted'):
        xx,yy,*_=data[split]
        for name in names:
            p=predictor.predict(xx,name); report[split][name]=measure(yy,p,thresholds[name])
            if split=='test':
                prec,rec,_=precision_recall_curve(yy,p); fpr,tpr,_=roc_curve(yy,p); obs,est=calibration_curve(yy,p,n_bins=10,strategy='quantile')
                report['curves'][name]={'precision':prec.tolist(),'recall':rec.tolist(),'fpr':fpr.tolist(),'tpr':tpr.tolist(),'observed':obs.tolist(),'estimated':est.tolist()}
    xt,yt,ids,times=data['test']; p=predictor.predict(xt); unique=np.unique(ids)
    rng=np.random.default_rng(123); blocks=[np.flatnonzero(ids==i) for i in unique]; boot=[]
    for _ in range(300):
        ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]);
        if len(np.unique(yt[ix]))==2: boot.append(average_precision_score(yt[ix],p[ix]))
    report['test_ap_machine_bootstrap_95ci']=np.quantile(boot,[.025,.975]).tolist()
    failed=detected=healthy=false_alert=0; lead=[]
    for mid,_,failure,_ in splits['test']:
        alarm=times[(ids==mid)&(p>=predictor.threshold)]
        if failure is not None:
            failed+=1; eligible=alarm[(failure-alarm<=HORIZON)&(failure-alarm>0)]
            if len(eligible): detected+=1; lead.append(int(failure-eligible.min()))
        else: healthy+=1; false_alert+=int(len(alarm)>0)
    report['machine_alerts']={'failed_machines':failed,'detected_within_horizon':detected,'healthy_machines':healthy,'healthy_with_any_alert':false_alert,'median_lead_hours':float(np.median(lead)) if lead else None}
    sample=[]
    for mid in unique:
        ix=np.flatnonzero(ids==mid)[-1]; sample.append({'machine':str(mid),'hour':int(times[ix]),'label':int(yt[ix]),'risk':float(p[ix]),'window':xt[ix].tolist(),'explanation':predictor.explain(xt[ix])})
    (ARTIFACTS/'metrics.json').write_text(json.dumps(report,indent=2)); (ARTIFACTS/'demo.json').write_text(json.dumps(sample,separators=(',',':')))
    print(json.dumps({k:report[k] for k in ['selected','threshold','splits','test','shifted','test_ap_machine_bootstrap_95ci','machine_alerts']},indent=2))
if __name__=='__main__': main()
