"""Export trusted, bundled numeric gradient-boosting model for browser inference.
Uses pinned sklearn internals; fail closed if the reference model is unsupported.
"""
import json
from pathlib import Path
import joblib
import numpy as np
from .data import SENSORS, WINDOW, HORIZON, simulate, make_windows, split_machines
from .model import Predictor, ARTIFACTS

def export(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    b=joblib.load(ARTIFACTS/'models.joblib')
    name=b['selected']
    if name!='gradient_boosting':
        raise ValueError(f'Unsupported selected model: {name}')
    m=b['models'][name]
    assert m.n_features_in_==42 and m.n_trees_per_iteration_==1
    assert list(m.classes_)==[0,1] and not np.any(m.is_categorical_)
    trees=[]
    for group in m._predictors:
        assert len(group)==1
        nodes=group[0].nodes
        assert not np.any(nodes['is_categorical'])
        trees.append([[float(n['value']),int(n['feature_idx']),float(n['num_threshold']),
                       int(n['left']),int(n['right']),bool(n['is_leaf'])] for n in nodes])
    cal=b['calibrators'][name]
    assert list(cal.classes_)==[0,1] and cal.coef_.shape==(1,1)
    model=dict(name=name,threshold=float(b['threshold']),baseline=float(m._baseline_prediction.item()),
               trees=trees,coef=float(cal.coef_[0,0]),intercept=float(cal.intercept_[0]),
               median=np.asarray(b['median']).tolist(),sensors=list(SENSORS),window=WINDOW,horizon=HORIZON)
    (output/'model.json').write_text(json.dumps(model,separators=(',',':'),allow_nan=False))
    p=Predictor()
    examples=json.loads((ARTIFACTS/'demo.json').read_text())
    # Every reference example plus all held-out and shifted windows.
    x=make_windows(split_machines(simulate())['test'])[0]
    shifted=make_windows(simulate(60,seed=99,shifted=True))[0]
    windows=np.concatenate([np.asarray([e['window'] for e in examples],dtype=np.float32),x,shifted])
    risks=p.predict(windows)
    cases=[dict(window=w.tolist(),risk=float(r)) for w,r in zip(windows,risks)]
    # Include sensitivity checks for reference cases.
    for i in range(len(examples)):
        cases[i]['explanation']=p.explain(windows[i])
    (output/'parity.json').write_text(json.dumps(cases,separators=(',',':'),allow_nan=False))
    (output/'examples.json').write_text(json.dumps(examples,separators=(',',':'),allow_nan=False))
    print(f'Exported {len(trees)} trees and {len(cases)} parity cases.')

if __name__=='__main__':
    import sys
    export(sys.argv[1] if len(sys.argv)>1 else 'browser_build')
