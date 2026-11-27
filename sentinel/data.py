"""Reproducible synthetic sensor histories with known failure times."""
import numpy as np
SENSORS=('temperature_c','vibration_mm_s','pressure_bar','current_a','rpm','load_pct')
WINDOW=24
HORIZON=12

def simulate(n=360,seed=42,shifted=False):
    rng=np.random.default_rng(seed); histories=[]
    for i in range(n):
        end=int(rng.integers(84,121)); fail=rng.random()<.48; t=np.arange(end)
        load=np.clip(55+rng.normal(0,8)+13*np.sin(t/13+rng.uniform(0,6.28))+rng.normal(0,5,end),20,95)
        b=rng.normal(size=5)
        temp=48+.32*load+4*b[0]+rng.normal(0,2.3,end)
        vib=1.6+.017*load+.45*b[1]+rng.normal(0,.24,end)
        pressure=5.2+.022*load+.35*b[2]+rng.normal(0,.18,end)
        current=8+.22*load+1.9*b[3]+rng.normal(0,1.2,end)
        rpm=1200+8*load+55*b[4]+rng.normal(0,33,end)
        for _ in range(int(rng.integers(1,4))):
            bump=np.exp(-((t-rng.uniform(12,end))/rng.uniform(2,7))**2)
            temp+=rng.uniform(1,8)*bump; vib+=rng.uniform(.2,1)*bump
        mode='none'
        if fail:
            mode=rng.choice(['thermal','bearing','hydraulic','abrupt'],p=[.32,.32,.25,.11])
            duration=rng.uniform(14,45)
            s=np.clip((t-(end-duration))/duration,0,1)**rng.uniform(.8,2)*rng.uniform(.55,1.5)
            if mode=='thermal': temp+=17*s; current+=4*s
            elif mode=='bearing': vib+=3*s; rpm-=100*s
            elif mode=='hydraulic': pressure-=1.7*s; current+=3*s
            else: vib+=.45*s
        x=np.stack([temp,np.maximum(.05,vib),pressure,current,rpm,load],axis=1)
        if shifted: x+=np.array([3,.25,-.1,.6,30,0])+rng.normal(0,[1.4,.18,.1,.7,20,2],x.shape)
        histories.append((f'{seed}-{i:04}',x.astype(np.float32),end if fail else None,mode))
    return histories

def make_windows(histories):
    xs,ys,ids,times=[],[],[],[]
    for machine,x,failure,_ in histories:
        for end in range(WINDOW-1,len(x),3):
            if failure is None and end+HORIZON>=len(x): continue
            xs.append(x[end-WINDOW+1:end+1]); ids.append(machine); times.append(end)
            ys.append(int(failure is not None and 0<failure-end<=HORIZON))
    return np.stack(xs),np.array(ys),np.array(ids),np.array(times)

def split_machines(histories,seed=7):
    ix=np.random.default_rng(seed).permutation(len(histories)); cuts=[int(len(ix)*p) for p in (.60,.75,.85)]
    return {name:[histories[i] for i in group] for name,group in zip(('train','calibration','validation','test'),np.split(ix,cuts))}

def features(x):
    t=np.arange(x.shape[1],dtype=np.float32); t-=t.mean()
    slope=np.einsum('ntc,t->nc',x,t)/(t@t)
    return np.concatenate([x.mean(1),x.std(1),x[:,-1],x.min(1),x.max(1),slope,x[:,-6:].mean(1)-x[:,:6].mean(1)],axis=1)
FEATURE_NAMES=[f'{s}__{stat}' for stat in ('mean','std','last','min','max','slope','change') for s in SENSORS]
