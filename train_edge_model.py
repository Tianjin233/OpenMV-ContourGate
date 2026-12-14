"""Train ContourGate from scratch on synthetic contour sequences; test on unseen seeds."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from edge_model import FEATURES, HIDDEN, TemporalDepthFilter, TemporalGateNet, features
ROOT = Path(__file__).resolve().parent

def sequence(seed, length=96):
    rng = np.random.default_rng(seed)
    dt = float(rng.uniform(.035, .09))
    t = np.arange(length)*dt
    base = rng.uniform(.55, 3.4)
    amp = rng.uniform(.04,.32)
    freq = rng.uniform(.15,.7)
    truth = base*np.exp(amp*np.sin(t*freq*2*np.pi + rng.uniform(-3,3)) + rng.uniform(-.035,.035)*t)
    focal_size = rng.uniform(12,80)
    h = focal_size/truth
    noisy_h = np.maximum(3., np.round(h + rng.normal(0,.35,length)))
    obs = focal_size/noisy_h
    obs *= np.exp(rng.normal(0,.018,length))
    quality = np.clip(rng.normal(.88,.07,length), .6, 1.)
    for i in range(4,length):
        if rng.random() < .08:
            n = min(length-i, int(rng.integers(1,4)))
            obs[i:i+n] *= np.exp(rng.uniform(-.35,.55))
            quality[i:i+n] = rng.uniform(.08,.45,n)
    return truth, obs, quality, h, dt

def make_training(count=320):
    xx, yy, residuals = [], [], []
    for seed in range(count):
        truth, obs, q, h, dt = sequence(seed)
        f = TemporalDepthFilter(fixed_gate=.35)
        for i in range(len(obs)):
            if f.value is not None:
                pred = f.value + f.velocity*dt
                log_obs = np.log(obs[i])
                xx.append(features(log_obs,pred,f.previous_obs,f.velocity,dt,q[i],h[i]))
                residuals.append(log_obs-pred)
                yy.append(np.log(truth[i])-pred)
            f.update(obs[i],dt,q[i],h[i])
    return np.asarray(xx), np.asarray(yy,np.float32)[:,None], np.asarray(residuals,np.float32)[:,None]

def train(x,y,r,epochs=90,seed=7):
    rng = np.random.default_rng(seed)
    params = [rng.normal(0,.24,(FEATURES,HIDDEN)).astype(np.float32),
              np.zeros(HIDDEN,np.float32), rng.normal(0,.15,(HIDDEN,1)).astype(np.float32),
              np.zeros(1,np.float32)]
    moment=[np.zeros_like(p) for p in params]; variance=[np.zeros_like(p) for p in params]
    losses=[]; step=0
    for epoch in range(epochs):
        order=rng.permutation(len(x)); total=0.
        for off in range(0,len(x),512):
            idx=order[off:off+512]; bx,by,br=x[idx],y[idx],r[idx]
            w1,b1,w2,b2=params
            hidden=np.tanh(bx@w1+b1)
            gate=1/(1+np.exp(-np.clip(hidden@w2+b2,-25,25)))
            error=gate*br-by
            total+=float(np.sum(error**2))
            d=2*error*br*gate*(1-gate)/len(idx)
            dh=(d@w2.T)*(1-hidden**2)
            grads=[bx.T@dh,dh.sum(0),hidden.T@d,d.sum(0)]
            step+=1
            for j,(p,g) in enumerate(zip(params,grads)):
                moment[j]=.9*moment[j]+.1*g; variance[j]=.999*variance[j]+.001*g*g
                p-=.003*(moment[j]/(1-.9**step))/(np.sqrt(variance[j]/(1-.999**step))+1e-8)
        losses.append(total/len(x))
        if epoch%20==0: print(f"epoch {epoch+1}/{epochs} loss={losses[-1]:.6f}",flush=True)
    return TemporalGateNet(*params), losses

def evaluate(model, start=10000, count=80):
    errors={"raw_geometry":[],"ema_0.3":[],"constant_gate_0.35":[],"learned_gate":[]}
    for seed in range(start,start+count):
        truth,obs,q,h,dt=sequence(seed)
        fixed=TemporalDepthFilter(fixed_gate=.35); learned=TemporalDepthFilter(model)
        ema=obs[0]
        for i,z in enumerate(obs):
            ema=.7*ema+.3*z
            p,_=fixed.update(z,dt,q[i],h[i]); n,_=learned.update(z,dt,q[i],h[i])
            if i>=4:
                for name,v in zip(errors,(z,ema,p,n)): errors[name].append(abs(v-truth[i]))
    return {k:{"mae_m":float(np.mean(v)),"p95_abs_m":float(np.percentile(v,95))} for k,v in errors.items()}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--epochs",type=int,default=90)
    ap.add_argument("--sequences",type=int,default=320); args=ap.parse_args()
    if not 1 <= args.sequences < 10000: raise ValueError("Training seeds must not overlap test seeds.")
    start=time.perf_counter(); x,y,r=make_training(args.sequences)
    model,losses=train(x,y,r,args.epochs)
    metrics=evaluate(model)
    report={"model":"ContourGate v2","parameters":161,"training_domain":"synthetic contour observations only",
            "train_sequences":args.sequences,"train_seed_range":[0,args.sequences-1],"frames_per_sequence":96,
            "test_sequences":80,"test_seed_range":[10000,10079],"epochs":args.epochs,
            "loss_first":losses[0],"loss_last":losses[-1],"metrics":metrics,
            "seconds":round(time.perf_counter()-start,2),
            "limitation":"No real OpenMV 3D ground truth used. Not evidence of real-world metric accuracy."}
    report["validated_against_constant_gate"]=metrics["learned_gate"]["mae_m"]<metrics["constant_gate_0.35"]["mae_m"]
    model.metadata=report
    (ROOT/"models").mkdir(exist_ok=True)
    model.save(ROOT/"models/contour_gate_v2.json")
    (ROOT/"models/training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
