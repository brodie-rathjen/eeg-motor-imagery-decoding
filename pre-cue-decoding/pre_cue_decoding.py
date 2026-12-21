import argparse, pathlib, json
import numpy as np, pandas as pd, mne
from scipy import signal, stats
from sklearn.pipeline import make_pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from mne.decoding import CSP

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data-dir',type=pathlib.Path,required=True); p.add_argument('--out-dir',type=pathlib.Path,required=True); a=p.parse_args(); a.out_dir.mkdir(exist_ok=True,parents=True)
 mne.set_log_level('ERROR'); sos=signal.butter(4,[7,30],fs=160,btype='bandpass',output='sos'); rows=[]; sequences=[]
 for s in range(1,21):
  X=[]; Y=[]; G=[]
  for r in (4,8,12):
   raw=mne.io.read_raw_edf(a.data_dir/f'S{s:03d}R{r:02d}.edf',preload=True,verbose=False); assert raw.info['sfreq']==160 and len(raw.ch_names)==64
   ev,_=mne.events_from_annotations(raw,event_id={'T1':1,'T2':2}); assert len(ev)==15
   d=raw.get_data(); y=ev[:,2]; sequences.append(dict(subject=s,run=r,same_as_previous=int((y[1:]==y[:-1]).sum()),transitions=14))
   for t,_,label in ev:
    t-=raw.first_samp; assert t>=320 and t+400<=d.shape[1]
    X.append([signal.sosfiltfilt(sos,d[:,t-320:t],axis=-1),signal.sosfiltfilt(sos,d[:,t+80:t+400],axis=-1)]); Y.append(label); G.append(r)
  X=np.array(X); Y=np.array(Y); G=np.array(G); assert X.shape==(45,2,64,320)
  for k,name in enumerate(['pre','post']):
   for r in (4,8,12):
    train=G!=r; test=~train; model=make_pipeline(CSP(n_components=4),LinearDiscriminantAnalysis()); model.fit(X[train,k],Y[train]); pred=model.predict(X[test,k]); rows.append(dict(subject=s,window=name,run=r,accuracy=np.mean(pred==Y[test]),balanced_accuracy=balanced_accuracy_score(Y[test],pred)))
  print(s,flush=True)
 f=pd.DataFrame(rows); f.to_csv(a.out_dir/'fold_results.csv',index=False); pd.DataFrame(sequences).to_csv(a.out_dir/'sequence_checks.csv',index=False); w=f.groupby(['subject','window'])[['accuracy','balanced_accuracy']].mean().unstack(); w.columns=['_'.join(c) for c in w.columns]; w.to_csv(a.out_dir/'subject_results.csv'); out={}
 for metric in ['accuracy','balanced_accuracy']:
  for name,v in [('pre',w[metric+'_pre']-.5),('post',w[metric+'_post']-.5),('post_minus_pre',w[metric+'_post']-w[metric+'_pre'])]:
   t=stats.ttest_1samp(v,0); out[metric+'_'+name]={'mean_difference':float(v.mean()),'ci95':list(stats.t.interval(.95,19,loc=v.mean(),scale=stats.sem(v))),'t':float(t.statistic),'p':float(t.pvalue)}
 (a.out_dir/'summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
