import sys, pathlib
import mne, numpy as np, pandas as pd
from scipy.signal import periodogram
from scipy.stats import ttest_1samp,t
import matplotlib.pyplot as plt
root=pathlib.Path(sys.argv[1]); out=pathlib.Path(__file__).parent
rows=[]
for s in range(1,21):
 for run in (4,8,12):
  r=mne.io.read_raw_edf(root/f'S{s:03}R{run:02}.edf',verbose=False)
  assert r.info['sfreq']==160
  x=r.get_data(picks=['C3..','C4..'])*1e6
  for onset,dur,label in zip(r.annotations.onset,r.annotations.duration,r.annotations.description):
   if label not in ('T1','T2'): continue
   i=round(onset*160)
   for start in range(-2,3):
    seg=x[:,i+start*160:i+(start+1)*160]; assert seg.shape==(2,160)
    f,p=periodogram(seg,fs=160,window='hann',axis=-1)
    power=p[:,(f>=8)&(f<=12)].sum(axis=1)
    for ch,v in zip(['C3','C4'],power): rows.append((s,run,onset,label,ch,start,v,10*np.log10(v)))
d=pd.DataFrame(rows,columns=['subject','run','cue','class','channel','start','power_uv2','db']); assert len(d)==9000
d.to_csv(out/'trial_power.csv',index=False)
a=d.groupby(['subject','class','channel','start']).db.mean().unstack('start'); a=a.subtract(a[-2],axis=0); a.to_csv(out/'subject_timecourse_db.csv')
b=a.groupby('subject').mean(); diff=b[-1]; ci=t.interval(.95,19,loc=diff.mean(),scale=diff.sem()); print('pre',diff.mean(),ci,ttest_1samp(diff,0), 'negative',sum(diff<0)); print('group',b.mean()); print('S7 S17',b.loc[[7,17]])
fig,ax=plt.subplots();
for (cl,ch),g in a.groupby(level=['class','channel']):
 ax.plot(np.arange(-2,3)+.5,g.mean(),marker='o',label=f'{cl} {ch}')
ax.axvline(0,color='gray',linestyle='--');ax.set(xlabel='Window midpoint relative to cue (s)',ylabel='Mu power change (dB vs −2 to −1 s)');ax.legend();fig.tight_layout();fig.savefig(out/'timecourse.png',dpi=160)
