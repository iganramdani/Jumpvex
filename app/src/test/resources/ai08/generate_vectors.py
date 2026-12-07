"""Run from repo root: PYTHONPATH=training/vm_pipeline python3 app/src/test/resources/ai08/generate_vectors.py.
Float32 inputs are shared with Kotlin; expected decisions come from the Python reference.
"""
from pathlib import Path
import numpy as np
import eval_holdout as ref

out = []
def rows(hip, left, right, conf=.9):
    x = np.zeros((len(hip), 20), dtype=np.float32)
    x[:, 0], x[:, 2], x[:, 3], x[:, 15] = hip, left, right, conf
    return x

def encode(x):
    return ';'.join(','.join(str(float(v)).replace('nan', 'NaN').replace('inf', 'Infinity') for v in row) for row in x)

def peak(name, x, score=.9):
    out.append('\t'.join(['peak', name, str(score).replace('nan','NaN').replace('inf','Infinity'),
        str(ref.passes_kinematic_jump_gate(x)).lower(),
        str(ref.passes_peak_consensus_gate(x, score)).lower(), encode(x)]))

hip = [0,-.02,-.05,-.08,-.09,-.07,-.04,-.01,0]
ank = [0,-.03,-.07,-.11,-.12,-.09,-.05,-.01,0]
jump = rows(hip, ank, ank)
peak('ballistic', jump)
peak('positive_bounce', -jump + rows([0]*9,[0]*9,[0]*9,1.8))
peak('walk_up', rows(np.arange(9)*.015,np.arange(9)*.0175,np.arange(9)*.0175))
peak('standing_twirl', rows([0,.002,.005,.008,.008,.005,.002,0,0], [0,.005,.01,.015,.015,.01,.005,0,0], [0,0,.003,.006,.006,.003,0,0,0],.88))
peak('efficient',rows([0,-.004,-.010,-.015,-.018,-.014,-.009,-.003,0],[0,-.006,-.014,-.022,-.026,-.020,-.012,-.004,0],[0,-.004,-.010,-.016,-.018,-.014,-.008,-.003,0],.85))
single=jump.copy();single[:,3]=0
peak('single_ankle',single)
audio=single.copy();audio[4,16:18]=[.6,1.5];peak('same_frame_audio_boundary',audio)
audio[4,16]=0;audio[3,16]=1;peak('different_frame_audio',audio)
for score in [.539999,.54, float('nan'),float('inf'),float('-inf')]:peak('score_'+str(score),jump,score)
for channel in [0,2,3,15,16,17]:
    for value in [float('nan'),float('inf'),float('-inf')]:
        x=jump.copy();x[4,channel]=value;peak(f'bad_{channel}_{value}',x)
for n in range(3):peak('short_'+str(n),jump[:n])
peak('low_conf', rows(hip,ank,ank,.39))
x=jump.copy();x[:,1]=float('nan');peak('irrelevant_channel_nan',x)
# Tied extrema must pick the first, including boundary ties.
peak('boundary_tie',rows([-.1,0,-.1,0,-.1],[0,-.2,0,-.2,0],[0,-.2,0,-.2,0]))
rng=np.random.default_rng(8)
for i in range(60):
    x=jump.copy();x[:,[0,2,3]] *= rng.uniform(.01,1.5,size=3);x[:,15]=rng.uniform(.2,1)
    if i%3==0:x[4,16:18]=[.8,2]
    peak('seeded_'+str(i),x,float(rng.uniform(.4,1)))

def session(name,x,ts=None,gap=1000,features=True):
    if ts is None:ts=list(range(0,len(x)*33,33))
    result=ref.split_session_ranges(ts,max_gap_ms=gap,features=x if features else None)
    out.append('\t'.join(['session',name,str(gap),str(features).lower(),','.join(f'{a}:{b}' for a,b in result),','.join(map(str,ts)),encode(x)]))
def active(n):
    w=np.where(np.arange(n)%2==0,.05,-.05)
    return rows(w*.6,w,w)
session('empty',active(0))
session('singleton',active(1))
session('gaps',active(8),[0,33,66,99,2000,2033,2066,7500],500,False)
session('duplicate_reset',active(5),[0,33,33,0,33],features=False)
session('exact_gap',active(4),[0,1000,2000,3001],features=False)
for n in [14,15,16]:
    x=active(20+n);x[10:10+n,15]=.05
    if n>=15:x[12,15]=float('nan');x[13,15]=float('inf')
    session('dropout_'+str(n),x)
for n in [29,30,31]:
    x=active(30+n);x[15:15+n,0:4]=0;session('idle_'+str(n),x)
x=rows([0]*40,[0]*40,[0]*40);x[:,16:18]=[.6,1.5];session('audio_prevents_idle',x)
x[:,16]=0;session('all_idle',x)
x=active(40);x[:,15]=float('-inf');session('all_dropout',x)
x=active(40);x[:15,15]=.1;session('leading_dropout',x)
x=active(40);x[-15:,15]=.1;session('trailing_dropout',x)
x=active(40);x[:,15]=.3;session('confidence_boundary',x)
x=active(60);x[10:25,15]=.1;x[25:,0:4]=0;session('confidence_then_idle',x)
x=active(40);x[8:23,15]=.1;session('gap_breaks_dropout_run',x,list(range(0,20*33,33))+list(range(5000,5000+20*33,33)))
x=active(40);x[:,0]=float('nan');session('invalid_motion_idle',x)
Path('app/src/test/resources/ai08/python_parity.tsv').write_text('# Python eval_holdout.py float32 golden vectors; regenerate with generate_vectors.py\n'+'\n'.join(out)+'\n')
print(len(out),'golden cases')
