exec(open('/tmp/e5a_redesign/check_cache.py').read().split('for i,g in enumerate')[0])
import numpy as np,pandas as pd,hashlib
from dataclasses import asdict,replace
from threadpoolctl import threadpool_limits
from e5a_decoder import _score_branch,choose_warp
from si_frontend import extract
from word_audio import read_waveform
out=r/'bai4/nhi/outputs/slides_e5a_viterbi/analysis';rows=[];summ=[]
with threadpool_limits(limits=1):
 for i,g in enumerate(OUTER,1):
  fit=data.indices(set(data.speakers)-set(g));held=data.indices(g)
  for name,c in [('V10',BASELINE),('E5',b['config'])]:
   path=_cache(data,'fits',fit.tolist(),100+i,asdict(fit_spec(c)),(),name=='E5');assert path.exists()
   ba,wa=joblib.load(path);assert set(ba['noise_donors'])<=set(data.speakers[fit])
   for k in held:
    wave=read_waveform(data.root/data.files[k],c.frontend.audio);raw,_=extract(wave,c.frontend);sc,_=_score_branch(raw,ba,c);sc=sc/len(raw)
    if name=='E5':
     alpha,warped=choose_warp(wave,raw,ba,c,np.argsort(-sc,kind='stable')[:3],data.files[k]);ws,_=_score_branch(warped,wa,c);ws=ws/len(warped)
     weights=[0,.2,.35,.5,1]
    else:weights=[0];alpha=1.;ws=sc
    for w in weights:
     order=np.argsort(-((1-w)*sc+w*ws),kind='stable')+1
     rows.append(dict(model=name,weight=w,fold=g,file=data.files[k],speaker=data.speakers[k],truth=int(data.truth[k]),prediction=int(order[0]),correct=int(order[0]==data.truth[k]),top3=int(data.truth[k] in order[:3]),top5=int(data.truth[k] in order[:5]),alpha=alpha))
   print(g,name,'done',flush=True)
 x=pd.DataFrame(rows);x.to_csv(out/'viterbi_train_cv_predictions.csv',index=False)
 for (model,w),q in x.groupby(['model','weight']):summ.append(dict(model=model,weight=w,correct=int(q.correct.sum()),total=len(q),accuracy=100*q.correct.mean(),top3=100*q.top3.mean(),top5=100*q.top5.mean(),folds=q.groupby('fold').correct.sum().to_dict()))
 (out/'viterbi_train_cv_summary.json').write_text(json.dumps(summ,ensure_ascii=False,indent=2));print(json.dumps(summ,indent=2),flush=True)
