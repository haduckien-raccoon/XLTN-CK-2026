import os,sys,json,time
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
r=Path('/media/haduckien/E/Studying/HK7/Speech_Processing/CK');sys.path[:0]=[str(r/'bai4/nhi'),str(r/'bai4/kien')]
import numpy as np,pandas as pd,joblib
from dataclasses import replace
from joblib import Parallel,delayed,parallel_config
from threadpoolctl import threadpool_limits
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from word_feature_cache import sequences
from word_v10 import state_counts
from e5a_decoder import viterbi_words
import si_hmm
out=r/'bai4/nhi/outputs/slides_e5a_viterbi/analysis'
def run(fold,rule,mix):
 with threadpool_limits(limits=1):
  cache=joblib.load(r/f'bai4/kien/outputs/cache/fold{fold}.joblib');train=sequences(cache['train']);val=sequences(cache['validation']);words=cache['train']['word_id'];layout=state_counts(cache['train'],rule);sc=StandardScaler().fit(np.concatenate(train));train=[sc.transform(x) for x in train];si_hmm.TRIAL=replace(si_hmm.TRIAL,n_mixes=mix)
  models=[si_hmm._fit_one([x for x,w in zip(train,words) if w==word],layout[word]['n_states']) for word in range(1,53)]
  means=np.concatenate([h.means_.reshape(-1,39) for h in models]);var=np.concatenate([h.covars_.reshape(-1,39) for h in models]);weights=np.concatenate([h.weights_.ravel() for h in models]);pre=1/var;const=np.log(weights)-.5*(np.log(2*np.pi*var)+means*means*pre).sum(1);bounds=np.r_[0,np.cumsum([h.n_components for h in models])];stay=np.concatenate([np.log(h.transmat_.diagonal()) for h in models]);advance=np.concatenate([np.r_[np.log(h.transmat_.diagonal(1)), -np.inf] for h in models]);pred=[]
  for x in val:
   x=sc.transform(x);comp=x@(means*pre).T-.5*(x*x)@pre.T+const;em=logsumexp(comp.reshape(len(x),-1,mix),axis=2);pred.append(int(viterbi_words(em,bounds,stay,advance).argmax()+1))
  truth=cache['validation']['word_id'];correct=int(np.count_nonzero(np.array(pred)==truth));row=dict(fold=fold,rule=rule,mix=mix,total=len(truth),correct=correct,states_min=min(x['n_states'] for x in layout.values()),states_max=max(x['n_states'] for x in layout.values()));print(row,flush=True);return row
if __name__=='__main__':
 start=time.time()
 with parallel_config(backend='loky',inner_max_num_threads=1):rows=Parallel(n_jobs=4)(delayed(run)(f,s,m) for f in range(1,6) for s in ['R0','R3'] for m in [1,2,3])
 d=pd.DataFrame(rows);d.to_csv(out/'viterbi_hyperparameter_folds.csv',index=False);g=d.groupby(['rule','mix']).agg(correct=('correct','sum'),total=('total','sum'),states_min=('states_min','min'),states_max=('states_max','max'));g['accuracy']=100*g.correct/g.total;g.reset_index().to_csv(out/'viterbi_hyperparameter_grid.csv',index=False);print(g,flush=True);print('SECONDS',time.time()-start,flush=True)
