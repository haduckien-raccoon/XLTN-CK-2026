import sys,os,json,hashlib
from pathlib import Path
os.environ['MPLCONFIGDIR']='/tmp/mpl-e5a'
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image
r=Path('/media/haduckien/E/Studying/HK7/Speech_Processing/CK');out=r/'bai4/nhi/outputs/slides_e5a_viterbi';assets=out/'assets';assets.mkdir(exist_ok=True)
f='/usr/share/fonts/opentype/inter/Inter-Regular.otf';fm.fontManager.addfont(f);plt.rcParams.update({'font.family':'Inter','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#FAFAF7','axes.facecolor':'#FAFAF7','axes.labelcolor':'#173541','text.color':'#173541','xtick.color':'#48606B','ytick.color':'#48606B','savefig.facecolor':'#FAFAF7'})
teal='#00857F';navy='#173541';orange='#D8752C';blue='#3678B5';red='#B6443F'
D=json.loads(Path('/tmp/e5a_slides/data.json').read_text());ac=pd.read_csv(r/'bai4/eda_test_outputs/acoustic_files.csv');tr=ac[ac.split=='train'];sp=pd.read_csv(r/'bai4/eda_test_outputs/speaker_summary.csv');testdir=r/'bai4/nhi/outputs/si_v14_viterbi/test';pred=pd.read_csv(testdir/'predictions.csv').merge(pd.read_csv(testdir/'test_predictions.csv'),on='file');pred['ranks']=[list(map(int,str(x).split())) for x in pred.top5_ids];pred['rank']=[a.index(int(t))+1 if int(t) in a else 6 for a,t in zip(pred.ranks,pred.true_id)];D['vtest']={'correct':int(pred.correct.sum()),'total':len(pred),'top3':int((pred['rank']<=3).sum()),'top5':int((pred['rank']<=5).sum()),'speakers':pred.groupby('speaker').correct.sum().to_dict(),'ranks':pred['rank'].value_counts().to_dict()};D['vpredictions']=pred.drop(columns=['ranks']).to_dict('records');pred.drop(columns=['ranks']).to_csv(out/'analysis/test_viterbi_details.csv',index=False)
cm=pd.read_csv(testdir/'test_confusion.csv',index_col=0).values;assert cm.shape==(52,52) and cm.sum()==260 and np.trace(cm)==185
D['vconfusion']=cm.tolist();D['vpairs']=sorted([{'true':D['labels'][str(i+1)],'pred':D['labels'][str(j+1)],'count':int(cm[i,j])} for i in range(52) for j in range(52) if i!=j and cm[i,j]],key=lambda x:-x['count'])
D['vselection']=json.loads((testdir/'viterbi_5/selection_and_checks.json').read_text());fr=pd.read_csv(testdir/'viterbi_5/viterbi_frames.csv');D['vpaths']=[]
for a in D['vselection']['samples']:
 D['vpaths'].append({'sample':a,'branches':[{'name':name,'t':q.time_after_vad_s.tolist(),'states':q.state_1based.tolist()} for name,q in fr[fr.file==a['file']].groupby('branch',sort=False)]})
D['cv']=json.loads((out/'analysis/viterbi_train_cv_summary.json').read_text());cv=pd.read_csv(out/'analysis/viterbi_train_cv_predictions.csv');e=cv[(cv.model=='E5')&(cv.weight==.5)];b=cv[cv.model=='V10'];p=e.merge(b,on='file',suffixes=('_e','_b'));D['paired']={'fixed':int(((p.correct_e==1)&(p.correct_b==0)).sum()),'broken':int(((p.correct_e==0)&(p.correct_b==1)).sum())}
def save(fig,name):fig.savefig(assets/(name+'.png'),dpi=180,bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11.6,3.6));ax[0].hist(tr.duration_s,bins=30,color=blue,alpha=.8,label='Toàn WAV');ax[0].hist(tr.prod_speech_s,bins=25,color=teal,alpha=.75,label='Sau VAD');ax[0].set(xlabel='Thời lượng (s)',ylabel='Số WAV');ax[0].legend(frameon=False);groups=[q.prod_speech_s.values for _,q in tr.groupby('speaker')];ax[1].boxplot(groups,tick_labels=sorted(tr.speaker.unique()),showfliers=False);ax[1].set(xlabel='Người nói train',ylabel='Vùng tiếng nói sau VAD (s)');fig.tight_layout();save(fig,'train_duration')
fig,ax=plt.subplots(1,2,figsize=(11.6,3.6));ax[0].hist(tr.rms_dbfs,bins=28,color=orange);ax[0].set(xlabel='RMS toàn WAV (dBFS)',ylabel='Số WAV');ax[1].boxplot([q.snr_proxy_db.values for _,q in tr.groupby('speaker')],tick_labels=sorted(tr.speaker.unique()),showfliers=False);ax[1].set(xlabel='Người nói train',ylabel='Tương phản năng lượng (dB)');fig.tight_layout();save(fig,'train_noise')
fig,ax=plt.subplots(figsize=(11,4.6));colors=[teal,orange,blue,red,'#85539B','#658B48'];
for i,p in enumerate(D['pca']['series']):ax.scatter(p['x'],p['y'],label=p['name'],s=28,color=colors[i],alpha=.75)
ax.set(xlabel='PC1 (10,50% phương sai)',ylabel='PC2 (6,69% phương sai)');ax.legend(ncol=3,frameon=False,loc='upper right');ax.grid(alpha=.15);save(fig,'pca')
em=pd.read_csv(r/'bai4/nhi/outputs/si_v14_vtln/refit/em_log_likelihood.csv');fig,ax=plt.subplots(1,2,figsize=(11.6,3.6));decreases=0;fractions=[]
for w,q in em.groupby('word_id'):
 y=q.log_likelihood.values;gain=y-y[0];norm=gain/max(gain[-1],1e-9);ax[0].plot(q.iteration,norm,color=teal,alpha=.2,lw=1);decreases+=int((np.diff(y)<-1e-6).sum());fractions.append(norm[min(19,len(y)-1)])
for w,col in zip([3,9,50],[teal,blue,orange]):
 q=em[em.word_id==w];ax[1].plot(q.iteration,(q.log_likelihood-q.log_likelihood.iloc[0])/1000,label=q.label.iloc[0],color=col,lw=2)
ax[0].set(xlabel='Vòng EM',ylabel='Tỷ lệ mức tăng cuối cùng',ylim=(0,1.03));ax[1].set(xlabel='Vòng EM',ylabel='Tăng log-likelihood (nghìn)');ax[1].legend(frameon=False);fig.tight_layout();save(fig,'em_actual');D['em_check']={'negative_steps':decreases,'median_gain_at20':float(np.median(fractions))}
# Reuse genuine research exhibits from supplied PDF, with an explicit illustrative scope.
for page,box,name in [(3,(70,120,700,385),'preprocess_ref'),(4,(70,123,1126,348),'mfcc_ref'),(8,(70,155,742,335),'speaker_eta_ref'),(11,(70,125,697,434),'state_em_ref'),(13,(70,157,1124,472),'vowel_ref')]:
 im=Image.open(f'/tmp/e5a_redesign/ref-{page:02d}.png');im.crop(box).save(assets/(name+'.png'))
fig,ax=plt.subplots(1,2,figsize=(11.6,3.8));ax[0].hist(ac[ac.split=='train'].rms_dbfs,bins=25,density=True,color=blue,alpha=.6,label='Train');ax[0].hist(ac[ac.split=='test'].rms_dbfs,bins=25,density=True,color=orange,alpha=.65,label='Test');ax[0].set(xlabel='RMS toàn WAV (dBFS)',ylabel='Mật độ');ax[0].legend(frameon=False);testsp=sp[sp.split=='test'];ax[1].bar(testsp.speaker,testsp.duration_ratio,color=teal);ax[1].axhline(1,color=navy,ls='--',lw=1);ax[1].set(xlabel='Speaker test',ylabel='Tỷ lệ thời lượng theo từ so với train',ylim=(0,1.4));fig.tight_layout();save(fig,'test_shift')
fig,ax=plt.subplots(figsize=(10.5,4.4));im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=5);ax.set(xticks=np.arange(0,52,5),xticklabels=np.arange(1,53,5),yticks=np.arange(0,52,5),yticklabels=np.arange(1,53,5),xlabel='Nhãn dự đoán, mã VC',ylabel='Nhãn thật, mã VC');fig.colorbar(im,ax=ax,label='Số WAV trong ô');fig.tight_layout();save(fig,'confusion')
# Warping uses the actual implementation.
sys.path[:0]=[str(r/'bai4/nhi'),str(r/'bai4/kien')]
from si_frontend import mel_filters
fig,ax=plt.subplots(1,2,figsize=(11.6,3.6));hz=np.fft.rfftfreq(512,1/16000)
for alpha,col in [(.88,orange),(1,navy),(1.12,teal)]:
 filters=mel_filters(16000,512,40,0,alpha)
 for j in [14,15,16]:ax[0].plot(hz,filters[j],color=col,alpha=.8,label=f'α = {alpha}' if j==14 else None)
ax[0].set(xlim=(500,2400),xlabel='Tần số (Hz)',ylabel='Trọng số bộ lọc');ax[0].legend(frameon=False);a=e.alpha.value_counts().sort_index();ax[1].bar(a.index,a.values,width=.014,color=teal);ax[1].set(xlabel='Alpha chọn trên WAV validation',ylabel='Số WAV, tổng 1.040');fig.tight_layout();save(fig,'warp')
D['alpha_stats']={'edge':int(((e.alpha==.88)|(e.alpha==1.12)).sum()),'counts':{str(k):int(v) for k,v in a.items()}}
# Viterbi lattice on the actual winning word of one of the five random samples.
import joblib
from e5a_decoder import infer,_score_branch
from si_frontend import apply_cmn
from si_sat import subtract_bias
vb=joblib.load(r/'bai4/nhi/outputs/si_v14_viterbi/refit/model_e5a_viterbi.joblib');pth=r/'bai4/Dataset_NhanDangTuRoiRac/test/U/U23.wav';res=infer(pth,vb,trace=True);sc,records=_score_branch(res['raw'],vb['base'],vb['config']);record=records[res['predicted_id']-1];rec=vb['base']['banks'][0][0];x=rec.scaler.transform(apply_cmn(res['raw'],vb['config'].frontend,vb['base']['mean_target']));x=subtract_bias(x,record['bias']);h=rec.models[res['predicted_id']];emission=h._compute_log_likelihood(x);fig,ax=plt.subplots(figsize=(11.2,3.8));ax.imshow(emission.T,aspect='auto',origin='lower',cmap='YlGnBu',extent=[0,len(x)*.01,.5,h.n_components+.5]);ax.step(np.arange(len(x))*.01,res['branches'][0]['path']+1,where='mid',color=orange,lw=2.6,label='Đường Viterbi thực');ax.set(xlabel='Thời gian sau VAD (s)',ylabel='State',yticks=[1,4,7,10,13]);ax.legend(frameon=True);fig.tight_layout();save(fig,'lattice')
D['example']=res['branches'];D.pop('example');D['fusion_example']=D['vselection']['samples'][1]
# hash snapshots of the deployed checkpoint
D['frozen_model_sha256']=hashlib.sha256((r/'bai4/nhi/outputs/si_v14_viterbi/refit/model_e5a_viterbi.joblib').read_bytes()).hexdigest()
(out/'analysis/deck_data.json').write_text(json.dumps(D,ensure_ascii=False,allow_nan=False));print(json.dumps({'test':D['vtest'],'paired':D['paired'],'em':D['em_check'],'alpha':D['alpha_stats']},ensure_ascii=False),flush=True)
