import csv, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, numpy as np
K='/media/haduckien/E/Studying/HK7/Speech_Processing/CK/bai4/kien/outputs/'
F=sys.argv[1]
HIGH=set('ABCDEFHLPT')
vers=[('V0','.'),('V1','v1'),('V2-C','v2'),('V3','v3'),('V4','v4')]
res={}
for name,d in vers:
    rows=list(csv.DictReader(open(K+d+'/validation_predictions.csv',encoding='utf-8-sig')))
    c=np.array([int(r['correct']) for r in rows]); spk=np.array([r['speaker'] for r in rows])
    hi=np.isin(spk,list(HIGH))
    res[name]=(c.mean()*100,c[hi].mean()*100,c[~hi].mean()*100,{s:c[spk==s].mean()*100 for s in sorted(set(spk))})
    print(name,int(c.sum()),[round(x,2) for x in res[name][:3]])
# V5-VTLN total from summary
fig,ax=plt.subplots(figsize=(8,3.2),layout='constrained')
x=np.arange(len(vers)); w=0.27
names=[v for v,_ in vers]
for k,(lab,col) in enumerate([('Toàn bộ 20 người','#34495e'),('Nhóm F0 cao (10 người)','#c0392b'),('Nhóm F0 thấp (10 người)','#2471a3')]):
    vals=[res[n][k] for n in names]
    b=ax.bar(x+(k-1)*w,vals,w,label=lab,color=col)
    ax.bar_label(b,fmt='%.1f',fontsize=7,padding=1)
ax.set_xticks(x,['V0\ntrim 30 dB, 7×3','V1\nVAD thích nghi','V2-C\n+ CMN có trọng số','V3\n+ sàn phương sai, 7×2','V4\n+ tăng cường dữ liệu'],fontsize=8)
ax.set_ylim(40,105); ax.set_ylabel('Accuracy 5-fold (%)'); ax.grid(axis='y',alpha=.3)
ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,frameon=False)
fig.savefig(F+'/b4_tien_trinh.png',dpi=200)
spk=sorted(res['V0'][3]); order=[s for s in spk if s in HIGH]+[s for s in spk if s not in HIGH]
fig,ax=plt.subplots(figsize=(8,2.8),layout='constrained')
x=np.arange(len(order))
ax.bar(x-0.2,[res['V0'][3][s] for s in order],0.4,color='#bdc3c7',label='V0')
ax.bar(x+0.2,[res['V4'][3][s] for s in order],0.4,color=['#c0392b' if s in HIGH else '#2471a3' for s in order],label='V4 (đỏ: F0 cao, xanh: F0 thấp)')
for i,s in enumerate(order): ax.text(i+0.2,res['V4'][3][s]+1,f"{res['V4'][3][s]:.0f}",ha='center',fontsize=6.5)
ax.set_xticks(x,order); ax.set_ylim(0,110); ax.set_ylabel('Accuracy (%)'); ax.axvline(9.5,color='k',lw=.8,ls='--')
ax.grid(axis='y',alpha=.3); ax.legend(fontsize=8,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False)
fig.savefig(F+'/b4_theo_nguoi_noi.png',dpi=200)
