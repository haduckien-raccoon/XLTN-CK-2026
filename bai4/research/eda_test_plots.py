"""Publication/export figures for the matched Bài 4 train/test audit."""

import json

import joblib
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from eda_test_features import BAI4, ROOT, OUT, CACHE
from eda_test_analysis import MODELS, COMPARISON

COLORS = {'train':'#64748b','test':'#ea7c24','U':'#1b9e77','V':'#4878cf','X':'#d73f49','Y':'#9b59b6','Z':'#b58b1b'}
FIGS = OUT / 'figures'


def figures(state=None):
    if state is None:
        state = joblib.load(CACHE/'analysis.joblib')
    FIGS.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'figure.dpi':110})
    df,people,ranks = state['df'],state['people'],state['ranks']
    tr,te = df[df.split.eq('train')],df[df.split.eq('test')]
    order = list('ABCDEFGHIJKLMNOPQRSTUVXYZ')
    p = people.set_index('speaker').loc[order]
    captions = {}

    def save(fig,name,caption):
        fig.savefig(FIGS/f'{name}.png',dpi=155,bbox_inches='tight',facecolor='white')
        plt.close(fig)
        captions[name] = caption

    fig,axes = plt.subplots(2,3,figsize=(15,8),layout='constrained')
    metrics = [('duration_s','Độ dài WAV (s)'),('rms_dbfs','RMS toàn WAV (dBFS)'),('snr_proxy_db','Chỉ báo SNR P99−P10 (dB)'),
               ('prod_speech_s','Vùng VAD production (s)'),('prod_diag_iou','IoU hai vùng VAD'),('same_word_train_distance','Khoảng cách tới mẫu cùng từ train')]
    for ax,(metric,title) in zip(axes.flat,metrics):
        result=ax.boxplot([tr[metric].dropna(),te[metric].dropna()],tick_labels=['Train','Test'],showfliers=False,patch_artist=True)
        for patch,color in zip(result['boxes'],[COLORS['train'],COLORS['test']]):patch.set_facecolor(color);patch.set_alpha(.6)
        ax.set_title(title)
        for x,part in enumerate([tr,te],1):ax.text(x,part[metric].median(),f" {part[metric].median():.2f}",va='center',fontsize=9)
    save(fig,'01_train_test_distributions','Các chỉ báo được tính lại bằng cùng định nghĩa trên 1.040 train và 260 test; hộp không hiển thị ngoại lệ.')

    fig,axes=plt.subplots(4,1,figsize=(16,12),sharex=True,layout='constrained')
    for ax,(metric,title) in zip(axes,[('f0_hz','F0 trung vị (Hz)'),('rms_dbfs','RMS trung vị (dBFS)'),
                                      ('snr_proxy_db','Chỉ báo SNR trung vị (dB)'),('prod_speech_s','Vùng VAD production trung vị (s)')]):
        ax.bar(order,p[metric],color=[COLORS[s] if s in 'UVXYZ' else COLORS['train'] for s in order])
        ax.axvline(19.5,color='black',ls='--',lw=1)
        ax.set_ylabel(title)
        if metric=='f0_hz':ax.axhline(165,ls=':',color='black',label='Ngưỡng EDA cũ: 165 Hz');ax.legend()
    axes[-1].set_xticks(range(25),order);axes[0].set_title('20 người train A–T và 5 người test U, V, X, Y, Z')
    save(fig,'02_speaker_acoustic_profile','Cao độ, âm lượng, độ tương phản năng lượng và độ dài vùng tiếng nói theo từng người; màu riêng cho test.')

    fig,axes=plt.subplots(1,2,figsize=(15,5.5),layout='constrained')
    for split,part in people.groupby('split'):
        axes[0].scatter(part.f0_hz,part.snr_proxy_db,s=80 if split=='test' else 35,c=COLORS[split],label=split,alpha=.8)
        for r in part.itertuples():axes[0].annotate(r.speaker,(r.f0_hz,r.snr_proxy_db),xytext=(3,3),textcoords='offset points',fontsize=9)
    axes[0].set(xlabel='F0 trung vị (Hz)',ylabel='Chỉ báo SNR (dB)',title='F0 cao không bảo đảm chất lượng âm học');axes[0].legend()
    x=np.arange(2)
    for j,(short,name) in enumerate([('v10','V10'),('e5a','E5a cố định')]):
        for k,(split,label) in enumerate([('train','CV'),('test','Test')]):
            vals=[100*df[(df.split==split)&(df.f0_group==g)][f'{short}_ok'].mean() for g in ['low','high']]
            bars=axes[1].bar(x+(j*2+k-1.5)*.19,vals,.18,label=f'{name} {label}')
            axes[1].bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
    axes[1].set(xticks=x,xticklabels=['F0 ≤165 Hz','F0 >165 Hz'],ylim=(0,112),ylabel='Top-1 (%)',title='Mức giảm tập trung ở nhóm F0 cao mới');axes[1].legend(fontsize=8,ncol=2)
    save(fig,'03_f0_groups_and_accuracy','Phân nhóm F0 dùng ngưỡng có trước 165 Hz, không phải nhãn giới tính. CV lấy dự đoán ngoài fold của cấu hình cố định.')

    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for split,part in df.groupby('split'):
        axes[0].scatter(part.diag_speech_s,part.prod_speech_s,s=10,alpha=.3,c=COLORS[split],label=split)
        axes[1].hist(part.prod_diag_iou,bins=np.linspace(0,1,26),density=True,histtype='step',lw=2,color=COLORS[split],label=split)
    axes[0].plot([0,1.5],[0,1.5],'k--',lw=1);axes[0].set(xlim=(0,1.3),ylim=(0,1.3),xlabel='VAD EDA v2 (s)',ylabel='VAD production (s)',title='Hai vùng cắt tự động');axes[0].legend()
    axes[1].set(xlabel='IoU',ylabel='Mật độ',title='Độ đồng thuận VAD train và test');axes[1].legend()
    for speaker,part in te.groupby('speaker'):
        axes[2].scatter(part.prod_diag_iou,part.v10_rank,s=22,alpha=.7,c=COLORS[speaker],label=speaker)
    axes[2].set(xlabel='IoU hai VAD',ylabel='Hạng từ đúng ở V10',yscale='log',title='VAD không giải thích toàn bộ lỗi');axes[2].legend()
    save(fig,'04_vad_audit','VAD EDA v2 giữ nguyên từ notebook train; không có biên cắt thủ công làm chuẩn. IoU thấp chỉ là dấu hiệu cần kiểm tra.')

    words=state['word_summary'];labels=[f'{r.word_id:02d} {r.word}' for r in words.itertuples()]
    fig,axes=plt.subplots(2,1,figsize=(20,9),layout='constrained')
    axes[0].plot(range(52),words.train_speech_s,'o-',ms=3,label='Train');axes[0].plot(range(52),words.test_speech_s,'o-',ms=3,label='Test')
    axes[0].set(ylabel='Trung vị vùng VAD (s)',title='Độ dài của cùng 52 từ');axes[0].legend();axes[0].set_xticks(range(52),labels,rotation=90,fontsize=7)
    axes[1].bar(range(52),words.duration_ratio,color=np.where(words.duration_ratio<.85,'#d73f49','#4878cf'))
    axes[1].axhline(1,color='black',ls='--');axes[1].set(ylabel='Test / trung vị train cùng từ',title='Chuẩn hóa độ dài theo từng từ; đây không phải tốc độ nói đo trực tiếp');axes[1].set_xticks(range(52),labels,rotation=90,fontsize=7)
    save(fig,'05_word_duration','WAV test ngắn hơn không đồng nghĩa mọi từ được đọc nhanh hơn. Độ dài tiếng nói được đo bằng cùng VAD production.')

    fig,axes=plt.subplots(1,2,figsize=(16,7),layout='constrained')
    indices=[people.index[people.speaker.eq(s)][0] for s in order]
    image=axes[0].imshow(state['speaker_z'][indices],cmap='coolwarm',vmin=-3,vmax=3,aspect='auto')
    axes[0].set_xticks(range(12),[f'C{i}' for i in range(1,13)]);axes[0].set_yticks(range(25),order);axes[0].axhline(19.5,color='black');axes[0].set_title('Mean MFCC theo người nói / SD giữa 20 người train');fig.colorbar(image,ax=axes[0],shrink=.7)
    for row in people.itertuples():
        color=COLORS[row.speaker] if row.split=='test' else COLORS['train']
        axes[1].scatter(row.pc1,row.pc2,c=color,s=100 if row.split=='test' else 35,marker='*' if row.split=='test' else 'o')
        axes[1].annotate(row.speaker,(row.pc1,row.pc2),xytext=(4,3),textcoords='offset points')
    ev=state['summary']['speaker_pca_explained'];axes[1].set(xlabel=f'PC1 ({100*ev[0]:.1f}%)',ylabel=f'PC2 ({100*ev[1]:.1f}%)',title='PCA fit trên 20 train; test chỉ transform')
    save(fig,'06_speaker_mfcc_shift','Mỗi người có cùng 52 từ. Tính mean C1–C12 trên từng WAV rồi lấy đều theo từ; scaler/PCA chỉ fit trên train.')

    fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    shift=state['mfcc_shift'];axes[0].bar(range(39),shift.wasserstein_train_sd,color=['#4878cf']*13+['#1b9e77']*13+['#9b59b6']*13)
    axes[0].set_xticks(range(39),shift.coefficient,rotation=90,fontsize=7);axes[0].set(ylabel='Wasserstein / SD train',title='Dịch chuyển phân bố MFCC sau Weighted CMN')
    for split,part in df.groupby('split'):
        axes[1].hist(part.same_word_train_distance,bins=np.linspace(0,2.5,35),density=True,histtype='step',lw=2,color=COLORS[split],label=split)
    cutoff=state['summary']['train_embedding_distance_p95'];axes[1].axvline(cutoff,color='black',ls='--',label='P95 train');axes[1].set(xlabel='Khoảng cách tới mẫu cùng từ',ylabel='Mật độ',title='Train: prototype leave-one-out');axes[1].legend(fontsize=8)
    boxes=axes[2].boxplot([te[te.speaker.eq(s)].same_word_train_distance for s in 'UVXYZ'],tick_labels=list('UVXYZ'),patch_artist=True)
    for patch,s in zip(boxes['boxes'],'UVXYZ'):patch.set_facecolor(COLORS[s]);patch.set_alpha(.6)
    axes[2].axhline(cutoff,color='black',ls='--');axes[2].set(ylabel='Khoảng cách tới mẫu cùng từ',title='Y có 21/52 WAV vượt P95 train')
    save(fig,'07_feature_distribution_shift','Embedding gồm mean C1–C12 ở 3 phần thời gian và log số khung (37 chiều), sau Weighted CMN. Chuẩn hóa fit train; khoảng cách đã chia √37.')

    fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
    vowels=df[df.word_id.between(47,51)&df.F1_hz.notna()&df.F2_hz.notna()]
    for k,w in enumerate(range(47,52)):
        color=plt.get_cmap('tab10')(k)
        for split,part in vowels[vowels.word_id.eq(w)].groupby('split'):
            ax.scatter(part.F2_hz,part.F1_hz,c=[color],alpha=.35 if split=='train' else 1,s=25 if split=='train' else 85,marker='o' if split=='train' else 'x',label=f'{part.word.iloc[0]} {split}')
            if split=='test':
                for r in part.itertuples():ax.annotate(r.speaker,(r.F2_hz,r.F1_hz),fontsize=8)
    ax.invert_xaxis();ax.invert_yaxis();ax.set(xlabel='F2 (Hz)',ylabel='F1 (Hz)',title='LPC của 5 từ nguyên âm (train: chấm, test: ×)');ax.legend(ncol=2,fontsize=8)
    save(fig,'08_vowel_formants','LPC order 18, đoạn 1/3 giữa VAD EDA v2, cùng cách tính như train. Ước lượng tự động này không đủ xác nhận hay bác bỏ nhãn.')

    fig,axes=plt.subplots(1,2,figsize=(16,5.5),layout='constrained')
    names=['V10','E5a cố định','V12 Inductive','V12 Batch'];cv=[915/1040*100,911/1040*100,868/1040*100,941/1040*100];test_acc=[189/260*100,185/260*100,185/260*100,204/260*100]
    x=np.arange(4);b1=axes[0].bar(x-.18,cv,.36,label='CV ngoài fold',color=COLORS['train']);b2=axes[0].bar(x+.18,test_acc,.36,label='Test độc lập',color=COLORS['test'])
    axes[0].bar_label(b1,fmt='%.2f',padding=3,fontsize=8);axes[0].bar_label(b2,fmt='%.2f',padding=3,fontsize=8);axes[0].set(xticks=x,xticklabels=names,ylim=(0,105),ylabel='Top-1 (%)',title='So đúng chế độ suy luận và cấu hình cố định');axes[0].legend()
    for k,(short,name) in enumerate([('v10_acc','V10'),('e5a_acc','E5a'),('v12ind_acc','V12 độc lập'),('v12batch_acc','V12 thư mục')]):
        vals=people[people.split.eq('test')].set_index('speaker').loc[list('UVXYZ'),short]
        bars=axes[1].bar(np.arange(5)+(k-1.5)*.2,vals,.19,label=name);axes[1].bar_label(bars,fmt='%.0f',padding=2,fontsize=7)
    axes[1].set(xticks=np.arange(5),xticklabels=list('UVXYZ'),ylim=(0,112),ylabel='Top-1 (%)',title='Test không khó đều ở cả 5 người');axes[1].legend(ncol=2,fontsize=8)
    save(fig,'09_cv_to_test_gap','E5a cố định: 911/1.040 trên fold cũ; không dùng 920/1.040 của quy trình nested làm cùng một cấu hình. Mốc V12 lấy hồ sơ lịch sử của dự án.')

    fig,axes=plt.subplots(1,2,figsize=(15,5.5),layout='constrained')
    labels_rank=['1','2–3','4–5','6–10','>10'];boundaries=[0,1,3,5,10,52]
    bottom=np.zeros(4)
    for j,label in enumerate(labels_rank):
        vals=np.array([((ranks[ranks.model.eq(m)].true_rank>boundaries[j])&(ranks[ranks.model.eq(m)].true_rank<=boundaries[j+1])).sum() for m in MODELS])/260*100
        bars=axes[0].bar(list(MODELS),vals,bottom=bottom,label=label)
        for bar,value in zip(bars,vals):
            if value>3:axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_y()+bar.get_height()/2,f'{value:.1f}',ha='center',va='center',fontsize=8)
        bottom+=vals
    axes[0].set(ylabel='% WAV',title='Hạng của từ đúng trong 52 điểm');axes[0].legend(title='Hạng',fontsize=8)
    for s,part in te.groupby('speaker'):
        axes[1].hist(part.v10_rank,bins=np.arange(.5,53.5),histtype='step',lw=1.7,label=s,color=COLORS[s])
    axes[1].set(xlabel='Hạng từ đúng ở V10',ylabel='Số WAV',title='Nhiều lỗi là xếp hạng gần; vẫn có ngoại lệ xa');axes[1].legend()
    save(fig,'10_true_label_ranks','Top-5 cao hơn nhiều Top-1: từ đúng thường còn trong nhóm ứng viên. Phân bố này không chứng minh mọi nhãn đều đúng.')

    fig,axes=plt.subplots(1,3,figsize=(19,6),layout='constrained')
    for ax,model in zip(axes,['E5a','V10','V12 Batch']):
        c=state['confusions'][state['confusions'].model.eq(model)].head(10).iloc[::-1]
        ax.barh([f'{r.true_label} → {r.predicted_label}' for r in c.itertuples()],c['count'],color=COLORS['test'])
        ax.set(title=model,xlabel='Số WAV nhầm theo một chiều')
    save(fig,'11_frequent_confusions','Các cặp nhầm cụ thể ở test; mã từ được đối chiếu bảng Word sau dự đoán.')

    matrix=words[['v10_cv_pct','v10_test_pct','e5a_cv_pct','e5a_test_pct','v12ind_pct','v12batch_pct']].to_numpy()
    fig,ax=plt.subplots(figsize=(10,16),layout='constrained')
    im=ax.imshow(matrix,aspect='auto',cmap='RdYlGn',vmin=0,vmax=100)
    ax.set_xticks(range(6),['V10 CV','V10 test','E5a CV','E5a test','V12 độc lập','V12 thư mục'],rotation=25,ha='right')
    ax.set_yticks(range(52),labels,fontsize=9)
    for i in range(52):
        for j in range(6):ax.text(j,i,f'{matrix[i,j]:.0f}',ha='center',va='center',fontsize=8,color='black')
    fig.colorbar(im,ax=ax,shrink=.4,label='Top-1 (%)');ax.set_title('Độ chính xác theo từ: train-CV có 20 WAV/từ, test có 5 WAV/từ')
    save(fig,'12_accuracy_by_word','Mỗi lỗi test làm accuracy của một từ giảm 20 điểm phần trăm; cần đọc cùng số mẫu nhỏ.')

    front=pd.read_csv(OUT/'diagnostics/v10_frontend_diagnostic.csv');branch=pd.read_csv(OUT/'diagnostics/e5a_branch_diagnostic.csv')
    fig,axes=plt.subplots(1,3,figsize=(18,6),layout='constrained')
    bars=axes[0].barh(['V10 chốt','VAD EDA v2','trim 30 dB','Tăng gain ×4'],front.correct,color=['#64748b','#ea7c24','#d73f49','#4878cf']);axes[0].bar_label(bars,padding=3);axes[0].set(xlim=(0,225),xlabel='WAV đúng /260',title='Checkpoint V10 giữ nguyên')
    bars=axes[1].bar(['w=0','w=0,5 chốt','w=1'],branch.correct,color=['#64748b','#ea7c24','#9b59b6']);axes[1].bar_label(bars,padding=3);axes[1].set(ylim=(0,210),ylabel='WAV đúng /260',title='Hai nhánh E5a đã fit; không chọn lại w')
    tp=people[people.split.eq('test')].set_index('speaker').loc[list('UVXYZ')]
    x=np.arange(5);b=axes[2].bar(x-.18,tp.v12ind_acc/100*52,.36,label='Mean train');axes[2].bar_label(b,fmt='%.0f',padding=2);b=axes[2].bar(x+.18,tp.v12batch_acc/100*52,.36,label='Mean thư mục test');axes[2].bar_label(b,fmt='%.0f',padding=2)
    axes[2].set(xticks=x,xticklabels=list('UVXYZ'),ylim=(0,58),ylabel='WAV đúng /52',title='Cùng checkpoint V12: chỉ đổi CMN');axes[2].legend(fontsize=8)
    save(fig,'13_fixed_diagnostic_contrasts','Các phép đối chiếu cố định để giải thích, không thay thế kết quả chốt. VAD theo thông số đã có trong train EDA; không quét tham số test.')

    fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    for split,part in df.groupby('split'):
        axes[0].hist(part.k70,bins=np.arange(.5,17.5),density=True,histtype='step',lw=2,color=COLORS[split],label=split)
        axes[1].hist(part.frames_per_state,bins=np.linspace(0,12,30),density=True,histtype='step',lw=2,color=COLORS[split],label=split)
    axes[0].set(xlabel='Số đoạn giải thích 70% biến thiên C1–C12',ylabel='Mật độ',title='Độ phức tạp phổ theo thời gian');axes[0].legend()
    axes[1].axvline(1,color='black',ls='--');axes[1].set(xlabel='Số khung / số state V10 của từ',ylabel='Mật độ',title='Không có WAV test ngắn hơn số state');axes[1].legend()
    save(fig,'14_temporal_structure_and_states','k70 là phân đoạn tối ưu hằng từng khúc để mô tả biến thiên, không phải số âm vị thật. HMM cho phép kết thúc trước state cuối.')

    tones={}
    from word_lexicon import LEX_TXT
    for line in LEX_TXT.strip().splitlines():
        w,on,me,nu,co,tone=line.split('|')
        if '+' not in tone:tones[int(w)]=tone
    fig,axes=plt.subplots(1,2,figsize=(15,5),layout='constrained')
    for ax,split in zip(axes,['train','test']):
        for tone in ['ngang','huyền','sắc','hỏi','nặng']:
            contours=[]
            for r in state['records']:
                row=r['row']
                if row['split']!=split or tones.get(row['word_id'])!=tone:continue
                valid=np.isfinite(r['f0'])&r['voiced']
                if valid.sum()<6:continue
                ii=np.flatnonzero(valid);f=r['f0'][ii[0]:ii[-1]+1];good=np.isfinite(f)
                st=12*np.log2(f/p.loc[row['speaker'],'f0_hz'])
                if good.sum()<4:continue
                contours.append(np.interp(np.linspace(0,1,20),np.linspace(0,1,len(f))[good],st[good]))
            if contours:
                c=np.asarray(contours);ax.plot(np.linspace(0,1,20),c.mean(0),label=f'{tone} (n={len(c)})')
        ax.set(xlabel='Thời gian chuẩn hóa vùng hữu thanh',ylabel='Semitone so với F0 người nói',title=f'Đường nét thanh điệu {split}');ax.legend(fontsize=8)
    save(fig,'15_f0_tone_contours','Đường nét F0 từ pYIN trên VAD EDA v2, chỉ dùng khi đủ khung hữu thanh. Không dùng để suy ra vùng miền hay nhãn giới tính.')

    with np.load(OUT/'diagnostics/e5a_scores.npz') as a:alpha=a['alpha'];files=a['files'].astype(str)
    ad=pd.DataFrame({'file':files,'alpha':alpha});ad['speaker']=ad.file.str.split('/').str[0]
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
    axes[0].hist(alpha,bins=np.arange(.87,1.14,.02),edgecolor='white',color=COLORS['test']);axes[0].set(xlabel='α VTLN được chọn',ylabel='Số WAV',title='Lưới cố định 0,88–1,12 của E5a')
    axes[1].boxplot([ad[ad.speaker.eq(s)].alpha for s in 'UVXYZ'],tick_labels=list('UVXYZ'));axes[1].axhline(1,color='black',ls='--');axes[1].set(ylabel='α VTLN',title='Hệ số uốn tần số theo người nói')
    save(fig,'16_vtln_alpha','Alpha do mô hình chọn từ âm thanh của từng WAV. Không dùng nhãn để chọn alpha khi test; không suy ra alpha tối ưu nằm ngoài lưới từ biểu đồ này.')

    # Six reviewable cases, chosen descriptively after observing errors.
    with np.load(OUT/'diagnostics/v10_frontend_scores.npz') as a:diag_pred=a['scores_1'].argmax(1)+1
    case_df=te.copy();case_df['diag_vad_pred']=diag_pred
    chosen=[]
    rules=[('X: lỗi hạng xa / âm học khó',case_df[case_df.speaker.eq('X')&case_df.v10_ok.eq(0)].sort_values(['v10_rank','snr_proxy_db'],ascending=[False,True])),
           ('Y: lệch mẫu MFCC cùng từ',case_df[case_df.speaker.eq('Y')&case_df.v10_ok.eq(0)].sort_values('same_word_train_distance',ascending=False)),
           ('Z: phát âm ngắn',case_df[case_df.speaker.eq('Z')&case_df.v10_ok.eq(0)].sort_values('duration_vs_train_word')),
           ('O → To: âm đầu cần phân biệt',case_df[case_df.word_id.eq(50)&case_df.v10_pred.eq(16)]),
           ('VAD EDA sửa đúng một lỗi',case_df[case_df.v10_ok.eq(0)&case_df.diag_vad_pred.eq(case_df.word_id)].sort_values('prod_diag_iou')),
           ('V: trường hợp đúng để đối chiếu',case_df[case_df.speaker.eq('V')&case_df.v10_ok.eq(1)].sort_values('snr_proxy_db',ascending=False))]
    for reason,candidates in rules:
        candidates=candidates[~candidates.file.isin([r['file'] for r in chosen])]
        if len(candidates):
            row=candidates.iloc[0].to_dict();row['reason']=reason
            ref=tr[tr.word_id.eq(row['word_id'])].copy();ref['pitch_gap']=abs(ref.speaker_f0_hz-row['speaker_f0_hz']);ref=ref.sort_values('pitch_gap').iloc[0]
            row['train_reference']=ref.file;chosen.append(row)
    pd.DataFrame(chosen).to_csv(OUT/'audio_review_cases.csv',index=False,encoding='utf-8-sig')
    for page in range(2):
        group=chosen[page*3:(page+1)*3]
        fig,axes=plt.subplots(6,2,figsize=(16,15),layout='constrained',gridspec_kw={'height_ratios':[1,2]*3})
        for k,row in enumerate(group):
            for col,(split,file) in enumerate([('train',row['train_reference']),('test',row['file'])]):
                sample=df[(df.split==split)&(df.file==file)].iloc[0]
                path=BAI4/'Dataset_NhanDangTuRoiRac'/split/file;wave,sr=sf.read(path,dtype='float32')
                t=np.arange(len(wave))/sr;aw,aspec=axes[2*k,col],axes[2*k+1,col]
                aw.plot(t,wave,lw=.5,color='#364152');aw.axvspan(sample.prod_start_s,sample.prod_stop_s,color='#4878cf',alpha=.16)
                for bound in (sample.diag_start_s,sample.diag_stop_s):aw.axvline(bound,color='#1b9e77',ls='--',lw=1)
                aw.set_xlim(0,len(wave)/sr)
                aw.set_title(f"{split}: {file} · {sample.word} · RMS {sample.rms_dbfs:.1f} dBFS\n"+(row['reason'] if split=='test' else 'Cùng từ; chọn người train có F0 gần nhất'),fontsize=9)
                spec=np.abs(librosa.stft(wave,n_fft=512,hop_length=160,win_length=400))
                db=librosa.amplitude_to_db(spec,ref=np.max)
                aspec.imshow(db,origin='lower',aspect='auto',extent=(0,len(wave)/sr,0,sr/2),vmin=-70,vmax=0,cmap='magma');aspec.set_ylim(0,4000)
                for bound in (sample.prod_start_s,sample.prod_stop_s):aspec.axvline(bound,color='#79aaf5',lw=1)
                for bound in (sample.diag_start_s,sample.diag_stop_s):aspec.axvline(bound,color='#31e6bd',ls='--',lw=1)
                aspec.set(xlabel='Thời gian (s)',ylabel='Hz')
        save(fig,f'17{chr(97+page)}_wave_spectrogram_cases','Cột trái: cùng từ ở train, chọn F0 gần nhất; cột phải: test. Xanh dương: VAD production; xanh lá nét đứt: VAD EDA v2. Phổ hiển thị dB tương đối đỉnh từng WAV.')

    (FIGS/'captions.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'Exported {len(captions)} EDA figures to {FIGS}',flush=True)
    return captions


if __name__=='__main__':
    figures()
