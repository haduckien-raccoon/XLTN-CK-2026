"""Visualize both E5a branches' Viterbi alignments for five random test WAVs."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from si_common import BAI4
from si_frontend import apply_cmn, extract
from si_sat import STATIC, bias_terms, map_penalty, subtract_bias, _shifted_posterior
from si_stack import (_bank_variants, _first_pass, _score_branch, _shortlist,
                      choose_warp, load_bundle, predict_one)
from word_audio import filename_label, read_waveform, wav_paths

MODEL=BAI4/'nhi/outputs/si_v14_vtln/refit/model_e5a_vtln.joblib'
TEST=BAI4/'Dataset_NhanDangTuRoiRac/test'
OUTPUT=BAI4/'nhi/outputs/si_v14_vtln/test/viterbi_5'


def alignment(raw,branch,config,word):
    """Recover the exact MAP component/bias used by this branch for the chosen word."""
    assert config.bank_tau==0 and len(branch['banks'][0])==1
    recognizer=branch['banks'][0][0]
    x=recognizer.scaler.transform(apply_cmn(raw,config.frontend,branch['mean_target']))
    hmm=recognizer.models[word]
    prior=branch['prior']
    component=0
    if prior is None:
        shifted=x;penalty=0.
    else:
        means,variances,weights=prior
        likelihoods=_first_pass(recognizer,x,prior)
        shortlist=_shortlist(np.argsort(-likelihoods,axis=1,kind='stable'),config.top_k)
        terms=bias_terms(hmm,x)
        candidates=[]
        for mean,var,weight in zip(*prior,strict=True):
            bias=mean.copy()
            if config.sat=='map' and word-1 in shortlist:
                prior_precision=config.tau/var
                _,gamma=_shifted_posterior(hmm,x,bias,terms)
                _,target_precision,precision,*_=terms
                for iteration in range(config.map_iterations):
                    occupancy=gamma.sum(axis=0)
                    denominator=np.einsum('sk,skd->d',occupancy,precision)+prior_precision
                    numerator=np.einsum('tsk,tskd->d',gamma,target_precision)+prior_precision*mean
                    bias=numerator/denominator
                    score,gamma=_shifted_posterior(hmm,x,bias,terms,posterior=iteration+1<config.map_iterations)
            else:
                score=hmm.score(subtract_bias(x,bias))
            penalty=map_penalty(bias,mean,var,weight,config.tau)
            candidates.append((score+penalty,bias.copy(),penalty))
        component=int(np.argmax([r[0] for r in candidates]))
        expected,bias,penalty=candidates[component]
        shifted=subtract_bias(x,bias)
    forward=hmm.score(shifted)
    production=float(_bank_variants(recognizer,apply_cmn(raw,config.frontend,branch['mean_target']),prior,[config])[config][word-1])
    np.testing.assert_allclose(forward+penalty,production,atol=1e-6,rtol=1e-10)
    viterbi,path=hmm.decode(shifted,algorithm='viterbi')
    assert len(path)==len(raw) and path[0]==0 and np.isin(np.diff(path),[0,1]).all()
    assert viterbi<=forward+1e-7
    # Independently check the score of the returned path against emissions and transitions.
    emission=hmm._compute_log_likelihood(shifted)
    direct=np.log(hmm.startprob_[path[0]])+emission[np.arange(len(path)),path].sum()
    direct+=np.log(hmm.transmat_[path[:-1],path[1:]]).sum()
    np.testing.assert_allclose(direct,viterbi,atol=1e-7)
    return {'path':path,'n_states':hmm.n_components,'forward':float(forward),'viterbi':float(viterbi),
            'penalty':float(penalty),'branch_score_per_frame':production/len(raw),'prior_component':component}


def draw_path(ax,result,color):
    path=result['path']+1;t=np.arange(len(path))*.01
    ax.step(t,path,where='mid',color=color,lw=2)
    changes=np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
    for a,b in zip(changes[:-1],changes[1:]):
        ax.axvspan(max(0,(a-.5)*.01),(b-.5)*.01,color=color,alpha=.08 if path[a]%2 else .16)
    ax.set(yticks=np.arange(1,result['n_states']+1),ylim=(.5,result['n_states']+.5),
           xlim=(0,max(.01,t[-1])),ylabel='Trạng thái',xlabel='Thời gian sau VAD (s)')
    ax.grid(alpha=.2)


def run(seed=42):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    checksum=sha256(MODEL.read_bytes()).hexdigest()
    bundle=load_bundle(MODEL);config=replace(bundle['config'],vtln_weight=0.)
    assert bundle['config'].vtln_weight==.5
    all_paths=wav_paths(TEST)
    selected=np.random.default_rng(seed).choice(len(all_paths),size=5,replace=False)
    saved=pd.read_csv(OUTPUT.parent/'test_predictions.csv').set_index('file')
    items=[];frame_rows=[];segment_rows=[]
    with threadpool_limits(limits=1):
        for idx in selected:
            path=all_paths[idx];file=path.relative_to(TEST).as_posix()
            wave=read_waveform(path,config.frontend.audio)
            raw,segment=extract(wave,config.frontend,path)
            base=_score_branch(raw,bundle['base'],[config])[config]
            alpha,warped=choose_warp(wave,raw,bundle['base'],config,np.argsort(-base,kind='stable')[:3],path)
            warp_scores=_score_branch(warped,bundle['warped'],[config])[config]
            fusion=.5*base/len(raw)+.5*warp_scores/len(warped)
            np.testing.assert_allclose(fusion,predict_one(path,bundle),atol=1e-9)
            predicted=int(fusion.argmax()+1)
            assert predicted==int(saved.loc[file,'predicted_id'])
            truth=filename_label(path)[1]
            branches=[alignment(raw,bundle['base'],config,predicted),alignment(warped,bundle['warped'],config,predicted)]
            item={'file':file,'true_id':truth,'true_label':bundle['labels'][truth],
                  'predicted_id':predicted,'predicted_label':bundle['labels'][predicted],
                  'correct':predicted==truth,'alpha':float(alpha),'figure':path.stem+'_viterbi.png',
                  'branches':[{k:v for k,v in r.items() if k!='path'} for r in branches]}
            items.append(item)
            for name,result in zip(['MFCC thường','VTLN'],branches):
                state_path=result['path']
                for frame,state in enumerate(state_path):
                    frame_rows.append({'file':file,'branch':name,'frame':frame,'time_after_vad_s':frame*.01,
                                       'time_in_wav_s':segment.start/16000+frame*.01,
                                       'state_0based':int(state),'state_1based':int(state+1)})
                edges=np.r_[0,np.flatnonzero(np.diff(state_path))+1,len(state_path)]
                for a,b in zip(edges[:-1],edges[1:]):
                    segment_rows.append({'file':file,'branch':name,'state_1based':int(state_path[a]+1),
                                         'first_frame':int(a),'last_frame_inclusive':int(b-1),'n_frames':int(b-a)})
            fig,axes=plt.subplots(4,1,figsize=(13,10),layout='constrained',gridspec_kw={'height_ratios':[1,1.2,1,1]})
            t=np.arange(len(wave))/16000
            axes[0].plot(t,wave,lw=.6,color='#475569');axes[0].axvspan(segment.start/16000,segment.stop/16000,color='#16a085',alpha=.2)
            axes[0].set(xlabel='Thời gian trong WAV (s)',ylabel='Biên độ',title='Dạng sóng; nền xanh là vùng VAD')
            axes[1].imshow(raw.T,origin='lower',aspect='auto',extent=(0,len(raw)*.01,0,39),cmap='magma')
            axes[1].set(xlabel='Thời gian sau VAD (s)',ylabel='Chiều MFCC39',title='Đặc trưng nhánh thường trước CMN/scaler/MAP')
            for ax,result,name,color in zip(axes[2:],branches,['Nhánh thường',f'Nhánh VTLN (α={alpha:.2f})'],['#2874a6','#139b86']):
                draw_path(ax,result,color)
                ax.set_title(f"{name}: Viterbi của HMM từ dự đoán; {len(result['path'])} khung, {len(np.unique(result['path']))}/{result['n_states']} state được thăm")
            fig.suptitle(f"{file} | Nhãn: {item['true_label']} | E5a dự đoán: {item['predicted_label']} ({'đúng' if item['correct'] else 'sai'})",fontsize=14)
            fig.savefig(OUTPUT/item['figure'],dpi=150);plt.close(fig)
            item['_paths']=branches
    fig,axes=plt.subplots(5,2,figsize=(15,15),layout='constrained')
    for row,item in enumerate(items):
        for col,(result,color) in enumerate(zip(item.pop('_paths'),['#2874a6','#139b86'])):
            draw_path(axes[row,col],result,color)
            axes[row,col].set_title(f"{item['file']} | {item['true_label']} → {item['predicted_label']} | "+('MFCC thường' if col==0 else f"VTLN α={item['alpha']:.2f}"),fontsize=11)
    fig.suptitle('E5a đã chốt: Viterbi tại HMM của từ dự đoán trong từng nhánh\n5 WAV test chọn ngẫu nhiên không hoàn lại, seed=42; state 1–S là trạng thái ẩn, không phải nhãn âm vị',fontsize=14)
    fig.savefig(OUTPUT/'viterbi_5_samples.png',dpi=135);plt.close(fig)
    pd.DataFrame(frame_rows).to_csv(OUTPUT/'viterbi_frames.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(segment_rows).to_csv(OUTPUT/'viterbi_state_segments.csv',index=False,encoding='utf-8-sig')
    assert sha256(MODEL.read_bytes()).hexdigest()==checksum
    metadata={'seed':seed,'sampling':'uniform without replacement from sorted 260 test WAVs; no filtering by outcome',
              'model_sha256':checksum,'model_unchanged':True,'weight':.5,'samples':items,
              'interpretation':'E5a classifies with fused Forward scores. Two separate Viterbi paths condition on the final predicted class and the exact selected MAP component/bias. There is no single Viterbi path for score fusion.',
              'time_grid':'10 ms frame centers after VAD; overlapping 25 ms analysis windows. State IDs displayed 1-based. No final-state constraint.'}
    (OUTPUT/'selection_and_checks.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    lines=['# E5a: Viterbi trên 5 mẫu test ngẫu nhiên','',metadata['interpretation'],'',
           'Chọn ngẫu nhiên đều 5/260 WAV, không hoàn lại, seed=42, không chọn lại theo đúng/sai. Mô hình E5a VTLN w=0,5 giữ nguyên.',
           '', '| WAV | Nhãn | Dự đoán E5a | Đúng | α |','| --- | --- | --- | --- | --- |']
    lines += [f"| {i['file']} | {i['true_label']} | {i['predicted_label']} | {i['correct']} | {i['alpha']:.2f} |" for i in items]
    lines += ['', '![Tổng quan hai nhánh](viterbi_5_samples.png)','',
              'Trục ngang là thời gian sau VAD, mỗi khung cách 10 ms. Trục dọc là state ẩn 1–S. Đoạn ngang: ở lại state; bước lên: tiến state. State không được gán nhãn âm vị. Đường có thể dừng trước state cuối vì topology chấm hiện tại không bắt buộc kết thúc ở state cuối.',
              '', 'Viterbi tối đa hóa xác suất của một chuỗi trạng thái; Forward cộng xác suất các chuỗi trạng thái. Hai điểm không bằng nhau và không thay thế nhau trong gói nhận dạng đã chốt.',
              '', 'Đã kiểm tra: đủ một state/khung; bắt đầu state 1; chỉ tự lặp hoặc tiến 1; tổng điểm đường khớp decoder; Viterbi ≤ Forward; điểm nhánh có MAP khớp scorer E5a; nhãn dự đoán khớp kết quả test cũ; SHA-256 checkpoint giữ nguyên.',
              '', '[API hmmlearn GMMHMM.decode](https://hmmlearn.readthedocs.io/en/stable/api.html#hmmlearn.hmm.GMMHMM.decode)', '']
    for i in items:lines += [f"## {i['file']}",f"![{i['file']}]({i['figure']})",'']
    (OUTPUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame([{k:i[k] for k in ['file','true_label','predicted_label','correct','alpha']} for i in items]).to_string(index=False))
    return metadata


if __name__=='__main__':
    run()
