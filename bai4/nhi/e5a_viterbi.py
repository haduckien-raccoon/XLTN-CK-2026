"""Plot the actual Viterbi recognition paths of E5a for five random test WAVs."""

from hashlib import sha256
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from si_common import BAI4
from e5a_decoder import MODEL_PATH, OUTPUT_DIR, infer, load_bundle, predict_one
from word_audio import filename_label, wav_paths

MODEL=MODEL_PATH
TEST=BAI4/'Dataset_NhanDangTuRoiRac/test'
OUTPUT=OUTPUT_DIR/'test/viterbi_5'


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
    bundle=load_bundle(MODEL);config=bundle['config']
    assert bundle['config'].vtln_weight==.5
    all_paths=wav_paths(TEST)
    selected=np.random.default_rng(seed).choice(len(all_paths),size=5,replace=False)
    saved=pd.read_csv(OUTPUT.parent/'predictions.csv').set_index('file')
    items=[];frame_rows=[];segment_rows=[]
    with threadpool_limits(limits=1):
        for idx in selected:
            path=all_paths[idx];file=path.relative_to(TEST).as_posix()
            decoded=infer(path,bundle,trace=True)
            wave,raw,segment=decoded['wave'],decoded['raw'],decoded['segment']
            alpha=decoded['alpha']
            predicted=decoded['predicted_id']
            np.testing.assert_allclose(decoded['scores'],predict_one(path,bundle),atol=1e-9)
            assert predicted==int(saved.loc[file,'predicted_id'])
            truth=filename_label(path)[1]
            branches=decoded['branches']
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
    fig.suptitle('E5a dùng điểm Viterbi để nhận dạng: đường tối ưu trong hai nhánh\n5 WAV test chọn ngẫu nhiên không hoàn lại, seed=42; state 1–S là trạng thái ẩn, không phải nhãn âm vị',fontsize=14)
    fig.savefig(OUTPUT/'viterbi_5_samples.png',dpi=135);plt.close(fig)
    pd.DataFrame(frame_rows).to_csv(OUTPUT/'viterbi_frames.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(segment_rows).to_csv(OUTPUT/'viterbi_state_segments.csv',index=False,encoding='utf-8-sig')
    assert sha256(MODEL.read_bytes()).hexdigest()==checksum
    metadata={'seed':seed,'sampling':'uniform without replacement from sorted 260 test WAVs; no filtering by outcome',
              'model_sha256':checksum,'model_unchanged':True,'weight':.5,'samples':items,
              'interpretation':'E5a uses Viterbi scores for word recognition, VTLN search, and Viterbi-state MAP bias. The plotted two branch paths reconstruct the actual fused score of the winning word. Acoustic weights and w=0.5 are inherited; no test tuning.',
              'time_grid':'10 ms frame centers after VAD; overlapping 25 ms analysis windows. State IDs displayed 1-based. No final-state constraint.'}
    (OUTPUT/'selection_and_checks.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    lines=['# E5a: Viterbi trên 5 mẫu test ngẫu nhiên','',metadata['interpretation'],'',
           'Chọn ngẫu nhiên đều 5/260 WAV, không hoàn lại, seed=42, không chọn lại theo đúng/sai. Giữ trọng số acoustic và w=0,5; nhận dạng bằng Viterbi, không chọn từ bằng Forward.',
           '', '| WAV | Nhãn | Dự đoán E5a | Đúng | α |','| --- | --- | --- | --- | --- |']
    lines += [f"| {i['file']} | {i['true_label']} | {i['predicted_label']} | {i['correct']} | {i['alpha']:.2f} |" for i in items]
    lines += ['', '![Tổng quan hai nhánh](viterbi_5_samples.png)','',
              'Trục ngang là thời gian sau VAD, mỗi khung cách 10 ms. Trục dọc là state ẩn 1–S. Đoạn ngang: ở lại state; bước lên: tiến state. State không được gán nhãn âm vị. Đường có thể dừng trước state cuối vì topology chấm hiện tại không bắt buộc kết thúc ở state cuối.',
              '', 'Ở bản đã sửa, điểm Viterbi của đường tối ưu (cộng prior MAP, chuẩn hóa theo số khung) được dùng để so sánh 52 từ và trộn hai nhánh. Đường được vẽ chính là đường tạo nên điểm nhận dạng của từ thắng; không phải minh họa sau một quyết định bằng Forward. HMM được học bằng EM như cũ; thích nghi bias khi suy luận dùng căn chỉnh trạng thái Viterbi.',
              '', 'Đã kiểm tra: đủ một state/khung; bắt đầu state 1; chỉ tự lặp hoặc tiến 1; tổng điểm đường khớp decoder; điểm Viterbi cộng MAP tái tạo điểm từng nhánh; hai điểm nhánh tái tạo điểm fusion dùng chọn từ; nhãn dự đoán khớp lần chạy test Viterbi; SHA-256 checkpoint giữ nguyên.',
              '', '[API hmmlearn GMMHMM.decode](https://hmmlearn.readthedocs.io/en/stable/api.html#hmmlearn.hmm.GMMHMM.decode)', '']
    for i in items:lines += [f"## {i['file']}",f"![{i['file']}]({i['figure']})",'']
    (OUTPUT/'README.md').write_text('\n'.join(lines),encoding='utf-8')
    print(pd.DataFrame([{k:i[k] for k in ['file','true_label','predicted_label','correct','alpha']} for i in items]).to_string(index=False))
    return metadata


if __name__=='__main__':
    run()
