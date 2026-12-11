"""Descriptive attribution of the Bài 4 holdout gap; no model selection."""

from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from eda_test_features import BAI4, ROOT, OUT, CACHE, prepare, write_json

COMPARISON = BAI4 / 'outputs/test_kien_2026-12-11'
MODELS = {'E5a': BAI4 / 'nhi/outputs/si_v14_vtln/test', 'V10': COMPARISON / 'V10',
          'V12 Inductive': COMPARISON / 'V12_Inductive', 'V12 Batch': COMPARISON / 'V12_Batch'}


def save_table(name, frame):
    frame.to_csv(OUT / f'{name}.csv', index=False, encoding='utf-8-sig')


def embedding(x):
    n = len(x)
    return np.r_[np.concatenate([x[n*k//3:max(n*(k+1)//3,n*k//3+1),1:13].mean(0) for k in range(3)]), np.log(n)]


def build_analysis():
    records, df = prepare()
    n = len(df)
    assert n == 1300 and df.groupby(['split','speaker']).size().eq(52).all()
    expected = {(s,w) for s in 'ABCDEFGHIJKLMNOPQRST' for w in range(1,53)}
    assert set(map(tuple, df.loc[df.split=='train',['speaker','word_id']].to_numpy())) == expected
    assert set(map(tuple, df.loc[df.split=='test',['speaker','word_id']].to_numpy())) == {(s,w) for s in 'UVXYZ' for w in range(1,53)}
    train = df.split.eq('train').to_numpy()
    test = ~train
    speaker_pitch = df.groupby('speaker').f0_median_hz.median()
    df['speaker_f0_hz'] = df.speaker.map(speaker_pitch)
    df['f0_group'] = np.where(df.speaker_f0_hz > 165, 'high', 'low')
    med_duration = df[train].groupby('word_id').prod_speech_s.median()
    df['duration_vs_train_word'] = df.prod_speech_s / df.word_id.map(med_duration)
    states = json.loads((BAI4 / 'kien/outputs/v10/deployment.json').read_text())['states_by_word']
    df['v10_states'] = df.word_id.map({int(k):v for k,v in states.items()})
    df['frames_per_state'] = df.prod_frames / df.v10_states
    train_frames = df[train].groupby('word_id').prod_frames.agg(['min','median'])
    df['below_train_word_min_frames'] = df.prod_frames < df.word_id.map(train_frames['min'])

    # Stable out-of-fold records are used as validation references, not in-sample train scores.
    cv_v10 = pd.read_csv(BAI4 / 'kien/outputs/v10/validation_predictions.csv')
    cv_e5a = pd.read_csv(BAI4 / 'nhi/outputs/si_v14_vtln/final_old/oof.csv')
    cv_e5a = cv_e5a[cv_e5a.stage.eq('Cấu hình cuối')].copy()
    for short, cv in [('v10',cv_v10), ('e5a',cv_e5a)]:
        mapping = cv.set_index('file')
        assert len(mapping) == 1040
        df.loc[train, f'{short}_pred'] = df.loc[train,'file'].map(mapping.predicted_id)
        df.loc[train, f'{short}_ok'] = (df.loc[train, f'{short}_pred'] == df.loc[train,'word_id']).astype(float)
    for model, directory in MODELS.items():
        detail = pd.read_csv(directory / 'test_details.csv').set_index('file')
        short = {'E5a':'e5a','V10':'v10','V12 Inductive':'v12ind','V12 Batch':'v12batch'}[model]
        df.loc[test, f'{short}_pred'] = df.loc[test,'file'].map(detail.predicted_id)
        df.loc[test, f'{short}_ok'] = df.loc[test,'file'].map(detail.correct)

    # All fitted scalers/PCA and word prototypes below see train only.
    raw_means = np.stack([r['raw'][:,:13].mean(0) for r in records])
    weighted_means = np.stack([r['weighted'][:,:13].mean(0) for r in records])
    embeddings = np.stack([embedding(r['weighted']) for r in records])
    embed_scaler = StandardScaler().fit(embeddings[train])
    z = embed_scaler.transform(embeddings)
    prototypes = np.stack([z[train & df.word_id.eq(w).to_numpy()].mean(0) for w in range(1,53)])
    distance = cdist(z, prototypes) / np.sqrt(z.shape[1])
    self_distance = distance[np.arange(n), df.word_id.to_numpy()-1]
    # LOO prototypes avoid giving train an artificial advantage from including itself.
    for i in np.flatnonzero(train):
        w = int(df.word_id.iloc[i])-1
        loo = (20*prototypes[w] - z[i]) / 19
        self_distance[i] = np.linalg.norm(z[i]-loo)/np.sqrt(z.shape[1])
    df['same_word_train_distance'] = self_distance
    df['embedding_nearest_word'] = distance.argmin(1)+1
    q95 = float(np.quantile(self_distance[train],.95))
    df['above_train_distance_p95'] = self_distance > q95

    people = df.groupby(['split','speaker'],sort=True).agg(
        n=('file','size'), f0_hz=('f0_median_hz','median'), rms_dbfs=('rms_dbfs','median'),
        snr_proxy_db=('snr_proxy_db','median'), outside_contrast_db=('speech_outside_contrast_db','median'),
        prod_speech_s=('prod_speech_s','median'), duration_ratio=('duration_vs_train_word','median'),
        vad_iou=('prod_diag_iou','median'), k70=('k70','median'),
        distance=('same_word_train_distance','median'), outlier_pct=('above_train_distance_p95',lambda x:100*x.mean()),
        v10_acc=('v10_ok',lambda x:100*x.mean()), e5a_acc=('e5a_ok',lambda x:100*x.mean()),
        v12ind_acc=('v12ind_ok',lambda x:100*x.mean()), v12batch_acc=('v12batch_ok',lambda x:100*x.mean())).reset_index()
    people['f0_group'] = np.where(people.f0_hz>165,'high','low')
    sm = np.stack([raw_means[df.speaker.eq(s)].mean(0) for s in people.speaker])
    sp_train = people.split.eq('train').to_numpy()
    sp_scaler = StandardScaler().fit(sm[sp_train,1:13])
    speaker_z = sp_scaler.transform(sm[:,1:13])
    pca = PCA(2).fit(speaker_z[sp_train])
    speaker_pc = pca.transform(speaker_z)
    distances = cdist(speaker_z, speaker_z[sp_train])/np.sqrt(12)
    train_indices = np.flatnonzero(sp_train)
    for j,i in enumerate(train_indices):
        distances[i,j] = np.inf
    nearest = distances.argmin(1)
    people['nearest_train_speaker'] = people.loc[sp_train,'speaker'].to_numpy()[nearest]
    people['nearest_train_speaker_distance'] = distances[np.arange(len(people)),nearest]
    people['pc1'], people['pc2'] = speaker_pc[:,0],speaker_pc[:,1]
    save_table('speaker_summary',people)

    shifts = []
    all_train = np.concatenate([r['weighted'] for r in records[:1040]])
    all_test = np.concatenate([r['weighted'] for r in records[1040:]])
    for j in range(39):
        scale = float(all_train[:,j].std())
        shifts.append({'coefficient': ('C' if j<13 else 'D' if j<26 else 'DD')+str(j%13),
                       'smd': float((all_test[:,j].mean()-all_train[:,j].mean())/scale),
                       'wasserstein_train_sd': float(wasserstein_distance(all_train[:,j]/scale,all_test[:,j]/scale))})
    save_table('mfcc_shift',pd.DataFrame(shifts))

    rank_tables, score_data = [], {}
    for model in MODELS:
        source = OUT / 'diagnostics/e5a_scores.npz' if model=='E5a' else MODELS[model]/'scores.npz'
        with np.load(source) as saved:
            files, scores = saved['files'].astype(str),saved['scores']
        test_df = df[test].set_index('file').loc[files]
        gold = test_df.word_id.to_numpy(dtype=int)
        order = np.argsort(-scores,axis=1,kind='stable')
        inv = np.argsort(order,axis=1)
        ranks = inv[np.arange(260),gold-1]+1
        margin = np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
        if model!='E5a':
            margin /= test_df.prod_frames.to_numpy()
        table = pd.DataFrame({'model':model,'file':files,'true_rank':ranks,'margin_per_frame':margin})
        rank_tables.append(table)
        score_data[model] = scores
    rank_df = pd.concat(rank_tables,ignore_index=True)
    save_table('test_ranks_margins',rank_df)
    for model,short in [('E5a','e5a'),('V10','v10')]:
        table = rank_df[rank_df.model.eq(model)].set_index('file')
        df.loc[test,f'{short}_rank'] = df.loc[test,'file'].map(table.true_rank)
        df.loc[test,f'{short}_margin'] = df.loc[test,'file'].map(table.margin_per_frame)
    save_table('files_with_errors',df)

    composition = []
    for model,short in [('V10','v10'),('E5a fixed','e5a')]:
        group_stats = df.groupby(['split','f0_group'])[f'{short}_ok'].mean()
        proportions = df[test].f0_group.value_counts(normalize=True)
        cv = float(df[train][f'{short}_ok'].mean())
        observed = float(df[test][f'{short}_ok'].mean())
        reweighted = float(sum(proportions[g]*group_stats.loc['train',g] for g in proportions.index))
        composition.append({'model':model,'cv_pct':100*cv,'test_pct':100*observed,
                            'test_mix_expected_pct':100*reweighted,'total_gap_pp':100*(cv-observed),
                            'composition_contribution_pp':100*(cv-reweighted),
                            'within_group_residual_pp':100*(reweighted-observed),
                            'cv_high_pct':100*group_stats.loc['train','high'],'test_high_pct':100*group_stats.loc['test','high'],
                            'cv_low_pct':100*group_stats.loc['train','low'],'test_low_pct':100*group_stats.loc['test','low']})
    save_table('f0_standardization',pd.DataFrame(composition))

    bins = []
    for metric in ('rms_dbfs','snr_proxy_db','duration_vs_train_word','prod_diag_iou','same_word_train_distance'):
        edges = np.r_[-np.inf,df[train][metric].quantile([.25,.5,.75]).to_numpy(),np.inf]
        group = pd.cut(df.loc[test,metric],edges,labels=['Q1','Q2','Q3','Q4'],include_lowest=True)
        for q in ['Q1','Q2','Q3','Q4']:
            selected = df[test].loc[group.eq(q)]
            if not len(selected):
                continue
            bins.append({'metric':metric,'train_quantile':q,'n':len(selected),'v10_accuracy_pct':100*selected.v10_ok.mean(),
                         'e5a_accuracy_pct':100*selected.e5a_ok.mean(),'median_value':selected[metric].median()})
    save_table('error_by_train_quantile',pd.DataFrame(bins))

    lex = {}
    from word_lexicon import LEX_TXT
    for line in LEX_TXT.strip().splitlines():
        word,*phon = line.split('|');lex[int(word)] = phon
    confusions = []
    for model,directory in MODELS.items():
        detail = pd.read_csv(directory/'test_details.csv')
        for (truth,predicted),g in detail[detail.correct.eq(0)].groupby(['true_id','predicted_id']):
            a,b = lex[int(truth)],lex[int(predicted)]
            confusions.append({'model':model,'true_id':int(truth),'predicted_id':int(predicted),
                               'true_label':g.true_label.iloc[0],'predicted_label':g.predicted_label.iloc[0],
                               'count':len(g),'same_nucleus':a[2]==b[2],'same_rhyme':a[1:4]==b[1:4],
                               'one_phonological_field_diff':sum(x!=y for x,y in zip(a,b))==1})
    confusions = pd.DataFrame(confusions).sort_values(['model','count'],ascending=[True,False])
    save_table('confusion_phonology',confusions)
    words = []
    for w in range(1,53):
        tr,te = df[train & df.word_id.eq(w)],df[test & df.word_id.eq(w)]
        words.append({'word_id':w,'word':te.word.iloc[0],'train_speech_s':tr.prod_speech_s.median(),
                      'test_speech_s':te.prod_speech_s.median(),'duration_ratio':te.duration_vs_train_word.median(),
                      'train_k70':tr.k70.median(),'test_k70':te.k70.median(),
                      'v10_cv_pct':100*tr.v10_ok.mean(),'v10_test_pct':100*te.v10_ok.mean(),
                      'e5a_cv_pct':100*tr.e5a_ok.mean(),'e5a_test_pct':100*te.e5a_ok.mean(),
                      'v12ind_pct':100*te.v12ind_ok.mean(),'v12batch_pct':100*te.v12batch_ok.mean()})
    save_table('word_summary',pd.DataFrame(words))

    correlations = []
    for scope,part in [('all25',people),('train20',people[sp_train]),('test5',people[~sp_train])]:
        for metric in ('f0_hz','rms_dbfs','snr_proxy_db','prod_speech_s','distance'):
            correlations.append({'scope':scope,'metric':metric,'n_speakers':len(part),
                                 'spearman_v10_acc':float(spearmanr(part[metric],part.v10_acc).statistic)})
    save_table('speaker_correlations',pd.DataFrame(correlations))

    ci_rows = []
    rng = np.random.default_rng(42)
    for model,short in [('V10','v10'),('E5a fixed','e5a')]:
        tr = df[train].groupby('speaker')[f'{short}_ok'].mean().to_numpy()
        te = df[test].groupby('speaker')[f'{short}_ok'].mean().to_numpy()
        bt = rng.choice(tr,size=(10000,len(tr)),replace=True).mean(1)
        be = rng.choice(te,size=(10000,len(te)),replace=True).mean(1)
        lo,hi = np.quantile(100*(bt-be),[.025,.975])
        ci_rows.append({'model':model,'gap_pp':100*(tr.mean()-te.mean()),'speaker_bootstrap_lo_pp':float(lo),
                        'speaker_bootstrap_hi_pp':float(hi),'iterations':10000})
    save_table('speaker_bootstrap_gap',pd.DataFrame(ci_rows))

    pcm_train = set(df[train].pcm_sha256)
    pcm_test = set(df[test].pcm_sha256)
    feature_stats = ['duration_s','rms_dbfs','peak_dbfs','snr_proxy_db','speech_outside_contrast_db',
                     'prod_speech_s','prod_frames','prod_diag_iou','duration_vs_train_word','k70','same_word_train_distance']
    split_stats = {split:{metric:float(part[metric].median()) for metric in feature_stats}
                   for split,part in df.groupby('split')}
    for split,part in df.groupby('split'):
        split_stats[split].update(n_files=len(part),n_speakers=part.speaker.nunique(),
            clipped_files=int(part.clipped_samples.gt(0).sum()),fallback_files=int(part.vad_fallback.sum()),
            high_f0_speakers=int((people[people.split.eq(split)].f0_hz>165).sum()),
            low_f0_speakers=int((people[people.split.eq(split)].f0_hz<=165).sum()),
            below_train_min_frames=int(part.below_train_word_min_frames.sum()),
            frames_less_than_states=int((part.prod_frames<part.v10_states).sum()),
            feature_outliers_p95=int(part.above_train_distance_p95.sum()))
    summary = {'inventory':{'train_files':1040,'test_files':260,'words':52,'train_speakers':20,'test_speakers':5,
                           'same_format':bool(df[['native_sr','channels','subtype']].drop_duplicates().shape[0]==1),
                           'cross_split_pcm_duplicates':len(pcm_train&pcm_test),
                           'cross_split_file_duplicates':len(set(df[train].sha256)&set(df[test].sha256)),
                           'test_duplicate_pcm_files':int(df[test].pcm_sha256.duplicated().sum())},
               'split_statistics':split_stats,'composition':composition,'speaker_bootstrap':ci_rows,
               'speaker_pca_explained':pca.explained_variance_ratio_.tolist(),
               'train_embedding_distance_p95':q95,
               'limits':['SNR is a P99-P10 frame-energy contrast proxy, not clean-reference SNR.',
                         'Production and diagnostic VAD spans are automatic; neither is manual ground truth.',
                         'F0 groups use the pre-existing 165 Hz threshold; they are not gender labels.',
                         'Only five test speakers; within-speaker WAV are not independent population samples.',
                         'Correlations and feature shift do not identify device, accent, or a unique causal factor.',
                         'Fixed diagnostic contrasts do not replace the preselected official model.']}
    write_json(OUT/'analysis_summary.json',summary)
    state={'records':records,'df':df,'people':people,'raw_means':raw_means,'weighted_means':weighted_means,
           'embeddings':z,'speaker_z':speaker_z,'speaker_pc':speaker_pc,'mfcc_shift':pd.DataFrame(shifts),
           'ranks':rank_df,'scores':score_data,'confusions':confusions,'word_summary':pd.DataFrame(words),
           'bins':pd.DataFrame(bins),'summary':summary}
    joblib.dump(state,CACHE/'analysis.joblib',compress=3)
    print(people.to_string(index=False),flush=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return state


if __name__=='__main__':
    build_analysis()
