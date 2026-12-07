"""B1 readout from measured score files with disjoint passage folds."""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax, xlogy, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from parallel_format import COV, FEATURES, SOURCE, predictor
from quantlang import ROOT
from quantlang.io import atomic_json, load_json
from quantlang.sprint_forecast import score_draws, metric_rows
from handover_artifacts import sha256

OUT = ROOT / 'research/parallel_sprint/external'
KEY = ['sample_id', 'language']
SCORES = ['score_a','score_b','score_c','score_d']


def paired_target(raw):
    if raw.groupby('passage_group').split.nunique().max() != 1:
        raise ValueError('Pilot and external evaluation share a passage')
    raw = raw[raw.split.eq('external')]
    if set(raw.language) != {'en','ko','zh','es','vi'}:
        raise ValueError('Incomplete language set')
    if raw[KEY + ['precision']].duplicated().any():
        raise ValueError('Duplicate target scores')
    if set(raw.precision) != {'fp16','nf4'} or not raw.groupby('sample_id').size().eq(10).all():
        raise ValueError('Incomplete five-language precision block')
    if not raw.groupby('sample_id').passage_group.nunique().eq(1).all():
        raise ValueError('Translated questions have different passage identities')
    for col in ['answer','passage_group','prompt_hash','input_tokens']:
        if not raw.groupby(KEY)[col].nunique().eq(1).all():
            raise ValueError(f'Precision pairing disagrees on {col}')
    labels = np.asarray(list('ABCD'))
    z = raw[SCORES].to_numpy(dtype=float)
    if not np.isfinite(z).all() or not np.array_equal(labels[z.argmax(1)],raw.prediction):
        raise ValueError('Invalid candidate scores or recorded decision')
    if not np.array_equal(raw.correct,raw.answer.eq(raw.prediction)):
        raise ValueError('Invalid recorded correctness')
    fp = raw[raw.precision.eq('fp16')].sort_values(KEY).reset_index(drop=True)
    quant = raw[raw.precision.eq('nf4')].sort_values(KEY).reset_index(drop=True)
    z = fp[SCORES].to_numpy()
    sorted_z = np.sort(z,axis=1)
    prob = softmax(z,axis=1)
    fp['top_gap'] = sorted_z[:,-1]-sorted_z[:,-2]
    fp['log_tokens'] = np.log(fp.input_tokens)
    fp['entropy'] = -xlogy(prob,prob).sum(1)
    fp['CW'] = (fp.correct & ~quant.correct).astype(int)
    fp['subject'] = 'reading comprehension'
    fp['fold'] = -1
    for i,(_,idx) in enumerate(GroupKFold(5).split(fp,groups=fp.passage_group)):
        fp.loc[idx,'fold'] = i
    return fp


def calibrated(train_p, train_y, eval_p):
    if train_y.nunique() < 2:
        return np.repeat((train_y.sum()+.5)/(len(train_y)+1),len(eval_p))
    def logits(p):
        return logit(np.clip(np.asarray(p),1e-12,1-1e-12)).reshape(-1,1)
    return LogisticRegression(C=100).fit(logits(train_p),train_y).predict_proba(logits(eval_p))[:,1]


def evaluate(frame, out):
    manifest = load_json(SOURCE/'manifest.json')
    path = SOURCE / manifest['model_file']
    if sha256(path) != manifest['sha256']:
        raise ValueError('Source model hash mismatch')
    source = joblib.load(path)
    scored = frame[KEY+['passage_group','correct','CW','fold']].copy()
    scored['negative_gap'] = -frame.top_gap
    for name,cols in FEATURES.items():
        z = source[name].predict_proba(frame[COV+cols])[:,1]
        scored['source_'+name] = z
        for fold,test in frame.groupby('fold'):
            train = frame[frame.fold.ne(fold) & frame.correct]
            if train.CW.nunique() < 2:
                raise ValueError('Insufficient target training classes')
            scored.loc[test.index,'cal_'+name] = calibrated(z[train.index],train.CW,z[test.index])
            fit = predictor(cols).fit(train[COV+cols],train.CW)
            scored.loc[test.index,'target_'+name] = fit.predict_proba(test[COV+cols])[:,1]
    scored.to_csv(out/'predictions.csv',index=False)
    eligible = scored[scored.correct]
    names = [c for c in scored if c.startswith(('source_','cal_','target_'))]
    groups,idx = np.unique(eligible.passage_group,return_inverse=True)
    rng = np.random.default_rng(42)
    weights = np.vstack([np.ones(len(groups),int),*[np.bincount(rng.integers(len(groups),size=len(groups)),
                minlength=len(groups)) for _ in range(2000)]])
    y = eligible.CW.to_numpy()
    rows,binrows,draws,discovery = [],[],{},[]
    meta = dict(n=len(y),events=int(y.sum()),passages=len(groups),ids=eligible.sample_id.nunique())
    for name in names+['negative_gap']:
        p = eligible[name].to_numpy()
        metric_p = p if name != 'negative_gap' else pd.Series(p).rank(pct=True).to_numpy()
        draws[name] = score_draws(y,metric_p,idx,weights)
        records = metric_rows(draws[name],predictor=name,**meta)
        if name == 'negative_gap':
            records = records[:2]
        else:
            fit = LogisticRegression(penalty=None).fit(logit(np.clip(p,1e-12,1-1e-12))[:,None],y)
            cells = np.minimum((p*10).astype(int),9)
            ece = 0.
            for cell in range(10):
                mask = cells==cell
                if mask.any():
                    ece += mask.mean()*abs(y[mask].mean()-p[mask].mean())
                    binrows.append(dict(predictor=name,bin=cell,n=mask.sum(),observed=y[mask].mean(),predicted=p[mask].mean()))
            for metric,value in [('ECE',ece),('intercept',fit.intercept_[0]),('slope',fit.coef_[0,0])]:
                records.append(dict(predictor=name,metric=metric,estimate=value,**meta))
        rows += records
        pools = [('conditional',eligible)]
        if name.startswith('source_') or name == 'negative_gap':
            pools.append(('gold_blind',scored))
        for label,pool in pools:
            for budget in [.05,.1,.2,.3,.5]:
                chunks = [x.sort_values([name,*KEY],ascending=[False,True,True]).head(int(budget*len(x)))
                          for _,x in pool.groupby('fold')]
                selected = pd.concat(chunks)
                found = selected.CW.sum()
                discovery.append(dict(predictor=name,population=label,budget=budget,selected=len(selected),
                    found=found,recall=found/pool.CW.sum(),precision=found/len(selected),lift=selected.CW.mean()/pool.CW.mean()))
    for prefix in ['source','cal','target']:
        for a,b in [('P4','P1'),('P4','P2'),('P5','P4')]:
            rows += metric_rows(draws[prefix+'_'+a]-draws[prefix+'_'+b],predictor=f'{prefix}_{a}-{b}',**meta)
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(binrows).to_csv(out/'reliability.csv',index=False)
    pd.DataFrame(discovery).to_csv(out/'discovery.csv',index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=OUT)
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    data = []
    for file in args.files:
        if file.suffix=='.parquet':
            data.append(pd.read_parquet(file))
        elif file.suffix=='.jsonl':
            data.append(pd.read_json(file,lines=True))
        else:
            data.append(pd.read_csv(file))
    evaluate(paired_target(pd.concat(data,ignore_index=True)),args.output)
    atomic_json(args.output/'inputs.json',{p.name:sha256(p) for p in args.files})

if __name__=='__main__':
    main()
