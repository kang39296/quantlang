"""Paired Qwen four-bit format transfer and frozen B1 source models."""
import json
import platform
import resource
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from handover_artifacts import verified_bundles, sha256
from research_sprint import QWEN, read_pairs
from quantlang import ROOT
from quantlang.io import atomic_json, load_json
from quantlang.sprint import decision_features
from quantlang.sprint_forecast import forecast, score_draws, metric_rows
from quantlang.statistics import bootstrap_mean

OUT = ROOT / 'research/parallel_sprint/severity'
SOURCE = ROOT / 'research/parallel_sprint/source'
COV = ['language', 'subject']
FEATURES = {'P1': ['log_tokens'], 'P2': ['top_gap'], 'P3': ['entropy'],
            'P4': ['top_gap', 'entropy'], 'P5': ['top_gap', 'entropy', 'log_tokens']}


def predictor(numeric):
    transform = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore'), COV),
        ('numeric', StandardScaler(), numeric),
    ])
    return make_pipeline(transform, LogisticRegression(C=1, max_iter=1000))


def freeze_source(frame):
    SOURCE.mkdir(exist_ok=True)
    eligible = frame[frame.correct_fp16]
    models = {name: predictor(cols).fit(eligible[COV + cols], eligible.CW)
              for name, cols in FEATURES.items()}
    path = SOURCE / 'qwen_nf4_models.joblib'
    joblib.dump(models, path, compress=3)
    atomic_json(SOURCE/'manifest.json', dict(model_file=path.name, sha256=sha256(path),
                source_rows=len(eligible), events=int(eligible.CW.sum()), training_ids=eligible.sample_id.nunique(),
                predictors=FEATURES, source_input_manifest=sha256(ROOT/'results/handover/manifest.json'),
                code_sha256=sha256(Path(__file__)), sklearn=__import__('sklearn').__version__))


def main():
    start = datetime.now(timezone.utc)
    wall, cpu = time.monotonic(), time.process_time()
    OUT.mkdir(parents=True, exist_ok=True)
    bundles = {(e['model_directory'], e['precision']): t.to_pandas()
               for e,t in verified_bundles(ROOT) if e['model_directory'] == QWEN}
    frames = {q: decision_features(read_pairs(bundles,load_json(ROOT/'manifests/splits.json'),
              QWEN, 'main', q, 'original')).sort_values(['sample_id','language']).reset_index(drop=True)
              for q in ['nf4','fp4']}
    freeze_source(frames['nf4'])
    identity = ['sample_id','language','record_key_fp16','token_hash_fp16','correct_fp16']
    pd.testing.assert_frame_equal(frames['nf4'][identity],frames['fp4'][identity])
    cols = ['correct_quant','accuracy_drop_pp','centered_drift','CW','WC','jsd']
    stats = []
    per_id = {}
    for q,frame in frames.items():
        per_id[q] = frame.groupby('sample_id')[cols].mean()
    for label,values in [*per_id.items(),('fp4_minus_nf4',per_id['fp4']-per_id['nf4'])]:
        m,ci,_ = bootstrap_mean(values)
        stats += [dict(format=label,metric=c,estimate=m[i],ci_low=ci[0,i],ci_high=ci[1,i])
                  for i,c in enumerate(cols)]
    pd.DataFrame(stats).to_csv(OUT/'paired_formats.csv',index=False)
    keys = ['sample_id','language']
    eligible = frames['nf4'].correct_fp16
    joint = pd.DataFrame({q:f.loc[eligible,'CW'] for q,f in frames.items()}).value_counts().rename('count')
    joint.to_csv(OUT/'joint_failures.csv')
    fold = pd.read_csv(ROOT/'research/sprint_outputs/tables/question_folds.csv').set_index('sample_id').fold
    metrics, calibration = [], []
    for target,other in [('nf4','fp4'),('fp4','nf4')]:
        scored = {}
        for src in [target,other]:
            f = forecast(frames[src],frames[target],fold).set_index(keys).sort_index()
            scored[src] = f
        pd.testing.assert_series_equal(scored[target].CW,scored[other].CW)
        ids,ix = np.unique(f.index.get_level_values('sample_id'),return_inverse=True)
        rng = np.random.default_rng(42)
        w = np.vstack([np.ones(len(ids),int),*[np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))
                                                for _ in range(2000)]])
        draws = {}
        for src, s in scored.items():
            y,p = s.CW.to_numpy(),s.M2.to_numpy()
            draws[src] = score_draws(y,p,ix,w)
            cal = LogisticRegression(penalty=None,tol=1e-9).fit(logit(p)[:,None],y)
            calibration.append(dict(source=src,target=target,observed=y.mean(),predicted=p.mean(),
                                    intercept=cal.intercept_[0],slope=cal.coef_[0,0]))
        for label, d in [*draws.items(),('transfer_minus_within',draws[other]-draws[target])]:
            metrics.extend(metric_rows(d,source=label,target=target,rows=len(f),events=int(f.CW.sum())))
    pd.DataFrame(metrics).to_csv(OUT/'transfer.csv',index=False)
    pd.DataFrame(calibration).to_csv(OUT/'calibration.csv',index=False)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    atomic_json(OUT/'run.json',dict(start=start.isoformat(),end=datetime.now(timezone.utc).isoformat(),
                wall_s=time.monotonic()-wall,cpu_s=time.process_time()-cpu,
                peak_rss_bytes=rss if platform.system()=='Darwin' else 1024*rss,
                model_revision=frames['nf4'].model_revision.iloc[0],dataset_revision=frames['nf4'].dataset_revision.iloc[0]))
if __name__=='__main__':
    main()
