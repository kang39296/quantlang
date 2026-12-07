"""Build publication tables for the parallel sprint with reproducible selection of rows."""
from pathlib import Path

import numpy as np
import pandas as pd

from quantlang import ROOT

BASE=ROOT/'research/parallel_sprint'


def show(section, frame, columns):
    return '## '+section+'\n\n'+frame[columns].to_markdown(index=False,floatfmt='.4f')+'\n\n'


def main():
    d=BASE/'forecast'
    ab=pd.read_csv(d/'A1_contrasts.csv')
    cols=['source','target','method','metric','estimate','ci_low','ci_high']
    txt = '# Parallel-sprint numerical results\n\nIntervals are marginal, conditional on the fitted forecasts and held-out selections. AUROC and AP increase with better discrimination. Lower Brier and log loss indicate better probability forecasts. Each failure is one translated prompt whose FP16 answer was correct and whose quantized answer was wrong.\n\n'
    txt+=show('A1 · Incremental confidence information',ab.query("language=='pooled' and method in ['P4 minus P2','P5 minus P4','P4 minus rank'] and metric in ['AUROC','log_loss']"),cols)
    txt+='P2 uses the FP16 margin with language and subject. P4 adds entropy, and P5 adds length. Rank orders by negative margin alone. [All absolute scores](forecast/A1_metrics.csv) · [All paired contrasts](forecast/A1_contrasts.csv)\n\n'
    a3=pd.read_csv(d/'A3_contrasts.csv')
    txt+=show('A3 · Unseen language and question IDs',a3.query("method=='aware_P4 minus aware_P1' and metric=='AUROC'"),['target','language','n_rows','events','estimate','ci_low','ci_high'])
    txt+='Language-aware fits encode the unseen language as an unknown category. Each evaluation also holds out all test passage translations for that question ID. [Absolute results](forecast/A3_metrics.csv) · [Language-aware and language-independent contrasts](forecast/A3_contrasts.csv)\n\n'
    cal=pd.read_csv(d/'A4_metrics.csv')
    cross=cal.query("source!=target and language=='pooled'").pivot(index=['source','target','method'],columns='metric',values='estimate').reset_index()
    txt+=show('A4 · Transfer risk calibration',cross,['source','target','method','log_loss','Brier','ECE','cal_intercept','cal_slope'])
    txt+='Raw and source Platt use zero target labels. Small-target, target, language and pooled calibration require separately held-out target labels. [Reliability bins](forecast/A4_reliability.csv) · [Paired intervals](forecast/A4_contrasts.csv)\n\n'
    p=pd.read_csv(BASE/'policy/policy_results.csv')
    txt+=show('A2 · Failure discovery at 20% review capacity',p.query("task=='audit_all' and language=='all' and budget==20"),['comparison','policy','N','events','selected','found','recall','precision','lift','worst_recall'])
    txt+='Selections rank all prompts using FP16 information. FP16 correctness is checked after selection. Label-filtered audit results and all five budgets are available in the [policy table](policy/policy_results.csv).\n\n'
    txt+=show('A5–A6 · Precision fallback on all inputs at 20% capacity',p.query("task=='routing' and language=='all' and budget==20"),['comparison','policy','found','harmed','accuracy_pct','net_pp','net_pp_low','net_pp_high','gap_recovery_pct','worst_accuracy_pct','disparity_pp'])
    txt+='Net percentage points count both beneficial and harmful replacements. Oracle uses both precision outcomes. Gap recovery uses the signed observed overall accuracy gap and may exceed 100%. [All budgets and language outcomes](policy/policy_results.csv) · [Policy contrasts](policy/policy_contrasts.csv)\n\n'
    form=pd.read_csv(BASE/'severity/paired_formats.csv')
    txt+=show('B2 · Matched four-bit formats',form,['format','metric','estimate','ci_low','ci_high'])
    transfer=pd.read_csv(BASE/'severity/transfer.csv')
    txt+=show('B2 · Transfer across NF4 and FP4',transfer.query("metric in ['AUROC','log_loss']"),['source','target','rows','events','metric','estimate','ci_low','ci_high'])
    txt+='[Calibration](severity/calibration.csv) · [Joint failures](severity/joint_failures.csv). FP16 was correct for 5,421 original Qwen prompts. 503 failed in both formats, 368 only in NF4, and 1,238 only in FP4.\n\n'
    ext=BASE/'external/metrics.csv'
    if ext.exists():
        b=pd.read_csv(ext)
        txt+=show('B1 · Independent Belebele validation',b.query("metric in ['AUROC','log_loss']"),['predictor','metric','n','events','estimate','ci_low','ci_high'])
        txt+='Source uses frozen Qwen2.5 coefficients. Cal fits a Platt map on held-out target passages. Target retrains the model on separate passages. [Failure discovery](external/discovery.csv) · [Reliability](external/reliability.csv) · [Predictions](external/predictions.csv)\n\n'
    txt+='The planned GPU experiments in the [A5000 protocol](gpu/PROTOCOL.md) have no reported results. The later independent test is in the [cross-lingual extension](../FINAL_EXTENSION_RESULTS.md).\n'
    (BASE/'FINAL_RESULTS.md').write_text(txt)


if __name__=='__main__':
    main()
