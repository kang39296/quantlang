import importlib.util
from pathlib import Path
import sys

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from parallel_external import paired_target


def blocks():
    rows = []
    for i in range(12):
        for lang in ('en','es','ko','zh','vi'):
            for bits in ('fp16','nf4'):
                rows.append(dict(sample_id=str(i), passage_group=str(i//2), language=lang,
                                 split='pilot' if i<2 else 'external', precision=bits,
                                 answer='A',prediction='A',correct=True,input_tokens=42,
                                 prompt_hash=f'{i}-{lang}',score_a=3.,score_b=2.,score_c=1.,score_d=0.))
    return pd.DataFrame(rows)


def test_external_groups_withhold_pilot_and_all_translations():
    result = paired_target(blocks())
    assert set(result.sample_id) == set(map(str,range(2,12)))
    assert result.groupby('passage_group').fold.nunique().eq(1).all()
    assert result.top_gap.eq(1).all()
    assert result.CW.sum()==0


@pytest.mark.parametrize('problem',['pilot','missing','wrong_prediction','wrong_pair'])
def test_external_rejects_incomplete_or_misaligned_data(problem):
    f = blocks()
    if problem=='pilot':
        f.loc[f.sample_id.eq('1'),'split']='external'
    elif problem=='missing':
        f=f.iloc[:-1]
    elif problem=='wrong_prediction':
        f.loc[f.index[-1],'prediction']='D'
    else:
        f.loc[f.index[-1],'prompt_hash']='other'
    with pytest.raises(ValueError):
        paired_target(f)
