"""Apply human-approved source corrections only inside the paraphrase substudy."""
import hashlib
from pathlib import Path

import pandas as pd

from . import ROOT
from .io import digest, load_json

FIELDS=['question','option_a','option_b','option_c','option_d']


def correction_receipt(root=ROOT):
    path=Path(root)/'manifests/paraphrase-source-corrections.json'
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def effective_sources(root=ROOT):
    root=Path(root)
    frame=pd.read_parquet(root/'data/aligned.parquet').reset_index(drop=True)
    path=root/'manifests/paraphrase-source-corrections.json'
    if not path.exists():
        return frame
    corrections=load_json(path)
    if (corrections.get('format')!='quantlang-paraphrase-source-corrections-v1'
            or corrections.get('human_validated') is not True or corrections.get('review_type')!='human'):
        raise ValueError('Explicit human approval required for paraphrase source corrections')
    selected=set(load_json(root/'manifests/splits.json')['paraphrase'])
    index={(row['sample_id'],row['language']):i for i,row in enumerate(frame.to_dict('records'))}
    seen=set()
    frame['source_correction_hash']=''
    for item in corrections['corrections']:
        key=(item['sample_id'],item['language'])
        if key in seen or key not in index or key[0] not in selected or key[1] not in ['en','ko']:
            raise ValueError('Source correction outside the frozen paired selection or duplicated')
        seen.add(key)
        if not str(item.get('reviewer','')).strip() or item.get('human_approved') is not True:
            raise ValueError('Named human source-correction approval required')
        pos=index[key];original=frame.iloc[pos]
        if (set(item['before'])!=set(FIELDS) or set(item['after'])!=set(FIELDS)
                or any(original[f]!=item['before'][f] for f in FIELDS)
                or original['answer']!=item['gold_answer']
                or original['dataset_revision']!=corrections['base_dataset_revision']):
            raise ValueError('Paraphrase correction does not match the pinned canonical source')
        if any(not isinstance(item['after'][f],str) or not item['after'][f].strip() for f in FIELDS):
            raise ValueError('Empty corrected source field')
        for field in FIELDS:
            frame.at[pos,field]=item['after'][field]
        frame.at[pos,'source_correction_hash']=digest({'sample_id':key[0],'language':key[1],'after':item['after']})
    return frame
