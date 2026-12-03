import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from preprocessing import clean, transformer, FEATURES, DATA

def test_dataset():
    d=clean(pd.read_csv(DATA)); assert len(d)>0; assert d.title.notna().all(); assert d.loc[d.type=='Movie','seasons'].eq(0).all()
def test_transform():
    d=clean(pd.read_csv(DATA)); t=transformer(); x=t.fit_transform(d[FEATURES]); assert x.shape[0]==len(d); assert x.shape[1]>5
