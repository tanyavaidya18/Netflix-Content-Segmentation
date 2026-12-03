from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/netflix_titles.csv'
FEATURES=['type','rating','country','release_year','minutes','seasons','listed_in']
def clean(df):
    required={'title','type','rating','country','release_year','duration','listed_in'}
    if not required.issubset(df.columns): raise ValueError(f'Missing columns: {required-set(df.columns)}')
    d=df.copy().drop_duplicates(subset=['show_id'] if 'show_id' in df else ['title','type','release_year']).reset_index(drop=True)
    d=d[d.title.notna() & d.type.isin(['Movie','TV Show'])].reset_index(drop=True)
    for c in ['rating','country','listed_in']: d[c]=d[c].fillna('Unknown').astype(str).str.strip()
    d['country']=d.country.str.split(',').str[0].str.strip()
    d['rating']=d.rating.where(~d.rating.str.contains(r'\d+\s*min',case=False,regex=True),'Unknown')
    dur=d.duration.fillna('').astype(str)
    d['minutes']=pd.to_numeric(dur.str.extract(r'(?i)(\d+)\s*min')[0],errors='coerce').where(d.type.eq('Movie'),0)
    d['seasons']=pd.to_numeric(dur.str.extract(r'(?i)(\d+)\s*season')[0],errors='coerce').where(d.type.eq('TV Show'),0)
    d['release_year']=pd.to_numeric(d.release_year,errors='coerce')
    return d

def genre_tokens(s): return [x.strip().lower() for x in s.split(',') if x.strip()]
def transformer():
    return ColumnTransformer([('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),['release_year','minutes','seasons']),('category',OneHotEncoder(handle_unknown='ignore',min_frequency=10),['type','rating','country']),('genres',CountVectorizer(tokenizer=genre_tokens,token_pattern=None,binary=True,lowercase=False),'listed_in')],transformer_weights={'numeric':0.65,'category':1,'genres':1})
