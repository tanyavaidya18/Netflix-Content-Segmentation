import json
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import TruncatedSVD
from preprocessing import ROOT, DATA, FEATURES, clean, transformer

def train():
    d=clean(pd.read_csv(DATA)); pre=transformer(); X=pre.fit_transform(d[FEATURES]); results=[]; models={}
    for k in range(2,9):
        m=KMeans(n_clusters=k,n_init=10,random_state=42).fit(X); models[k]=m
        results.append({'k':k,'silhouette':float(silhouette_score(X,m.labels_,sample_size=min(2000,len(d)),random_state=42)),'inertia':float(m.inertia_)})
    best=max(results,key=lambda r:r['silhouette']); m=models[best['k']]; d['cluster']=m.labels_; svd=TruncatedSVD(n_components=2,random_state=42); coords=svd.fit_transform(X); d['x']=coords[:,0]; d['y']=coords[:,1]
    (ROOT/'models').mkdir(exist_ok=True); (ROOT/'reports').mkdir(exist_ok=True)
    joblib.dump({'preprocessor':pre,'model':m,'projection':svd},ROOT/'models/segmentation.joblib')
    d.to_csv(ROOT/'reports/clustered_titles.csv',index=False)
    profiles=[]
    for c,g in d.groupby('cluster'):
        profiles.append({'cluster':int(c),'titles':len(g),'movie_pct':round(100*g.type.eq('Movie').mean(),1),'median_year':float(g.release_year.median()),'top_genres':', '.join(g.listed_in.str.split(',').explode().str.strip().value_counts().head(3).index),'top_rating':g.rating.mode().iloc[0],'top_country':g.country.mode().iloc[0]})
    pd.DataFrame(profiles).to_csv(ROOT/'reports/cluster_profiles.csv',index=False)
    metrics={'records':len(d),'best_k':best['k'],'silhouette':best['silhouette'],'candidates':results,'projection_variance':float(svd.explained_variance_ratio_.sum())}
    (ROOT/'reports/metrics.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics,indent=2)); return metrics
if __name__=='__main__': train()
