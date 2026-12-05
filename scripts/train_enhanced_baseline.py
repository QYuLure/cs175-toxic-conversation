"""Word + character TF-IDF candidate search; train/validation only."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from train_baseline import vectorizer,read_rows,metrics,select_threshold,save_csv

ROOT=Path(__file__).resolve().parents[1]


def main():
    from train_enhanced import threshold_balanced
    out=ROOT/'reports/enhanced/baseline';out.mkdir(parents=True,exist_ok=True)
    modeldir=ROOT/'models/enhanced';modeldir.mkdir(parents=True,exist_ok=True)
    if (out/'metrics.json').exists():return
    train=read_rows(ROOT/'data/enhanced/train.jsonl');val=read_rows(ROOT/'data/enhanced/val.jsonl')
    x=[r['text'] for r in train];v=[r['text'] for r in val]
    y=np.array([r['label'] for r in train]);yv=np.array([r['label'] for r in val])
    search=[];best=None
    for mode in ('word','word_char'):
        features=vectorizer() if mode=='word' else FeatureUnion([
            ('word',vectorizer()),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=50000,sublinear_tf=True))])
        X=features.fit_transform(x);V=features.transform(v)
        for c in (.1,1.,10.):
            classifier=LogisticRegression(C=c,max_iter=2000,tol=1e-5,random_state=175)
            classifier.fit(X,y);p=classifier.predict_proba(V)[:,1];auc=float(roc_auc_score(yv,p))
            search.append({'features':mode,'C':c,'validation_auc':auc})
            if best is None or auc>best[0]:best=(auc,features,classifier,p,mode,c)
    auc,features,classifier,p,mode,c=best
    threshold,_=select_threshold(yv,p);balanced=threshold_balanced(yv,p)
    result={'experiment':'enhanced_baseline','features':mode,'selected_C':c,'threshold':threshold,'deployment_threshold':balanced,
        'validation_selected_threshold':metrics(yv,p,threshold),'validation_threshold_0_5':metrics(yv,p,.5),
        'validation_deployment_threshold':metrics(yv,p,balanced),'search':search,'train_count':len(train),'validation_count':len(val),'test_evaluated':False}
    joblib.dump({'pipeline':Pipeline([('features',features),('classifier',classifier)]),'threshold':threshold,
        'deployment_threshold':balanced,'max_tokens':256,'text_policy':'turn-balanced'},modeldir/'baseline.joblib')
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    save_csv(out/'validation_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],'probability':float(score)} for r,score in zip(val,p)])
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
