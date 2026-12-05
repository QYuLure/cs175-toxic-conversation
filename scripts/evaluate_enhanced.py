"""Freeze validation decisions, then compare on the previously examined test cohort."""
import csv
import gc
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from train_baseline import read_rows,metrics,select_threshold,save_csv
from train_enhanced import batches,predict,threshold_balanced,atomic_json
from evaluate_final import bootstrap

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/enhanced'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    path=OUT/'selection.json'
    if path.exists():return json.loads(path.read_text())
    predictions=[];runs=[];hashes={};ids=None;y=None
    for seed in (175,176,177):
        name=f'bert_seed_{seed}';record=json.loads((OUT/name/'metrics.json').read_text());runs.append(record)
        rows=list(csv.DictReader((OUT/name/'validation_predictions.csv').open()))
        current=[r['conversation_id'] for r in rows]
        if ids is not None and ids!=current:raise ValueError('Validation alignment differs')
        ids=current;y=np.array([int(r['label']) for r in rows]);predictions.append([float(r['probability']) for r in rows])
        for p in (ROOT/'models/enhanced'/name).glob('*'):
            if p.is_file():hashes[str(p.relative_to(ROOT))]=digest(p)
    p=np.mean(predictions,axis=0);f1_threshold,_=select_threshold(y,p);decision=threshold_balanced(y,p)
    for file in ['models/enhanced/baseline.joblib','reports/enhanced/input_policy.json','scripts/enhanced_policy.py','scripts/train_enhanced.py']:
        hashes[file]=digest(ROOT/file)
    record={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'runs':[r['experiment'] for r in runs],
        'primary':'arithmetic mean of all three BERT seeds; no selection by test result',
        'threshold':f1_threshold,'deployment_threshold':decision,'validation_selected_threshold':metrics(y,p,f1_threshold),
        'validation_deployment_threshold':metrics(y,p,decision),'validation_threshold_0_5':metrics(y,p,.5),
        'input_policy':'turn-balanced, at most 256 WordPieces including special tokens','max_tokens':256,
        'evaluation_status':'Retrospective follow-up on the original test cohort, already inspected during v1; not a new untouched evaluation.',
        'artifact_sha256':hashes}
    atomic_json(path,record)
    save_csv(OUT/'ensemble_validation_predictions.csv',[{'conversation_id':i,'label':int(t),'probability':float(s)} for i,t,s in zip(ids,y,p)])
    return record


def main():
    if (OUT/'test_results.json').exists():return
    selection=freeze()
    for path,expected in selection['artifact_sha256'].items():
        if digest(ROOT/path)!=expected:raise ValueError(f'Changed frozen artifact: {path}')
    rows=read_rows(ROOT/'data/enhanced/test.jsonl');y=np.array([r['label'] for r in rows])
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    torch.set_num_threads(4);device='mps' if torch.backends.mps.is_available() else 'cpu'
    probabilities=[];seed_results=[]
    for name in selection['runs']:
        model=AutoModelForSequenceClassification.from_pretrained(ROOT/'models/enhanced'/name,local_files_only=True).to(device)
        p=predict(model,batches(rows,tokenizer),device);probabilities.append(p)
        settings=json.loads((OUT/name/'metrics.json').read_text())
        seed_results.append({'run':name,'selected_epoch':settings['selected_epoch'],'metrics':metrics(y,p,settings['deployment_threshold'])})
        save_csv(OUT/f'{name}_test_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],'probability':float(s)} for r,s in zip(rows,p)])
        del model;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    p=np.mean(probabilities,axis=0);baseline=joblib.load(ROOT/'models/enhanced/baseline.joblib')
    bp=baseline['pipeline'].predict_proba([r['text'] for r in rows])[:,1]
    results=[]
    for name,scores,threshold in [('BERT ensemble · balanced operating point',p,selection['deployment_threshold']),
        ('BERT ensemble · F1-selected threshold',p,selection['threshold']),('BERT ensemble · threshold 0.50',p,.5),
        ('TF-IDF · balanced operating point',bp,baseline['deployment_threshold']),('TF-IDF · F1-selected threshold',bp,baseline['threshold']),
        ('Always positive',np.ones(len(y)),.5)]:
        results.append({'name':name,'threshold':threshold,'metrics':metrics(y,scores,threshold)})
    ids={r['conversation_id']:r['group_id'] for r in (json.loads(x) for x in (ROOT/'data/processed/audit/splits.jsonl').read_text().splitlines())}
    uncertainty=bootstrap(y,p,bp,selection['deployment_threshold'],baseline['deployment_threshold'],[ids[r['conversation_id']] for r in rows])
    for name,values in [('ensemble',p),('baseline',bp)]:
        save_csv(OUT/f'{name}_test_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],'probability':float(s)} for r,s in zip(rows,values)])
    record={'main_count':len(rows),'positive_count':int(y.sum()),'main':results,'seed_results':seed_results,
        'confidence_intervals':uncertainty,'evaluation_status':selection['evaluation_status'],
        'original_results':json.loads((ROOT/'reports/final/test_results.json').read_text())['main'],
        'protocol_sha256':digest(OUT/'selection.json')}
    atomic_json(OUT/'test_results.json',record)
    save_csv(OUT/'comparison.csv',[{'model':r['name'],'threshold':r['threshold'],**{k:v for k,v in r['metrics'].items() if k not in ('confusion_matrix','predicted_positive')}} for r in results])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for values,label in [(p,'Enhanced BERT ensemble'),(bp,'Matched TF-IDF')]:
        fpr,tpr,_=roc_curve(y,values);axes[0].plot(fpr,tpr,label=label)
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].legend();axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Retrospective test ROC')
    matrix=np.array(results[0]['metrics']['confusion_matrix']);axes[1].imshow(matrix,cmap='Blues')
    for i in range(2):
        for j in range(2):axes[1].text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()/2 else 'black')
    axes[1].set(title='BERT: validation-balanced threshold',xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual')
    fig.savefig(OUT/'enhanced_performance.png',dpi=160);plt.close(fig)
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()
