"""One frozen final evaluation; never fit or select anything using held-out data."""
import json
import hashlib
import gc
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from train_baseline import read_rows,metrics,save_csv
from train_bert import loader,predict
from sklearn.metrics import roc_auc_score,f1_score,roc_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/final'


def bootstrap(y,a,b,ta,tb,group_ids):
    groups=sorted(set(group_ids)); lookup={g:np.flatnonzero(np.array(group_ids)==g) for g in groups}
    rng=np.random.default_rng(175); values=[]
    for _ in range(1000):
        idx=np.concatenate([lookup[g] for g in rng.choice(groups,len(groups),replace=True)])
        if len(np.unique(y[idx]))<2:continue
        values.append([roc_auc_score(y[idx],a[idx]),roc_auc_score(y[idx],b[idx]),
            f1_score(y[idx],a[idx]>=ta,zero_division=0)-f1_score(y[idx],b[idx]>=tb,zero_division=0),
            roc_auc_score(y[idx],a[idx])-roc_auc_score(y[idx],b[idx])])
    intervals=np.quantile(values,[.025,.975],axis=0)
    return {'replicates':len(values),'groups':len(groups),'method':'paired connected-group percentile bootstrap',
        **{name:intervals[:,i].tolist() for i,name in enumerate(['bert_auc','baseline_auc','f1_difference','auc_difference'])}}


def save_predictions(name,rows,p,threshold):
    save_csv(OUT/f'{name}_test_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],
        'probability':float(score),'prediction':int(score>=threshold)} for r,score in zip(rows,p)])


def main():
    if (OUT/'test_results.json').exists():raise SystemExit('Final results already exist. No retuning or overwrite.')
    protocol=json.loads((OUT/'selection.json').read_text())
    for relative,expected in protocol['artifact_sha256'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Frozen artifact changed: {relative}')
    rows=read_rows(ROOT/'data/final/prefix_2/test.jsonl'); y=np.array([r['label'] for r in rows])
    baseline=joblib.load(ROOT/'models/final/baseline/main_prefix_2.joblib')
    bp=baseline['pipeline'].predict_proba([r['text'] for r in rows])[:,1];bt=baseline['threshold']
    records=[];seed_results=[];primary=None;pt=None
    torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    for run in protocol['seed_runs']:
        config=json.loads((OUT/run/'metrics.json').read_text())
        model=AutoModelForSequenceClassification.from_pretrained(ROOT/'models/final'/run,local_files_only=True).to(device)
        p=predict(model,loader(rows,tokenizer,4),device)
        threshold=config['threshold'];result=metrics(y,p,threshold)
        seed_results.append({'run':run,'seed':config['seed'],'threshold':threshold,'metrics':result,
                             'fixed_threshold_metrics':metrics(y,p,.5)})
        save_predictions(run,rows,p,threshold)
        if run==protocol['bert_run']:primary=p;pt=threshold
        del model;gc.collect()
        if device=='mps':torch.mps.empty_cache()
    records=[{'name':'BERT · selected threshold','threshold':pt,'metrics':metrics(y,primary,pt)},
             {'name':'BERT · threshold 0.50','threshold':.5,'metrics':metrics(y,primary,.5)},
             {'name':'TF-IDF · selected threshold','threshold':bt,'metrics':metrics(y,bp,bt)},
             {'name':'TF-IDF · threshold 0.50','threshold':.5,'metrics':metrics(y,bp,.5)},
             {'name':'Always positive','threshold':.5,'metrics':metrics(y,np.ones(len(y)),.5)}]
    train=read_rows(ROOT/'data/final/prefix_2/train.jsonl')
    majority=int(np.mean([r['label'] for r in train])>.5)
    records.append({'name':'Training majority','threshold':.5,'metrics':metrics(y,np.full(len(y),majority),.5)})
    save_predictions('baseline',rows,bp,bt)
    split_audit=[json.loads(line) for line in (ROOT/'data/processed/audit/splits.jsonl').read_text().splitlines()]
    group_lookup={r['conversation_id']:r['group_id'] for r in split_audit}
    ci=bootstrap(y,primary,bp,pt,bt,[group_lookup[r['conversation_id']] for r in rows])
    prefix_results=[]; memberships=[]
    audits=[json.loads(line) for line in (ROOT/'data/processed/audit/examples.jsonl').read_text().splitlines()]
    for k in (2,3,4):
        for policy,data_path,model_path in [('full','data/processed','models'),('truncated','data/final','models/final/baseline')]:
            common=read_rows(ROOT/data_path/'common'/f'prefix_{k}/test.jsonl')
            cy=np.array([r['label'] for r in common]);ids={r['conversation_id']:r['label'] for r in common}
            memberships.append(ids)
            model=joblib.load(ROOT/model_path/f'common_prefix_{k}.joblib')
            p=model['pipeline'].predict_proba([r['text'] for r in common])[:,1]
            lead=[r['messages_until_first_attack'] for r in audits if r['prefix_length']==k and r['conversation_id'] in ids and ids[r['conversation_id']]==1]
            prefix_results.append({'prefix_length':k,'policy':policy,'count':len(common),'threshold':model['threshold'],
                'metrics':metrics(cy,p,model['threshold']),'fixed_threshold_metrics':metrics(cy,p,.5),
                'positive_count':int(cy.sum()),'warning_messages_median':float(np.median(lead)),
                'warning_messages_mean':float(np.mean(lead)),'warning_messages_q25_q75':np.quantile(lead,[.25,.75]).tolist()})
    if not all(m==memberships[0] for m in memberships):raise ValueError('Common test cohorts differ')
    examples=[]
    for name,p,threshold in [('bert',primary,pt),('bert_fixed',primary,.5),('baseline_fixed',bp,.5)]:
        for outcome in ('TP','FP','FN','TN'):
            candidates=[]
            for row,score in zip(rows,p):
                pred=int(score>=threshold)
                actual=('TP' if row['label'] else 'FP') if pred else ('FN' if row['label'] else 'TN')
                if actual==outcome:candidates.append({**row,'probability':float(score),'outcome':actual,'model':name,'threshold':threshold})
            candidates.sort(key=lambda r:r['probability'],reverse=outcome in ('TP','FP'))
            examples.extend(candidates[:2])
    (OUT/'test_examples.json').write_text(json.dumps(examples,indent=2))
    seed_summary={key:{'mean':float(np.mean([r['metrics'][key] for r in seed_results])),
        'std':float(np.std([r['metrics'][key] for r in seed_results],ddof=1)) if len(seed_results)>1 else None}
        for key in ('accuracy','precision','recall','f1','roc_auc')}
    result={'main_count':len(rows),'positive_count':int(y.sum()),'main':records,'seed_results':seed_results,
        'seed_summary':seed_summary,'confidence_intervals':ci,'common_prefix':prefix_results,
        'target_f1_difference':records[0]['metrics']['f1']-records[2]['metrics']['f1'],
        'target_met':records[0]['metrics']['f1']-records[2]['metrics']['f1']>=.03,
        'protocol_sha256':hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),
        'test_sha256':hashlib.sha256((ROOT/'data/final/prefix_2/test.jsonl').read_bytes()).hexdigest()}
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
    for p,label in [(primary,'BERT'),(bp,'TF-IDF')]:
        fpr,tpr,_=roc_curve(y,p);axes[0].plot(fpr,tpr,label=f'{label}: AUC {roc_auc_score(y,p):.3f}')
    axes[0].plot([0,1],[0,1],'--',color='gray');axes[0].legend();axes[0].set(title='Held-out test ROC',xlabel='False positive rate',ylabel='True positive rate')
    for ax,record in zip(axes[1:],[records[0],records[2]]):
        cm=np.array(record['metrics']['confusion_matrix']);ax.imshow(cm,cmap='Blues')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        ax.set(title=record['name'].replace(' · ','\n'),xticks=[0,1],yticks=[0,1],xlabel='Predicted',ylabel='Actual')
    fig.savefig(OUT/'test_performance.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for policy in ('full','truncated'):
        subset=[r for r in prefix_results if r['policy']==policy]
        axes[0].plot([r['prefix_length'] for r in subset],[r['metrics']['roc_auc'] for r in subset],marker='o',label=policy)
    axes[0].set(title='TF-IDF: identical test conversations',xlabel='Prefix messages',ylabel='Test ROC-AUC',xticks=[2,3,4]);axes[0].legend()
    subset=[r for r in prefix_results if r['policy']=='full']
    axes[1].plot([2,3,4],[r['warning_messages_mean'] for r in subset],marker='o',label='Mean')
    axes[1].plot([2,3,4],[r['warning_messages_median'] for r in subset],marker='s',label='Median')
    axes[1].set(title='Positive common-subset conversations',xlabel='Prefix messages',ylabel='Messages until first attack',xticks=[2,3,4]);axes[1].legend()
    fig.savefig(OUT/'prefix_warning_tradeoff.png',dpi=160);plt.close(fig)
    save_csv(OUT/'test_comparison.csv',[{'model':r['name'],'threshold':r['threshold'],**{k:v for k,v in r['metrics'].items() if k not in ('confusion_matrix','predicted_positive')}} for r in records])
    (OUT/'test_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
