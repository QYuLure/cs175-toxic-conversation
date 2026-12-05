"""Train TF-IDF/logistic regression on train; select on validation. Never open test."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
CS = (0.1, 1.0, 10.0, 100.0)
THRESHOLDS = np.round(np.arange(.05, .951, .01), 2)


def read_rows(path):
    with path.open(encoding='utf-8') as handle:
        rows = [json.loads(line) for line in handle]
    if not rows or set(r['label'] for r in rows) != {0, 1}:
        raise ValueError(f'Expected nonempty binary dataset: {path}')
    if len({r['conversation_id'] for r in rows}) != len(rows):
        raise ValueError('Repeated conversation IDs')
    return rows


def vectorizer():
    # Keep punctuation/negation tokens and the generated speaker/turn/link markers.
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=1.0,
                          max_features=50000, sublinear_tf=True, norm='l2',
                          lowercase=True, stop_words=None,
                          token_pattern=r"(?u)\b\w+(?:['’]\w+)*\b|[^\w\s]")


def metrics(y, probabilities, threshold):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    return {'accuracy': float(accuracy_score(y, pred)),
            'precision': float(precision_score(y, pred, zero_division=0)),
            'recall': float(recall_score(y, pred, zero_division=0)),
            'f1': float(f1_score(y, pred, zero_division=0)),
            'roc_auc': float(roc_auc_score(y, probabilities)),
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            'predicted_positive': int(pred.sum())}


def select_threshold(y, probabilities):
    scores = [(float(t), float(f1_score(y, probabilities >= t, zero_division=0))) for t in THRESHOLDS]
    # Predeclared tie-break: closest to 0.5, then the higher threshold.
    threshold = max(scores, key=lambda x: (x[1], -abs(x[0]-.5), x[0]))[0]
    return threshold, scores


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(folder, y, probabilities, threshold, scores):
    fig, grid = plt.subplots(2, 2, figsize=(10, 8), layout='constrained')
    axes = grid.ravel()
    matrix = confusion_matrix(y, probabilities >= threshold, labels=[0, 1])
    axes[0].imshow(matrix, cmap='Blues')
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(matrix[i,j]), ha='center', va='center', fontsize=17,
                         color='white' if matrix[i,j] > matrix.max()/2 else '#17202a')
    axes[0].set(xticks=[0,1], yticks=[0,1], xticklabels=['No attack','Attack'],
                yticklabels=['No attack','Attack'], xlabel='Predicted', ylabel='Actual',
                title=f'Validation confusion matrix (t={threshold:.2f})')
    fpr, tpr, _ = roc_curve(y, probabilities)
    axes[1].plot(fpr, tpr, label=f'AUC = {roc_auc_score(y, probabilities):.3f}', color='#146c94')
    axes[1].plot([0,1],[0,1],'--',color='gray',label='Chance')
    axes[1].set(xlabel='False positive rate', ylabel='True positive rate', title='Validation ROC', xlim=(0,1), ylim=(0,1.02))
    axes[1].legend(loc='lower right')
    axes[2].plot(*zip(*scores), color='#146c94')
    axes[2].axvline(threshold, color='#b64b25', linestyle='--', label=f'Selected {threshold:.2f}')
    axes[2].set(xlabel='Threshold', ylabel='Positive-class F1', ylim=(0,1), title='Validation threshold selection')
    axes[2].legend()
    fixed = confusion_matrix(y, probabilities >= .5, labels=[0,1])
    axes[3].imshow(fixed, cmap='Blues')
    for i in range(2):
        for j in range(2):
            axes[3].text(j,i,str(fixed[i,j]),ha='center',va='center',fontsize=17,
                         color='white' if fixed[i,j]>fixed.max()/2 else '#17202a')
    axes[3].set(xticks=[0,1],yticks=[0,1],xticklabels=['No attack','Attack'],
                yticklabels=['No attack','Attack'],xlabel='Predicted',ylabel='Actual',
                title='Validation confusion matrix (fixed t=0.50)')
    fig.suptitle('Development results — validation used for selection; test held out', fontsize=12)
    fig.savefig(folder/'validation_plots.png', dpi=160)
    plt.close(fig)


def train_experiment(data_dir, output, models, name, k, seed, text_policy='Full preprocessed prefix; no BERT token truncation yet. Provisional baseline.'):
    folder = output/name
    folder.mkdir(parents=True, exist_ok=True)
    paths = [data_dir/'train.jsonl', data_dir/'val.jsonl']
    train, val = [read_rows(p) for p in paths]
    if set(r['conversation_id'] for r in train) & set(r['conversation_id'] for r in val):
        raise ValueError('Train/validation overlap')
    for split, rows in [('train', train), ('val', val)]:
        if any(r['split'] != split or r['prefix_length'] != k for r in rows):
            raise ValueError('Wrong split or prefix length')
    xtrain, xval = [[r['text'] for r in rows] for rows in (train,val)]
    ytrain, yval = [np.array([r['label'] for r in rows]) for rows in (train,val)]
    vec = vectorizer()
    X = vec.fit_transform(xtrain)
    V = vec.transform(xval)
    grid = []
    best = None
    for c in CS:
        clf = LogisticRegression(C=c, solver='lbfgs', max_iter=2000, tol=1e-5, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            clf.fit(X, ytrain)
        probabilities = clf.predict_proba(V)[:,1]
        auc = float(roc_auc_score(yval, probabilities))
        grid.append({'C':c, 'validation_roc_auc':auc, 'iterations':int(clf.n_iter_[0])})
        # Ties keep smaller C because CS is ascending.
        if best is None or auc > best[0]:
            best = (auc, c, clf, probabilities)
    _, c, clf, probabilities = best
    threshold, scores = select_threshold(yval, probabilities)
    result = {'experiment':name, 'prefix_length':k, 'seed':seed,
              'train_count':len(train), 'validation_count':len(val),
              'vocabulary_size':len(vec.vocabulary_), 'selected_C':c, 'threshold':threshold,
              'selection':'C: maximum validation ROC-AUC (ties: smaller C); threshold: maximum validation F1 on 0.05..0.95 step 0.01 (ties: closest to 0.5 then higher).',
              'text_policy':text_policy,
              'validation_selected_threshold':metrics(yval, probabilities, threshold),
              'validation_threshold_0_5':metrics(yval, probabilities, .5),
              'always_positive':metrics(yval,np.ones(len(yval)),.5),
              'training_majority':metrics(yval,np.full(len(yval),int(ytrain.mean()>.5)),.5),
              'C_search':grid,
              'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              'test_evaluated':False}
    (folder/'metrics.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    save_csv(folder/'C_search.csv', grid)
    save_csv(folder/'threshold_search.csv',[{'threshold':t, 'f1':f} for t,f in scores])
    predictions=[]
    for row, p in zip(val, probabilities):
        prediction=int(p>=threshold)
        outcome = ('TP' if row['label'] else 'FP') if prediction else ('FN' if row['label'] else 'TN')
        predictions.append({'conversation_id':row['conversation_id'], 'label':row['label'],
                            'probability':float(p), 'prediction':prediction, 'outcome':outcome})
    save_csv(folder/'validation_predictions.csv', predictions)
    lookup={r['conversation_id']:r['text'] for r in val}
    examples=[]
    for outcome in ('FP','FN','TP','TN'):
        selected=[r for r in predictions if r['outcome']==outcome]
        selected.sort(key=lambda r: r['probability'], reverse=outcome in ('FP','TP'))
        for r in selected[:3]:
            examples.append({**r,'text':lookup[r['conversation_id']]})
    # Contains only validation prefixes; no future attack text.
    (folder/'review_examples.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    fixed_predictions=[]
    for r in predictions:
        pred=int(r['probability']>=.5)
        outcome=('TP' if r['label'] else 'FP') if pred else ('FN' if r['label'] else 'TN')
        fixed_predictions.append({**r,'prediction':pred,'outcome':outcome})
    save_csv(folder/'validation_predictions_threshold_0_5.csv',fixed_predictions)
    fixed_examples=[]
    for outcome in ('FP','FN','TP','TN'):
        cases=[r for r in fixed_predictions if r['outcome']==outcome]
        cases.sort(key=lambda r:r['probability'],reverse=outcome in ('FP','TP'))
        for r in cases[:3]:
            fixed_examples.append({**r,'threshold':.5,'text':lookup[r['conversation_id']]})
    (folder/'review_examples_threshold_0_5.json').write_text(json.dumps(fixed_examples,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    terms=vec.get_feature_names_out(); weights=clf.coef_[0]
    idx=np.argsort(weights)
    save_csv(folder/'top_features.csv',[{'feature':terms[i], 'weight':float(weights[i]),
             'direction':'attack' if weights[i]>0 else 'no_attack'} for i in list(idx[:20])+list(idx[-20:][::-1])])
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump({'pipeline':Pipeline([('tfidf',vec),('classifier',clf)]), 'threshold':threshold,
                 'prefix_length':k, 'text_policy':result['text_policy']}, models/f'{name}.joblib')
    plot_results(folder,yval,probabilities,threshold,scores)
    print(f'{name}: C={c}, threshold={threshold:.2f}, F1={result["validation_selected_threshold"]["f1"]:.4f}, AUC={best[0]:.4f}',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data/processed')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'reports/baseline')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'models')
    parser.add_argument('--seed',type=int,default=175)
    parser.add_argument('--text-policy',default='Full preprocessed prefix; no BERT token truncation yet. Provisional baseline.')
    args=parser.parse_args()
    runs=[('main_prefix_2',args.data_dir/'prefix_2',2)]+[(f'common_prefix_{k}',args.data_dir/'common'/f'prefix_{k}',k) for k in (2,3,4)]
    # Common-prefix comparison uses identical training and validation memberships.
    for split in ('train','val'):
        memberships=[{r['conversation_id']:r['label'] for r in read_rows(args.data_dir/'common'/f'prefix_{k}'/f'{split}.jsonl')} for k in (2,3,4)]
        if not memberships[0]==memberships[1]==memberships[2]:
            raise ValueError('Common-subset memberships or labels differ')
    results=[train_experiment(path,args.output_dir,args.model_dir,name,k,args.seed,args.text_policy) for name,path,k in runs]
    versions={p:importlib.metadata.version(p) for p in ('scikit-learn','numpy','scipy','matplotlib','joblib')}
    (args.output_dir/'run_manifest.json').write_text(json.dumps({'python':platform.python_version(), 'packages':versions,
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'test_files_opened':False, 'experiments':[r['experiment'] for r in results]},indent=2)+'\n')
    save_csv(args.output_dir/'comparison.csv',[{'experiment':r['experiment'], 'n_train':r['train_count'],
        'n_validation':r['validation_count'], 'C':r['selected_C'],'threshold':r['threshold'],
        **{key:value for key,value in r['validation_selected_threshold'].items() if key not in ('confusion_matrix','predicted_positive')}} for r in results])
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for metric,label in [('f1','F1 (validation-tuned threshold)'),('roc_auc','ROC-AUC')]:
        ax.plot([2,3,4],[r['validation_selected_threshold'][metric] for r in results[1:]],marker='o',label=label)
    ax.axhline(results[1]['always_positive']['f1'],ls='--',color='gray',label='Always-positive F1')
    ax.set(xticks=[2,3,4],xlabel='Prefix messages',ylabel='Score',ylim=(0,1),
           title='Common subset: identical train/validation conversations\nDevelopment results; not a test-set comparison')
    ax.legend(loc='lower right');fig.savefig(args.output_dir/'common_prefix_comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    main()
