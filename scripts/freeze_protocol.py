"""Freeze validation-selected models and artifact hashes before held-out evaluation."""
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output=ROOT/'reports/final/selection.json'
    if output.exists(): raise SystemExit('Protocol already frozen; will not overwrite.')
    runs=[]
    for path in (ROOT/'reports/final').glob('bert_seed_175_*/metrics.json'):
        if '_smoke' not in str(path): runs.append(json.loads(path.read_text()))
    if not runs: raise SystemExit('Finish full BERT training first.')
    chosen=max(runs,key=lambda r:(r['validation_selected_threshold']['roc_auc'],-r['learning_rate']))
    replicas=[]
    for seed in (175,176,177):
        path=ROOT/'reports/final'/f'bert_seed_{seed}_lr_{chosen["learning_rate"]:g}'/'metrics.json'
        if path.exists(): replicas.append(json.loads(path.read_text())['experiment'])
    if len(replicas)!=3:
        raise SystemExit('Complete all three selected-rate seeds before freezing.')
    hashes={}
    for run in replicas:
        for path in (ROOT/'models/final'/run).glob('*'):
            if path.is_file(): hashes[str(path.relative_to(ROOT))]=sha(path)
        path=ROOT/'reports/final'/run/'metrics.json'
        hashes[str(path.relative_to(ROOT))]=sha(path)
    for folder in ('models/final/baseline','models'):
        for path in (ROOT/folder).glob('*.joblib'): hashes[str(path.relative_to(ROOT))]=sha(path)
    for name in ('text_policy.json','truncation_overlap.json'):
        path=ROOT/'reports/final'/name
        hashes[str(path.relative_to(ROOT))]=sha(path)
    for name in ('preprocess.py','train_baseline.py','train_bert.py','text_policy.py','prepare_final.py'):
        path=ROOT/'scripts'/name
        hashes[str(path.relative_to(ROOT))]=sha(path)
    protocol={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'bert_run':chosen['experiment'],
        'seed_runs':replicas,'primary_seed':175,'selected_learning_rate':chosen['learning_rate'],
        'selection':'Learning rate and epoch by validation ROC-AUC; learning-rate ties prefer smaller rate; epoch ties prefer earlier epoch. Threshold maximizes validation F1, ties closest to 0.5 then higher.',
        'primary_comparison':'BERT seed 175 versus refitted TF-IDF on identical retained two-message prefixes.',
        'secondary_comparison':'Common-prefix TF-IDF models at 2/3/4 turns, both full text and shared truncated text; no BERT prefix-length claim.',
        'uncertainty':'1000 paired group bootstrap replicates on test; resample connected page/pair/duplicate groups; 2.5/97.5 percentile intervals.',
        'target':'BERT absolute test F1 improvement >= 0.03 over matched TF-IDF at validation-selected thresholds.',
        'seed_reporting':'Primary seed fixed to 175, not chosen by test score. Report all completed replicas without selecting the best test seed.',
        'retained_text_overlap':'One train/validation collision after 128-token truncation; 1 of 617 validation items. No exact retained-text overlap involving main test; no common-subset cross-split collisions. Original full-prefix split groups remain unchanged; report selection sensitivity as a limitation.',
        'artifact_sha256':hashes}
    output.write_text(json.dumps(protocol,indent=2))
    print(json.dumps(protocol,indent=2))


if __name__=='__main__':main()
