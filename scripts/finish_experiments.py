"""Resume final experiments without repeating completed runs; no test-based tuning."""
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/final'


def train(seed,lr):
    name=f'bert_seed_{seed}_lr_{lr:g}'
    if (OUT/name/'metrics.json').exists():
        return json.loads((OUT/name/'metrics.json').read_text())
    with (OUT/f'{name}.log').open('w') as log:
        subprocess.run([sys.executable,str(ROOT/'scripts/train_bert.py'),'--seed',str(seed),
                        '--lr',str(lr),'--epochs','2'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    return json.loads((OUT/name/'metrics.json').read_text())


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'selection.json').exists():
        results=[train(175,lr) for lr in (1e-5,2e-5)]
        best=max(results,key=lambda r:(r['validation_selected_threshold']['roc_auc'],-r['learning_rate']))
        print(f'Selected learning rate: {best["learning_rate"]}',flush=True)
        for seed in (176,177):train(seed,best['learning_rate'])
        subprocess.run([sys.executable,str(ROOT/'scripts/freeze_protocol.py')],cwd=ROOT,check=True)
    if not (OUT/'test_results.json').exists():
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_final.py')],cwd=ROOT,check=True)
