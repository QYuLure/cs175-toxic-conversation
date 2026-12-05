"""Complete all enhanced runs sequentially; safe to restart after interruption."""
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/enhanced'

def run(script,*args,log):
    with (OUT/log).open('a') as handle:
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if not (OUT/'input_policy.json').exists():run('prepare_enhanced.py',log='prepare.log')
    for seed in (175,176,177):
        if not (OUT/f'bert_seed_{seed}/metrics.json').exists():run('train_enhanced.py','--seed',str(seed),log=f'training-{seed}.log')
    if not (OUT/'baseline/metrics.json').exists():run('train_enhanced_baseline.py',log='baseline.log')
    run('setup_current_toxicity.py',log='detector-setup.log')
    run('evaluate_enhanced.py',log='evaluation.log')
    run('verify_enhanced.py',log='verification.log')
    run('build_enhanced_report.py',log='report.log')
    run('package_enhanced.py',log='packaging.log')
    print('All enhanced models, evaluation, verification, and package complete.',flush=True)
