"""Offline loading/inference verification; illustrative checks are not a benchmark."""
import gc
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from current_toxicity import CurrentToxicity
from enhanced_policy import retain_balanced
from app import make_prefix
from train_enhanced import atomic_json

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/enhanced'

if __name__=='__main__':
    torch.set_num_threads(2)
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    civil=['I think this paragraph needs another source. The current citation does not support the date.',
           'Thanks for checking. Could you share the source you found so we can compare them?']
    abusive=['I think this paragraph needs another source. The current citation does not support the date.',
             'You opinion is garbage, I total disagree with you, you retard, garbage, fuck you, shit as fuck']
    prefix=retain_balanced(make_prefix([{'speaker':str(i),'text':t} for i,t in enumerate(civil)]),tokenizer)
    trained=[]
    for seed in (175,176,177):
        name=f'bert_seed_{seed}';path=ROOT/'models/enhanced'/name
        settings=json.loads((OUT/name/'metrics.json').read_text());assert settings['completed'] and settings['train_count']==2846
        started=time.monotonic();model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()
        with torch.inference_mode():score=float(model(**tokenizer(prefix,return_tensors='pt')).logits.softmax(-1)[0,1])
        assert 0<=score<=1
        trained.append({'model':name,'weight_bytes':(path/'model.safetensors').stat().st_size,'selected_epoch':settings['selected_epoch'],
            'epochs_run':len(settings['history']),'civil_forecast_score':score,'load_and_infer_seconds':time.monotonic()-started})
        del model;gc.collect()
    detector=CurrentToxicity();checks=[]
    for name,texts in [('civil',civil),('user_abusive_example',abusive),('abuse_after_long_prefix',[civil[0],'Here is the reference for the article. '*150+' You are an idiot. Fuck you.'])]:
        response=detector.check(texts);checks.append({'case':name,**response})
    assert not checks[0]['flagged'],'Civil regression case unexpectedly flagged'
    assert checks[1]['flagged'] and checks[1]['messages'][1]['scores']['toxic']>.8,'Abusive regression case not detected'
    assert checks[2]['flagged'] and checks[2]['messages'][1]['windows_scanned']>1,'Long-input tail not scanned'
    atomic_json(OUT/'verification.json',{'offline_model_loads':trained,'current_toxicity_cases':checks,
        'qualification':'Three illustrative regression cases, not independent accuracy estimates. The detector is a third-party pretrained model.',
        'all_enhanced_training_complete':True})
    print('Verified three complete fine-tuned models and current-toxicity inference offline.')
