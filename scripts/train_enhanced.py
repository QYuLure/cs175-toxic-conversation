"""Full BERT fine-tuning with turn-balanced context and epoch-boundary resume."""
import argparse
import json
import random
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from sklearn.metrics import balanced_accuracy_score
from train_baseline import read_rows,metrics,select_threshold,save_csv
from enhanced_policy import MAX_TOKENS

ROOT=Path(__file__).resolve().parents[1]


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def threshold_balanced(y,p):
    scores=[(float(t),float(balanced_accuracy_score(y,p>=t))) for t in np.arange(.05,.951,.01)]
    return max(scores,key=lambda x:(x[1],-abs(x[0]-.5),x[0]))[0]


def batches(rows,tokenizer,batch_size=2,shuffle=False,seed=175):
    def collate(items):
        tokens=tokenizer([r['text'] for r in items],padding=True,return_tensors='pt',truncation=False)
        if tokens['input_ids'].shape[1]>MAX_TOKENS:raise ValueError('Token budget exceeded')
        tokens['labels']=torch.tensor([r['label'] for r in items]);return tokens
    return DataLoader(rows,batch_size=batch_size,shuffle=shuffle,collate_fn=collate,
        generator=torch.Generator().manual_seed(seed))


def predict(model,loader,device):
    model.eval();values=[]
    with torch.inference_mode():
        for i,batch in enumerate(loader):
            batch.pop('labels');logits=model(**{k:v.to(device) for k,v in batch.items()}).logits
            values.extend(logits.softmax(-1)[:,1].cpu().tolist())
            if device=='mps' and i%16==0:torch.mps.empty_cache()
    return np.array(values)


def train(seed=175,epochs=4,lr=2e-5):
    name=f'bert_seed_{seed}';out=ROOT/'reports/enhanced'/name;out.mkdir(parents=True,exist_ok=True)
    modeldir=ROOT/'models/enhanced'/name;resume=ROOT/'models/enhanced'/f'{name}_resume.pt'
    if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    source=json.loads((ROOT/'models/bert_tokenizer/source.json').read_text())
    trainrows=read_rows(ROOT/'data/enhanced/train.jsonl');val=read_rows(ROOT/'data/enhanced/val.jsonl')
    hashes={s:hashlib.sha256((ROOT/f'data/enhanced/{s}.jsonl').read_bytes()).hexdigest() for s in ('train','val')}
    model=AutoModelForSequenceClassification.from_pretrained(source['model'],revision=source['revision'],num_labels=2).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    accumulation=8;batch_size=2
    steps=((len(trainrows)+batch_size-1)//batch_size+accumulation-1)//accumulation
    total=steps*epochs;warmup=max(1,int(.1*total))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/warmup,max(0,(total-step)/max(1,total-warmup))))
    start=0;history=[];best=-1;stale=0;elapsed=0
    if resume.exists():
        state=torch.load(resume,map_location=device,weights_only=False)
        if state['input_hashes']!=hashes or state['epochs']!=epochs or state['lr']!=lr:
            raise ValueError('Resume configuration mismatch')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start=state['epoch'];history=state['history'];best=state['best'];stale=state['stale'];elapsed=state['elapsed']
        torch.set_rng_state(state['torch_rng'].cpu())
        if device=='mps' and state.get('mps_rng') is not None:torch.mps.set_rng_state(state['mps_rng'].cpu())
        del state
        if device=='mps':torch.mps.empty_cache()
        if stale>=2:start=epochs
    began=time.monotonic()
    for epoch in range(start,epochs):
        model.train();optimizer.zero_grad(set_to_none=True);loss_total=0
        loader=batches(trainrows,tokenizer,batch_size,True,seed+epoch)
        for i,batch in enumerate(loader):
            output=model(**{k:v.to(device) for k,v in batch.items()})
            group=min(accumulation,len(loader)-(i//accumulation)*accumulation)
            (output.loss/group).backward();loss_total+=float(output.loss.detach().cpu());del output
            if (i+1)%accumulation==0 or i+1==len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            if device=='mps' and (i+1)%8==0:torch.mps.empty_cache()
            if (i+1)%100==0:
                progress={'seed':seed,'epoch':epoch+1,'batch':i+1,'batches':len(loader),'loss':loss_total/(i+1),'elapsed_seconds':elapsed+time.monotonic()-began}
                atomic_json(ROOT/'reports/enhanced/progress.json',progress);print(json.dumps(progress),flush=True)
        p=predict(model,batches(val,tokenizer),device);y=np.array([r['label'] for r in val]);threshold,_=select_threshold(y,p)
        balanced=threshold_balanced(y,p);score=metrics(y,p,threshold)
        entry={'epoch':epoch+1,'loss':loss_total/len(loader),'roc_auc':score['roc_auc'],'f1':score['f1']};history.append(entry)
        if score['roc_auc']>best:
            best=score['roc_auc'];stale=0;model.save_pretrained(modeldir);tokenizer.save_pretrained(modeldir)
            record={'experiment':name,'seed':seed,'selected_epoch':epoch+1,'learning_rate':lr,'max_epochs':epochs,
                'threshold':threshold,'deployment_threshold':balanced,'deployment_threshold_rule':'maximum validation balanced accuracy; ties nearest 0.5 then higher',
                'train_count':len(trainrows),'validation_count':len(val),'max_tokens':MAX_TOKENS,'input_policy':'turn-balanced original text',
                'validation_selected_threshold':score,'validation_threshold_0_5':metrics(y,p,.5),
                'validation_deployment_threshold':metrics(y,p,balanced),'source':source,'input_hashes':hashes,'device':device,
                'batch_size':batch_size,'gradient_accumulation':accumulation,'test_evaluated':False}
            atomic_json(out/'selected.json',record)
            save_csv(out/'validation_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],'probability':float(v)} for r,v in zip(val,p)])
        else:stale+=1
        atomic_json(out/'history.json',history);print(json.dumps(entry),flush=True)
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'epoch':epoch+1,'history':history,'best':best,'stale':stale,'input_hashes':hashes,'epochs':epochs,'lr':lr,
            'elapsed':elapsed+time.monotonic()-began,'torch_rng':torch.get_rng_state(),
            'mps_rng':torch.mps.get_rng_state() if device=='mps' else None}
        resume.parent.mkdir(parents=True,exist_ok=True);temporary=resume.with_suffix('.tmp');torch.save(state,temporary);temporary.replace(resume);del state
        if stale>=2:break
    record=json.loads((out/'selected.json').read_text());record.update(history=history,elapsed_seconds=elapsed+time.monotonic()-began,completed=True)
    atomic_json(out/'metrics.json',record);return record


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=175)
    parser.add_argument('--epochs',type=int,default=4);args=parser.parse_args();train(args.seed,args.epochs)
