"""Fine-tune BERT-base using train/validation only. Final test is separate."""
import argparse
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from train_baseline import read_rows, metrics, select_threshold, save_csv
from text_policy import MAX_TOKENS

ROOT = Path(__file__).resolve().parents[1]


def loader(rows, tokenizer, batch_size, shuffle=False, seed=175):
    def collate(batch):
        tokens = tokenizer([r['text'] for r in batch], padding=True, truncation=False, return_tensors='pt')
        if tokens['input_ids'].shape[1] > MAX_TOKENS:
            raise ValueError('Inputs violate shared text policy')
        tokens['labels'] = torch.tensor([r['label'] for r in batch])
        return tokens
    return DataLoader(rows,batch_size=batch_size,shuffle=shuffle,collate_fn=collate,
                      generator=torch.Generator().manual_seed(seed))


def predict(model, batches, device):
    model.eval()
    result = []
    with torch.inference_mode():
        for batch in batches:
            batch.pop('labels')
            logits = model(**{k:v.to(device) for k,v in batch.items()}).logits
            result.extend(torch.softmax(logits,dim=-1)[:,1].cpu().tolist())
    return np.array(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=175)
    parser.add_argument('--lr',type=float,default=2e-5)
    parser.add_argument('--epochs',type=int,default=2)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--accumulation',type=int,default=8)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    name = f'bert_seed_{args.seed}_lr_{args.lr:g}' + ('_smoke' if args.smoke else '')
    folder = ROOT/'reports/final'/name
    modeldir = ROOT/'models/final'/name
    if (folder/'metrics.json').exists():
        raise SystemExit('Completed run exists; choose another run or inspect saved results.')
    folder.mkdir(parents=True,exist_ok=True)
    source = json.loads((ROOT/'models/bert_tokenizer/source.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    train = read_rows(ROOT/'data/final/prefix_2/train.jsonl')
    val = read_rows(ROOT/'data/final/prefix_2/val.jsonl')
    if args.smoke:
        train = train[:16]; val = val[:16]
    model = AutoModelForSequenceClassification.from_pretrained(source['model'],revision=source['revision'],num_labels=2)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
    batches = loader(train,tokenizer,args.batch_size,True,args.seed)
    validation = loader(val,tokenizer,4)
    steps_per_epoch = (len(batches)+args.accumulation-1)//args.accumulation
    total_steps = steps_per_epoch*args.epochs
    warmup = max(1,int(.1*total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda step: min((step+1)/warmup,max(0,(total_steps-step)/max(1,total_steps-warmup))))
    history=[]; best=-1; started=time.monotonic()
    print(json.dumps({'run':name,'device':device,'train':len(train),'val':len(val),'max_tokens':MAX_TOKENS}),flush=True)
    for epoch in range(args.epochs):
        model.train(); optimizer.zero_grad(set_to_none=True); loss_sum=0
        for index,batch in enumerate(batches):
            output=model(**{k:v.to(device) for k,v in batch.items()})
            group_start=(index//args.accumulation)*args.accumulation
            group_size=min(args.accumulation,len(batches)-group_start)
            (output.loss/group_size).backward()
            loss_sum+=float(output.loss.detach().cpu())
            del output
            if (index+1)%args.accumulation==0 or index+1==len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
            if device=='mps' and (index+1)%16==0:
                torch.mps.empty_cache()
            if (index+1)%100==0:
                print(f'epoch={epoch+1} batch={index+1}/{len(batches)} loss={loss_sum/(index+1):.4f} elapsed={time.monotonic()-started:.0f}s',flush=True)
        probabilities=predict(model,validation,device)
        y=np.array([r['label'] for r in val])
        threshold,_=select_threshold(y,probabilities)
        result=metrics(y,probabilities,threshold)
        entry={'epoch':epoch+1,'loss':loss_sum/len(batches),'threshold':threshold,**result}
        history.append(entry)
        (folder/'history.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(entry),flush=True)
        if result['roc_auc']>best:
            best=result['roc_auc']
            model.save_pretrained(modeldir); tokenizer.save_pretrained(modeldir)
            record={'experiment':name,'seed':args.seed,'learning_rate':args.lr,'selected_epoch':epoch+1,
                'threshold':threshold,'train_count':len(train),'validation_count':len(val),
                'validation_selected_threshold':result,'validation_threshold_0_5':metrics(y,probabilities,.5),
                'source':source,'max_tokens':MAX_TOKENS,'device':device,
                'micro_batch_size':args.batch_size,'gradient_accumulation':args.accumulation,
                'weight_decay':.01,'max_epochs':args.epochs,'test_evaluated':False}
            (folder/'selected.json').write_text(json.dumps(record,indent=2))
            save_csv(folder/'validation_predictions.csv',[{'conversation_id':r['conversation_id'],'label':r['label'],'probability':float(p)} for r,p in zip(val,probabilities)])
    record=json.loads((folder/'selected.json').read_text())
    record['elapsed_seconds']=time.monotonic()-started
    record['history']=history
    (folder/'metrics.json').write_text(json.dumps(record,indent=2))
    del model,optimizer; gc.collect()
    if device=='mps': torch.mps.empty_cache()


if __name__=='__main__':
    main()
