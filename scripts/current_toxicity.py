"""Third-party pretrained current-message toxicity; separate from future forecasting."""
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification

ROOT=Path(__file__).resolve().parents[1]


class CurrentToxicity:
    def __init__(self):
        path=ROOT/'models/current_toxicity'
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).eval()

    def check(self,texts):
        encoded=self.tokenizer(texts,truncation=True,max_length=256,stride=48,
            return_overflowing_tokens=True,padding=True,return_tensors='pt')
        mapping=encoded.pop('overflow_to_sample_mapping').tolist()
        scores=torch.zeros((len(texts),self.model.config.num_labels));chunks=[0]*len(texts)
        with torch.inference_mode():
            for start in range(0,len(mapping),2):
                p=self.model(**{k:v[start:start+2] for k,v in encoded.items()}).logits.sigmoid().cpu()
                for offset,row in enumerate(p):
                    message=mapping[start+offset];scores[message]=torch.maximum(scores[message],row);chunks[message]+=1
        results=[]
        for i,row in enumerate(scores):
            labels={self.model.config.id2label[j]:float(value) for j,value in enumerate(row)}
            flagged=[key for key,value in labels.items() if value>=.5]
            results.append({'message':i+1,'scores':labels,'flagged_labels':flagged,'flagged':bool(flagged),'windows_scanned':chunks[i]})
        return {'model':'unitary/toxic-bert','threshold':.5,'flagged':any(r['flagged'] for r in results),'messages':results,
            'note':'Pretrained current-text classifier, not the future-attack model. Maximum score over overlapping windows; uncalibrated and may flag quotes or profanity without a personal attack.'}
