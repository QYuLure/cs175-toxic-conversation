"""Download the pinned BERT tokenizer for the final experiments."""
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
MODEL='google-bert/bert-base-uncased'
REVISION='86b5e0934494bd15c9632b12f734a8a67f723594'

if __name__=='__main__':
    directory=ROOT/'models/bert_tokenizer'
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    tokenizer.save_pretrained(directory)
    (directory/'source.json').write_text(json.dumps({'model':MODEL,'revision':REVISION}))
    print(f'Saved pinned tokenizer to {directory}')
