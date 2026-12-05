"""Download the pinned full detector weights for offline use (no remote code)."""
import json
from pathlib import Path
from huggingface_hub import snapshot_download

if __name__=='__main__':
    path=Path(__file__).resolve().parents[1]/'models/current_toxicity'
    model='unitary/toxic-bert';revision='4d6c22e74ba2fdd26bc4f7238f50766b045a0d94'
    snapshot_download(model,revision=revision,local_dir=path,allow_patterns=['config.json','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.txt','special_tokens_map.json','README.md'])
    (path/'source.json').write_text(json.dumps({'model':model,'revision':revision,'role':'third-party pretrained current-message toxicity classifier; not our future-attack model'},indent=2))
