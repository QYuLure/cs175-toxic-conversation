import json
import hashlib
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer
from enhanced_policy import retain_balanced,MAX_TOKENS

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
    out=ROOT/'data/enhanced';out.mkdir(parents=True,exist_ok=True)
    report=ROOT/'reports/enhanced';report.mkdir(parents=True,exist_ok=True)
    manifest={'max_tokens':MAX_TOKENS,'policy':'equal initial allocation to two turns; unused quota transferred to the other turn; original-character clipping',
        'test_status':'Previously inspected original test set; future comparison is retrospective, not a new untouched test.',
        'datasets':{}}
    seen=defaultdict(list)
    for split in ('train','val','test'):
        source=ROOT/'data/processed/prefix_2'/f'{split}.jsonl'
        rows=[json.loads(x) for x in source.read_text().splitlines()]
        shortened=0
        for r in rows:
            before=r['text'];r['text']=retain_balanced(before,tokenizer);shortened+=before!=r['text']
            assert '[TURN]' in r['text'] and '[SPEAKER_' in r['text'].split('[TURN]')[1]
            seen[r['text'].lower()].append({'split':split,'id':r['conversation_id']})
        target=out/f'{split}.jsonl';target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        manifest['datasets'][split]={'count':len(rows),'truncated':shortened,'both_turns_retained':len(rows),
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
    manifest['exact_cross_split_overlap']=[v for v in seen.values() if len({r['split'] for r in v})>1]
    if manifest['exact_cross_split_overlap']:raise ValueError('Resolve new retained-input overlap before training')
    (report/'input_policy.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
