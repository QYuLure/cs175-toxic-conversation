"""Apply shared text policy without changing memberships; no test model evaluation."""
import json
import hashlib
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer
from text_policy import retain_text, MAX_TOKENS

ROOT = Path(__file__).resolve().parents[1]


def main():
    tokenizer = AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer', local_files_only=True)
    summary = {}
    overlaps = []
    for relative in [Path('prefix_2')] + [Path('common')/f'prefix_{k}' for k in (2,3,4)]:
        seen = defaultdict(list)
        for split in ('train','val','test'):
            source = ROOT/'data/processed'/relative/f'{split}.jsonl'
            target = ROOT/'data/final'/relative/f'{split}.jsonl'
            target.parent.mkdir(parents=True, exist_ok=True)
            rows = [json.loads(line) for line in source.open()]
            truncated = 0
            missing_second = 0
            for row in rows:
                old = row['text']
                row['text'] = retain_text(old, tokenizer)
                truncated += row['text'] != old
                missing_second += '[TURN]' not in row['text']
                seen[row['text'].lower()].append({'split':split,'id':row['conversation_id']})
            target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
            summary[str(relative/split)] = {'count':len(rows),'truncated':truncated,'second_turn_marker_missing':missing_second,
                'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'output_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
        overlaps.extend({'dataset':str(relative),'rows':items} for items in seen.values() if len({r['split'] for r in items})>1)
    out = ROOT/'reports/final/text_policy.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'max_tokens':MAX_TOKENS,'policy':'earliest original-character prefix within BERT token budget, including special tokens',
        'source':json.loads((ROOT/'models/bert_tokenizer/source.json').read_text()),'datasets':summary},indent=2))
    (out.parent/'truncation_overlap.json').write_text(json.dumps({'method':'case-insensitive exact retained-text comparison across partitions; no model predictions examined',
        'cross_split_duplicates':overlaps},indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
