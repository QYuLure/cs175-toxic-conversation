"""Build leakage-audited CGA-WIKI forecasting datasets using Python's standard library."""
import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import html
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = (2, 3, 4)
SPLITS = ('train', 'val', 'test')
RATIOS = (.70, .15, .15)


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def clean_text(text):
    """Normalize links/whitespace without removing punctuation, negation or case."""
    text = html.unescape(text)
    text = re.sub(r'\[(?:WIKI_LINK|EXTERNAL_LINK):[^\]]*\]', '[LINK]', text, flags=re.I)
    text = re.sub(r'\[\[[^\]]*\]\]', '[LINK]', text)
    text = re.sub(r'\b(?:wiki_link|external_link)\b', '[LINK]', text, flags=re.I)
    text = re.sub(r'https?://[^\s<>\]]+', lambda m: '[LINK]' + re.search(r'[.,!?;:)]*$', m[0])[0], text)
    return ' '.join(text.replace('\\n', ' ').split())


def order_messages(messages):
    """Reply-before-child topological order, timestamp then ID among available nodes.

    External parents and invalid self-replies enter the timestamp queue.
    Cycles raise an error instead of silently inventing an order.
    """
    by_id = {u['id']: u for u in messages}
    if len(by_id) != len(messages):
        raise ValueError('Duplicate utterance IDs')
    children = defaultdict(list)
    indegree = dict.fromkeys(by_id, 0)
    missing = inversions = 0
    for u in messages:
        parent = u.get('reply-to')
        if parent == u['id']:
            continue  # Invalid self-reply; timestamp fallback, counted in the audit.
        if parent in by_id:
            children[parent].append(u['id'])
            indegree[u['id']] += 1
            inversions += by_id[parent]['timestamp'] > u['timestamp']
        elif parent is not None:
            missing += 1
    queue = [(u['timestamp'], u['id']) for u in messages if indegree[u['id']] == 0]
    heapq.heapify(queue)
    ordered = []
    while queue:
        _, uid = heapq.heappop(queue)
        ordered.append(by_id[uid])
        for child in children[uid]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(queue, (by_id[child]['timestamp'], child))
    if len(ordered) != len(messages):
        raise ValueError('Reply cycle detected')
    return ordered, missing, inversions


def make_example(cid, messages, k):
    if len(messages) <= k:
        return None, 'no_continuation'
    if any(u['meta']['comment_has_personal_attack'] for u in messages[:k]):
        return None, 'attack_in_prefix'
    texts = [clean_text(u['text']) for u in messages[:k]]
    if any(not text for text in texts):
        return None, 'empty_prefix_message'
    speakers = {}
    turns = []
    for u, text in zip(messages[:k], texts):
        speaker = speakers.setdefault(u['speaker'], f'SPEAKER_{len(speakers) + 1}')
        turns.append(f'[{speaker}] {text}')
    label = int(any(u['meta']['comment_has_personal_attack'] for u in messages[k:]))
    return {'conversation_id': cid, 'prefix_length': k, 'text': '\n[TURN]\n'.join(turns),
            'label': label}, None


class UnionFind:
    def __init__(self, ids):
        self.parent = {cid: cid for cid in ids}

    def find(self, cid):
        while self.parent[cid] != cid:
            self.parent[cid] = self.parent[self.parent[cid]]
            cid = self.parent[cid]
        return cid

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def build_groups(conversations, ordered):
    """Group pages, matched pairs, full duplicates and normalized 2/3/4-turn duplicates.

    Text signatures ignore speaker identity, case and labels. Prefix signatures are
    computed for all sufficiently long conversations before eligibility filtering.
    """
    uf = UnionFind(conversations)
    seen = {}
    for cid in sorted(conversations):
        meta = conversations[cid]
        pair = str(meta['pair_id'])
        if pair not in conversations:
            raise ValueError(f'Missing paired conversation: {pair}')
        uf.union(cid, pair)
        texts = [clean_text(u['text']).casefold() for u in ordered[cid]]
        keys = [('page', str(meta['page_id']))]
        if texts:
            keys.append(('full', digest(json.dumps(texts))))
        keys += [(f'prefix{k}', digest(json.dumps(texts[:k]))) for k in PREFIXES
                 if len(texts) >= k and all(texts[:k])]
        for key in keys:
            if key in seen:
                uf.union(cid, seen[key])
            else:
                seen[key] = cid
    return {cid: uf.find(cid) for cid in sorted(conversations)}


def assign_splits(groups, seed):
    """Largest-group-first allocation to approximately 70/15/15, without labels."""
    members = defaultdict(list)
    for cid, group in groups.items():
        members[group].append(cid)
    rng = random.Random(seed)
    items = sorted(members.items())
    rng.shuffle(items)
    items.sort(key=lambda item: -len(item[1]))
    targets = [len(groups) * r for r in RATIOS]
    counts = [0, 0, 0]
    assignment = {}
    for _, ids in items:
        # Minimize total relative squared error from target after adding this group.
        scores = [sum(((counts[j] + (len(ids) if j == i else 0) - targets[j]) ** 2)
                      / targets[j] for j in range(3)) for i in range(3)]
        choice = min(range(3), key=lambda i: (scores[i], i))
        counts[choice] += len(ids)
        for cid in ids:
            assignment[cid] = SPLITS[choice]
    return assignment


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')


def run(raw, output, seed):
    conversations = json.loads((raw / 'conversations.json').read_text())
    by_conv = defaultdict(list)
    all_ids = set()
    headers = 0
    raw_count = 0
    for line in (raw / 'utterances.jsonl').open(encoding='utf-8'):
        u = json.loads(line)
        if u['id'] in all_ids or u['conversation_id'] not in conversations:
            raise ValueError('Duplicate utterance or unknown conversation')
        if type(u['meta']['comment_has_personal_attack']) is not bool:
            raise ValueError('Missing/non-boolean attack label')
        if not isinstance(u['timestamp'], (int, float)):
            raise ValueError('Missing/non-numeric timestamp')
        all_ids.add(u['id'])
        raw_count += 1
        # Drop bulky parse/toxicity fields; they never reach model inputs.
        u['meta'] = {key: u['meta'][key] for key in ('is_section_header', 'comment_has_personal_attack')}
        by_conv[u['conversation_id']].append(u)
    ordered = {}
    missing_parents = timestamp_inversions = 0
    for cid in sorted(conversations):
        seq, missing, inversions = order_messages(by_conv[cid])
        missing_parents += missing
        timestamp_inversions += inversions
        headers += sum(u['meta']['is_section_header'] for u in seq)
        ordered[cid] = [u for u in seq if not u['meta']['is_section_header']]
        if bool(any(u['meta']['comment_has_personal_attack'] for u in ordered[cid])) != conversations[cid]['conversation_has_personal_attack']:
            raise ValueError(f'Conversation/utterance labels disagree: {cid}')
    groups = build_groups(conversations, ordered)
    assignment = assign_splits(groups, seed)
    group_splits = defaultdict(set)
    for cid, group in groups.items():
        group_splits[group].add(assignment[cid])
    assert all(len(s) == 1 for s in group_splits.values())
    rows_by_k = {}
    audit = []
    exclusions = {}
    for k in PREFIXES:
        rows = []
        excluded = Counter()
        for cid in sorted(conversations):
            row, reason = make_example(cid, ordered[cid], k)
            if reason:
                excluded[reason] += 1
                continue
            row['split'] = assignment[cid]
            rows.append(row)
            seq = ordered[cid]
            attack_index = next((i for i, u in enumerate(seq) if u['meta']['comment_has_personal_attack']), None)
            audit.append({'conversation_id': cid, 'prefix_length': k,
                          'prefix_utterance_ids': [u['id'] for u in seq[:k]],
                          'continuation_messages': len(seq) - k,
                          'messages_until_first_attack': None if attack_index is None else attack_index - k + 1})
        rows_by_k[k] = rows
        exclusions[str(k)] = dict(excluded)
    common = set.intersection(*[{r['conversation_id'] for r in rows} for rows in rows_by_k.values()])
    stats = {}
    for k, rows in rows_by_k.items():
        stats[str(k)] = {}
        for split in SPLITS:
            selected = [r for r in rows if r['split'] == split]
            shared = [r for r in selected if r['conversation_id'] in common]
            write_jsonl(output / f'prefix_{k}' / f'{split}.jsonl', selected)
            write_jsonl(output / 'common' / f'prefix_{k}' / f'{split}.jsonl', shared)
            stats[str(k)][split] = {'total': len(selected), 'positive': sum(r['label'] for r in selected),
                                    'negative': sum(1-r['label'] for r in selected), 'common_total': len(shared)}
        # Independent output-level check: identical model inputs cannot cross splits.
        text_splits = defaultdict(set)
        for row in rows:
            text_splits[digest(row['text'].casefold())].add(row['split'])
        assert all(len(s) == 1 for s in text_splits.values())
    write_jsonl(output / 'audit' / 'examples.jsonl', audit)
    write_jsonl(output / 'audit' / 'splits.jsonl', [
        {'conversation_id': cid, 'group_id': groups[cid], 'split': assignment[cid],
         'page_id': conversations[cid]['page_id'], 'pair_id': conversations[cid]['pair_id'],
         'original_split': conversations[cid].get('split')}
        for cid in sorted(conversations)])
    summary = {'seed': seed, 'target_ratios': dict(zip(SPLITS, RATIOS)),
               'source_sha256': {name: hashlib.sha256((raw/name).read_bytes()).hexdigest()
                                 for name in ('conversations.json', 'utterances.jsonl')},
               'raw_conversations': len(conversations), 'raw_utterances': raw_count,
               'removed_section_headers': headers, 'external_parent_references': missing_parents,
               'reply_timestamp_inversions': timestamp_inversions,
               'ignored_self_replies': sum(u.get('reply-to') == u['id'] for seq in by_conv.values() for u in seq),
               'groups': len(set(groups.values())), 'largest_group': max(Counter(groups.values()).values()),
               'all_conversation_splits': dict(Counter(assignment.values())),
               'exclusions': exclusions, 'datasets': stats, 'common_conversations': len(common),
               'checks': {'group_disjointness': 'passed', 'identical_input_disjointness': 'passed',
                          'conversation_utterance_label_agreement': 'passed'}}
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True)+'\n')
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT/'data/raw/conversations-gone-awry-corpus')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'data/processed')
    parser.add_argument('--seed', type=int, default=175)
    args = parser.parse_args()
    run(args.raw_dir, args.output_dir, args.seed)
