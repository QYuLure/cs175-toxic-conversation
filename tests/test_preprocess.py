import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from preprocess import clean_text, order_messages, make_example, build_groups, assign_splits


def message(uid, text='Hello', attack=False, parent=None, time=1, speaker='Alice'):
    return {'id': uid, 'text': text, 'speaker': speaker, 'timestamp': time,
            'reply-to': parent, 'meta': {'comment_has_personal_attack': attack, 'is_section_header': False}}


class PreprocessingTests(unittest.TestCase):
    def test_preserve_negation_punctuation(self):
        self.assertEqual(clean_text("  I don't agree!\nwiki_link  "), "I don't agree! [LINK]")
        self.assertEqual(clean_text('See https://example.org/test.'), 'See [LINK].')

    def test_reply_order_overrides_inverted_timestamp(self):
        seq, _, inversions = order_messages([message('b', parent='a', time=1), message('a', time=2)])
        self.assertEqual([u['id'] for u in seq], ['a', 'b'])
        self.assertEqual(inversions, 1)

    def test_external_and_self_parent(self):
        seq, missing, _ = order_messages([message('b', parent='b', time=2), message('a', parent='outside')])
        self.assertEqual([u['id'] for u in seq], ['a', 'b'])
        self.assertEqual(missing, 1)

    def test_cycle_rejected(self):
        with self.assertRaises(ValueError):
            order_messages([message('a', parent='b'), message('b', parent='a')])

    def test_future_attack_only_is_target(self):
        seq = [message('a', 'I disagree.'), message('b', 'Why?', speaker='Bob'), message('c', 'FUTURE_SECRET', True)]
        row, reason = make_example('c1', seq, 2)
        self.assertIsNone(reason)
        self.assertEqual(row['label'], 1)
        self.assertNotIn('FUTURE_SECRET', row['text'])
        self.assertNotIn('Alice', row['text'])
        self.assertEqual(set(row), {'conversation_id', 'prefix_length', 'text', 'label'})
        seq[0]['meta']['comment_has_personal_attack'] = True
        self.assertEqual(make_example('c1', seq, 2)[1], 'attack_in_prefix')

    def test_no_continuation_and_negative(self):
        seq = [message(str(i)) for i in range(3)]
        self.assertEqual(make_example('c', seq, 3)[1], 'no_continuation')
        self.assertEqual(make_example('c', seq, 2)[0]['label'], 0)

    def test_transitive_leakage_groups(self):
        convs = {'a': {'page_id': 1, 'pair_id': 'b'}, 'b': {'page_id': 2, 'pair_id': 'a'},
                 'c': {'page_id': 2, 'pair_id': 'c'}, 'd': {'page_id': 3, 'pair_id': 'd'}}
        seqs = {k: [message('1', k), message('2', k)] for k in convs}
        seqs['d'] = seqs['c']  # Duplicate content links d to c, then b and a.
        groups = build_groups(convs, seqs)
        self.assertEqual(len(set(groups.values())), 1)
        self.assertEqual(len(set(assign_splits(groups, 175).values())), 1)

    def test_deterministic_split_and_all_partitions(self):
        groups = {str(i): str(i//2) for i in range(100)}
        first = assign_splits(groups, 175)
        self.assertEqual(first, assign_splits(groups, 175))
        self.assertEqual(set(first.values()), {'train', 'val', 'test'})
        for i in range(0, 100, 2):
            self.assertEqual(first[str(i)], first[str(i+1)])


if __name__ == '__main__':
    unittest.main()
