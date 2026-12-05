import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


class BalancedInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT/'models/bert_tokenizer').exists():raise unittest.SkipTest('Local tokenizer unavailable')
        from transformers import AutoTokenizer
        cls.tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)

    def test_long_first_message_keeps_second(self):
        from enhanced_policy import retain_balanced
        first='[SPEAKER_1] '+('A long source discussion. '*500)
        second='[SPEAKER_2] I disagree with this interpretation.'
        result=retain_balanced(first+'\n[TURN]\n'+second,self.tokenizer)
        self.assertIn(second,result)
        self.assertLessEqual(len(self.tokenizer(result)['input_ids']),256)

    def test_both_long_messages_kept(self):
        from enhanced_policy import retain_balanced
        a='[SPEAKER_1] '+('The citation needs work. '*500)
        b='[SPEAKER_2] '+('Please explain your changes. '*500)
        result=retain_balanced(a+'\n[TURN]\n'+b,self.tokenizer)
        x,y=result.split('\n[TURN]\n')
        self.assertTrue(a.startswith(x));self.assertTrue(b.startswith(y))
        self.assertGreater(len(x),30);self.assertGreater(len(y),30)
        self.assertLessEqual(len(self.tokenizer(result)['input_ids']),256)

    def test_short_text_is_unchanged_and_invalid_turns_rejected(self):
        from enhanced_policy import retain_balanced
        short='[SPEAKER_1] Hello.\n[TURN]\n[SPEAKER_2] Hi.'
        self.assertEqual(retain_balanced(short,self.tokenizer),short)
        with self.assertRaises(ValueError):retain_balanced('one turn',self.tokenizer)


if __name__=='__main__':unittest.main()
