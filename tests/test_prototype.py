"""Input-policy, serving, and leakage-boundary checks for the prototype."""
import json
import sys
import threading
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from app import make_prefix,make_handler


class InputTests(unittest.TestCase):
    def test_local_speakers_and_links(self):
        result=make_prefix([{'speaker':'same','text':'  Hello https://example.com. '},
                            {'speaker':'same','text':'I do not agree!'}])
        self.assertEqual(result,'[SPEAKER_1] Hello [LINK].\n[TURN]\n[SPEAKER_1] I do not agree!')

    def test_bad_input(self):
        for messages in [None,[],[{},{}],[{'speaker':'A','text':' '},{'speaker':'B','text':'x'}],
                         [{'speaker':'A','text':3},{'speaker':'B','text':'x'}]]:
            with self.assertRaises(ValueError): make_prefix(messages)

    def test_token_policy_and_memberships(self):
        path=ROOT/'models/bert_tokenizer'
        if not path.exists(): self.skipTest('Tokenizer not downloaded')
        from transformers import AutoTokenizer
        from text_policy import retain_text,MAX_TOKENS
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        for text in ['Short text!', 'Uncharacteristically sophisticated! '*300, '你好！ '*300]:
            retained=retain_text(text,tokenizer)
            self.assertTrue(text.startswith(retained))
            self.assertLessEqual(len(tokenizer(retained)['input_ids']),MAX_TOKENS)
            self.assertEqual(retain_text(retained,tokenizer),retained)
        for split in ('train','val'):
            source=ROOT/'data/processed/prefix_2'/f'{split}.jsonl'
            final=ROOT/'data/final/prefix_2'/f'{split}.jsonl'
            if not final.exists(): continue
            before=[json.loads(x) for x in source.read_text().splitlines()]
            after=[json.loads(x) for x in final.read_text().splitlines()]
            self.assertEqual([(r['conversation_id'],r['label']) for r in before],
                             [(r['conversation_id'],r['label']) for r in after])
            for a,b in zip(before,after):
                self.assertTrue(a['text'].startswith(b['text']))
                self.assertLessEqual(len(tokenizer(b['text'])['input_ids']),MAX_TOKENS)


class HTTPTests(unittest.TestCase):
    def setUp(self):
        class Stub:
            def status(self): return {'bert_ready':False}
            def infer(self,messages): return {'retained_text':make_prefix(messages)}
        self.server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(Stub()))
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True)
        self.thread.start()
        self.url=f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.thread.join()

    def test_predict_and_validation(self):
        request=Request(self.url+'/api/predict',data=json.dumps({'messages':[
            {'speaker':'A','text':'Hello'},{'speaker':'B','text':'Hi'}]}).encode(),
            headers={'Content-Type':'application/json'})
        with urlopen(request) as response:
            self.assertIn('[TURN]',json.load(response)['retained_text'])
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.url+'/api/predict',data=b'[]'))
        self.assertEqual(error.exception.code,400)

    def test_cross_origin_and_missing_route(self):
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.url+'/api/predict',data=b'{}',headers={'Origin':'https://elsewhere.test'}))
        self.assertEqual(error.exception.code,403)
        with self.assertRaises(HTTPError) as error:
            urlopen(self.url+'/../../README.md')
        self.assertEqual(error.exception.code,404)


if __name__=='__main__': unittest.main()
