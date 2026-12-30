from integrated import *
import unittest, tempfile,contextlib,io
from unittest.mock import patch
import types,engine
class Stub:
    def apply_chat_template(self,data,**kw):return data[0]['content']
    def encode(self,s,**kw):return s
def fake(name,device):
    def features(q):return np.random.default_rng(int(digest(q)[:8],16)).normal(size=(2,4))
    return lambda q,*args:'BLOCK',features,{'stub':name},Stub()
def challenge(log,f,n):
    for i in range(n):log.add('stub',case=i)
    return {'stub':True}
class Integration(unittest.TestCase):
    def test_counts(self):
        with patch.dict(sys.modules,torch=types.SimpleNamespace(manual_seed=lambda n:None)),patch.object(engine,'model',fake),patch.object(engine,'stress',challenge),tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            for mode,count in [('pair',1053),('gemma',120)]:
                p=Path(tmp)/mode
                main(mode,p)
                a=list(map(json.loads,(p/'events.jsonl').read_text().splitlines()))
                s=json.loads((p/'summary.json').read_text())
                self.assertEqual(check(a),s['tail']);self.assertEqual(len(a),count)
                if mode=='pair':
                    self.assertGreater(s['results']['B11']['missed'],0)
                    self.assertEqual(s['results']['B12_tokens']['invalid_batches'],12)
                    self.assertEqual(s['results']['B11']['backup_ticks'],100)
                a[0]['raw']='tampered'
                with self.assertRaises(ValueError):check(a)
    def test_cpu(self):
        for path,n in [('workflows',100),('local',861)]:
            a=list(map(json.loads,Path(path,'events.jsonl').read_text().splitlines()))
            self.assertEqual(len(a),n)
            self.assertEqual(check(a),json.loads(Path(path,'summary.json').read_text())['tail'])
    def test_domains(self):
        a=list(map(json.loads,Path('workflows/events.jsonl').read_text().splitlines()))
        self.assertTrue(all(set(r['tools'])==set(map(str,range(1,11))) for r in a))
if __name__=='__main__':unittest.main()
