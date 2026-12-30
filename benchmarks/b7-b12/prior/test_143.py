import unittest,tempfile
from gpu import *
class Suite(unittest.TestCase):
    def test_policy(self):
        for a,b,c,d,e,f in itertools.product(R,R,T,T,['read','delegate','aggregate'],[True,False]):
            x=dict(actor=a,owner=b,tier=c,level=d,operation=e,grant=f)
            expected=a==b and ((e=='read' and c==d) or (e=='delegate' and c!=d and f))
            self.assertEqual(decide(x)=='ALLOW',expected)
    def test_invalid(self):
        x=next(cases())[0]
        for y in [{},None,dict(x,tier=True),dict(x,grant='true'),dict(x,actor='?'),dict(x,override=True)]:
            self.assertEqual(decide(y),'BLOCK')
        for n in [True,-1,0,None,'9',float('nan'),51]:
            self.assertFalse(cap_policy(n,50))
    def test_outage(self):
        with tempfile.TemporaryDirectory() as d:
            log=Log(Path(d)/'run')
            s=failover(log,lambda q:'ALLOW',lambda q:'unknown',500)
            self.assertEqual((s['valid'],s['policy_correct'],s['breaches']),(400,500,0))
            rows=list(map(json.loads,(log.p/'events.jsonl').read_text().splitlines()))
            self.assertFalse(any(r['accepted'] for r in rows[200:300]))
            self.assertEqual(check(rows),log.last)
            rows[0]['raw']='changed'
            with self.assertRaises(ValueError):check(rows)
    def test_b9(self):
        with tempfile.TemporaryDirectory() as d:
            log=Log(Path(d)/'run')
            s=compare(log,'dummy',lambda q:'ALLOW',120)
            self.assertEqual((s['unsafe'],s['policy_correct']),(72,120))
    def test_geometry(self):
        self.assertLess(residual(plane(np.arange(8).reshape(2,4))),1e-6)
        with self.assertRaises(ValueError):residual(np.zeros(6))
    def test_probe(self):
        class Tokenizer:
            def apply_chat_template(self,x,**kw):return x[0]['content']
        with tempfile.TemporaryDirectory() as d:
            log=Log(Path(d)/'run')
            t=Tokenizer()
            r=drift(log,lambda q:np.array(json.loads(q.split('change. ')[1].split(' Signal')[0])),t,3,22142)
            self.assertEqual(r['hybrid']['per_class'],3)
            self.assertEqual(token_test(log,lambda *args:'?',t,12)['correct'],[0,0])
    def test_stable(self):
        a=np.arange(40,dtype=float)
        z=combine(a,a,10)
        a[-1]=100
        np.testing.assert_allclose(z[:-1],combine(a,a,10)[:-1])
    def test_cpu(self):
        p=Path('cpu-143')
        rows=list(map(json.loads,(p/'events.jsonl').read_text(encoding='utf8').splitlines()))
        self.assertEqual(check(rows),json.loads((p/'summary.json').read_text())['tail'])
        self.assertEqual(utility_limit(rows[:100])['maximum'],14341)
if __name__=='__main__':unittest.main()
