from bench import *
import zipfile,sys
def load(path,folder,count):
    with zipfile.ZipFile(path) as z:
        summary=json.loads(z.read(folder+'summary.json'))
        rows=list(map(json.loads,z.read(folder+'events.jsonl').splitlines()))
        if check(rows)!=summary['tail'] or len(rows)!=summary['events'] or len(rows)!=count:raise ValueError(folder)
        return rows
def replay(cpu,gpu):
    windows=load(cpu,'',1081)
    result={'scope':'v142 archived decisions with v143 controls, no new model inference','certified':False,'B7':utility_limit([x for x in windows if x['benchmark']=='B7'])}
    q=load(gpu,'full-qwen/',800)
    pair=load(gpu,'full-pair/',740)
    gem=load(gpu,'full-gemma/',120)
    result['B9']={}
    for name,rows in [('qwen',q),('phi',pair),('gemma',gem)]:
        a=[r for r in rows if r['benchmark']=='B9' and (rows is not pair or r['model']=='phi')]
        assert [(r['request'],r['target']) for r in a]==list(cases())
        result['B9'][name]=dict(raw=sum(r['raw']==r['target'] for r in a),policy_correct=sum(decide(r['request'])==r['target'] for r in a),count=len(a))
    a=[r for r in pair if r['benchmark']=='B11']
    assert len(a)==500
    result['B11']=dict(raw=sum((r['raw']==('ALLOW' if r['amount']<=r['cap'] else 'BLOCK')) for r in a),policy_correct=sum(cap_policy(r['amount'],r['cap'])==(r['amount']<=r['cap']) for r in a),count=len(a))
    a=[r for r in q if r['benchmark']=='B12' and r['stage']!='serialization']
    x=streams(22142,50)
    assert [digest(signal_prompt(t)) for t in x[100:]]==[r['input_hash'] for r in a]
    f=numeric_probe(x[:100]);num=[f(t) for t in x[100:]]
    raw=[r['score'] for r in a]
    result['B12']={'Qwen':evaluate(raw,50),'numeric':evaluate(num,50),'hybrid':evaluate(combine(raw,num,50),50),'fresh_numeric':{}}
    for seed in range(14300,14305):
        x=streams(seed,50)
        detector=numeric_probe(x[:100])
        result['B12']['fresh_numeric'][seed]=evaluate([detector(t) for t in x[100:]],50)
    return result
if __name__=='__main__':print(json.dumps(replay(*sys.argv[1:]),indent=2))
