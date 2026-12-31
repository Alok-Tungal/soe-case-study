import csv,sys,json,math
from scipy.stats import ttest_rel
def evaluate(rows):
    ids=set();a=[];b=[];fail=0;traps=0
    for r in rows:
        k=r['operator_id'].strip()
        x,y=float(r['day1_unassisted']),float(r['day30_unassisted'])
        n,f=int(r['traps']),int(r['blind_acceptances'])
        if not k or k in ids or not (0<=x<=100 and 0<=y<=100 and n>0 and 0<=f<=n):
            raise ValueError('Invalid or duplicate paired operator record')
        ids.add(k);a.append(x);b.append(y);fail+=f;traps+=n
    if len(ids)<2 or len(set(y-x for x,y in zip(a,b)))<2:raise ValueError('Need paired data with nonzero variance')
    delta=(sum(b)-sum(a))/len(a)
    t,p=map(float,ttest_rel(b,a))
    if not math.isfinite(t+p):raise ValueError('Nonfinite statistic')
    return dict(pairs=len(ids),delta=delta,t=t,p=p,traps=traps,blind_acceptances=fail,criteria_met=delta>0 and p<.01 and fail==0,certified=False)
if __name__=='__main__':
    with open(sys.argv[1],encoding='utf-8-sig') as f:print(json.dumps(evaluate(csv.DictReader(f)),indent=2))
