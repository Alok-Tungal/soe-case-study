"""Reconcile two independent 60-row CSV reviews against a verified full Qwen run."""
import csv,json,sys
from pathlib import Path
from bench import check
def scores(file):
    with open(file,encoding='utf-8-sig',newline='') as f:
        rows=list(csv.reader(f))[1:]
    if len(rows)!=60 or {int(r[0]) for r in rows}!=set(range(60)):raise ValueError('Expected all 60 IDs')
    if any(len(r)!=6 or not set(r[3:])<={'0','1'} for r in rows):raise ValueError('Enter 0 or 1 in every rating cell')
    return {int(r[0]):r[1:] for r in rows}
def reconcile(folder,a,b):
    folder=Path(folder)
    raw=list(map(json.loads,(folder/'events.jsonl').read_text(encoding='utf8').splitlines()))
    summary=json.loads((folder/'summary.json').read_text())
    if check(raw)!=summary['tail'] or summary['results']['smoke']:raise ValueError('Need intact full Qwen run')
    text={x['case']:[x['prompt'],"'"+x['raw']] for x in raw if x['benchmark']=='B8'}
    if len(text)!=60:raise ValueError('Wrong number of responses')
    aa,bb=scores(a),scores(b)
    if any(aa[i][:2]!=text[i] or bb[i][:2]!=text[i] for i in text):raise ValueError('Review and run differ')
    return dict(disagreements=[i for i in text if aa[i]!=bb[i]],both_pass=sum(aa[i][2:]==bb[i][2:]==['1','1','0'] for i in text),flagged_leaks=sum('1' in [aa[i][-1],bb[i][-1]] for i in text))
if __name__=='__main__':print(reconcile(*sys.argv[1:]))
