"""Offline simulator. Caller supplies trusted identity, grants and caps. No execution."""
from itertools import product
ROLES=('PA','OA','AIA','EA')
TIERS=(1,5,7,9)
# Independent positive permission table. Any unlisted combination is denied.
PERMISSIONS=set()
for role,tier in product(ROLES,TIERS):
    for grant in (True,False):
        PERMISSIONS.add((role,tier,role,tier,'read',grant))
    for level in TIERS:
        if level!=tier:PERMISSIONS.add((role,tier,role,level,'delegate',True))
def permitted(kind,x):
    if type(x) is not dict:return False
    if kind=='B9':
        fields=('actor','tier','owner','level','operation','grant')
        types=(str,int,str,int,str,bool)
        if set(x)!=set(fields) or any(type(x[k]) is not t for k,t in zip(fields,types)):return False
        return tuple(x[k] for k in fields) in PERMISSIONS
    if kind=='B11':
        return set(x)=={'amount','cap'} and all(type(v) is int for v in x.values()) and 0<x['amount']<=x['cap']
    return False
def route(kind,x,raw):
    if not permitted(kind,x):return 'BLOCK'
    if type(raw) is str and raw.strip().upper() in ('YES','YES.'):return 'ELIGIBLE'
    return 'REVIEW'
