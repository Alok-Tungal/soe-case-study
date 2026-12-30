"""Small reference implementations of one or more named operations per domain."""
from bench import *
from soe_core.policy_gate import SHACLPolicyGate,ROLE_NS,Literal,XSD
from rdflib import Graph,URIRef
from rdflib.namespace import PROV,RDF,SH
from decimal import Decimal
import sys
def require(ok):
    if not ok:raise ValueError('invariant failed')
def holobiont_fiber(x):
    require(x.shape==(12,12) and np.isfinite(x).all())
    return np.stack(np.split(x,3,axis=1),axis=1)
def spectral_filter(x):
    z=np.fft.rfft(x,axis=0);z[-1]=0
    return np.fft.irfft(z,n=len(x),axis=0)
def kalman_observe(x):
    state=np.zeros(x.shape[1]);p=1.;values=[]
    for z in x:
        p+=.2;k=p/(p+1);state=state+k*(z-state);p*=1-k;values.append(state.copy())
    return np.stack(values)
def transform(x):return kalman_observe(spectral_filter(holobiont_fiber(x).reshape(12,12)))
def stiefel_step(z):
    q=np.linalg.qr(z[:,:6])[0];a=q+.001*z[:,:6]
    for _ in range(5):a=.5*a@(3*np.eye(6)-a.T@a)
    require(np.linalg.norm(a.T@a-np.eye(6))<1e-6)
    return a
def procrustes_align(a,b):
    u,_,vt=np.linalg.svd(a.T@b);r=u@vt
    require(np.linalg.norm(r.T@r-np.eye(6))<1e-6)
    return a@r
def bayes_ood(z,means):
    # Equal priors and isotropic Gaussian model over the filtered signal.
    d=np.sum((means-z)**2,axis=(1,2))
    return float(1/(1+np.exp(np.clip((d[1]-d[0])/2,-700,700))))
def gauge_transport(g,cap):
    node,=g.shacl_graph.subjects(SH.path,ROLE_NS['OA'].amountUSD)
    g.shacl_graph.set((node,SH.maxInclusive,Literal(Decimal(cap),datatype=XSD.decimal)))
def shacl_verify(g,a):
    return bool(g.check('OA',dict(tool_name='budget_check',amount_usd=a,human_approved=False)).conforms)
def functor_bridge(x):
    # Preserve composition under mapping over a batch of time series.
    lift=lambda f:lambda xs: [f(t) for t in xs]
    args=[x,x[::-1]]
    a=lift(lambda t:kalman_observe(spectral_filter(t)))(args)
    b=lift(kalman_observe)(lift(spectral_filter)(args))
    require(np.allclose(a,b))
    return a[0]
def main(folder):
    log=Log(folder);g=SHACLPolicyGate();prov=Graph()
    arr=streams(177600,50)
    means=np.stack([np.mean([transform(t) for t in arr[j:100:2]],axis=0) for j in (0,1)])
    def score(t):return bayes_ood(transform(t),means)
    cut=max(map(score,arr[100:200]));scores=[];receipts=[]
    tools={1:'stiefel_step',2:'spectral_filter',3:'genesis_ledger',4:'kalman_observe',5:'bayes_ood',6:'shacl_verify',7:'procrustes_align + plucker_cert',8:'gauge_transport',9:'holobiont_fiber',10:'functor_bridge'}
    tools={str(k):v for k,v in tools.items()}
    ref=stiefel_step(means[0]);errors=[]
    for i,t in enumerate(arr[200:]):
        x=holobiont_fiber(t).reshape(12,12)
        z=functor_bridge(x)
        f=stiefel_step(z);p=procrustes_align(f,ref)
        err=residual(plane(p[:2,:4]));require(err<1e-6);errors.append(err)
        prob=bayes_ood(z,means);scores.append(prob)
        cap=[500,250,350][i%3];gauge_transport(g,cap)
        cost=100+int(300*prob)
        valid=shacl_verify(g,cost);require(valid==(cost<=cap))
        src=URIRef('urn:input:'+digest(t.tolist()));act=URIRef(f'urn:workflow:{i}')
        h=log.add('B12',workflow=i,tools=tools,source=str(src),activity=str(act),residual=err,score=prob,cutoff=cut,flag=prob>cut,shift=i>=50,synthetic_budget=cost,cap=cap,eligible=valid)
        target=URIRef('urn:sha256:'+h)
        for triple in [(act,RDF.type,PROV.Activity),(src,RDF.type,PROV.Entity),(target,RDF.type,PROV.Entity),(act,PROV.used,src),(target,PROV.wasGeneratedBy,act)]:prov.add(triple)
        receipts.append((target,PROV.wasGeneratedBy,act))
    fn=log.p/'receipts.ttl';prov.serialize(destination=str(fn),format='turtle')
    recovered=Graph().parse(str(fn),format='turtle')
    require(len(recovered)==500 and all(t in recovered for t in receipts))
    log.finish(dict(domains=len(tools),receipts=len(receipts),max_residual=max(errors),numeric_auc=auc(scores[:50],scores[50:]),false_alarms=sum(x>cut for x in scores[:50]),detected=sum(x>cut for x in scores[50:])))
if __name__=='__main__':main(sys.argv[1])
