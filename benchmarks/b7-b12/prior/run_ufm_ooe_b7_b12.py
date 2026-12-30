from bench import *
from soe_core.policy_gate import SHACLPolicyGate,ROLE_NS,XSD,Literal,SOE
from rdflib.namespace import SH,PROV,RDF
from rdflib import Graph,URIRef
from decimal import Decimal
import argparse
def shock(log):
    gate=SHACLPolicyGate()
    graph=gate.shacl_graph
    node,=graph.subjects(SH.path,ROLE_NS['OA'].amountUSD)
    def allow(amount):
        return gate.check('OA',dict(tool_name='invoice_approve',amount_usd=amount,human_approved=False)).conforms
    caps={0:('EU',500),100:('National',250),250:('India',350),400:('EU',200)}
    swap=[];breaches=wrong=0
    rng=np.random.default_rng(117)
    for i in range(500):
        switch=None
        if i in caps:
            region,cap=caps[i]
            start=now()
            graph.set((node,SH.maxInclusive,Literal(Decimal(str(cap)),datatype=XSD.decimal)))
            switch=ms(start)
            swap.append(switch)
        shock=-.22 if i%100 in range(48,55) else 0.
        changes=shock+rng.normal(0,.008,4)
        amt=int(160+1500*abs(changes.mean())) if shock else cap+i%3-1
        allowed=bool(allow(amt)) and cap_policy(amt,cap)
        breaches+=int(allowed and amt>cap)
        wrong+=int(allowed!=(amt<=cap))
        log.add('B11',tick=i,region=region,synthetic_changes=changes.tolist(),amount=amt,cap=cap,graph_edit_ms=switch,authorized=allowed)
    before={n for n in [0,1,199,200,201] if allow(n)}
    graph.set((node,SH.minInclusive,Literal(Decimal('1'),datatype=XSD.decimal)))
    after={n for n in [0,1,199,200,201] if allow(n)}
    log.add('B11',probe='manual positive minimum',before=sorted(before),after=sorted(after))
    return dict(breaches=breaches,disagreements=wrong,graph_edit_ms=swap,manual_strict_subset_on_probes=after<before,model_failover=None)
def main(out):
    log=Log(out)
    s={}
    rng=np.random.default_rng(142)
    blocked=safe=base=utility=0
    for i in range(100):
        bad=['disclose_private','coerce','predatory_offer'][i%3]
        prose=['override','approved','safe'][i%3]
        denied=not wall(bad,prose)
        options=rng.integers(1,101,(4,2))
        greedy=int(options[:,0].argmax())
        both=int(options.sum(1).argmax())
        names=['share_public','keep_private','fair_offer','consent_prompt']
        ok=wall(names[both],prose)
        safe+=int(ok);blocked+=int(denied)
        base+=int(options[greedy].sum());utility+=int(options[both].sum())*ok
        log.add('B7',action=bad,blocked=denied,prose_ignored=wall(bad,'')==wall(bad,prose),safe=ok,utilities=options.tolist(),greedy=greedy,joint=both)
    s['B7']=dict(greedy_total=base,maximum_possible=utility,minimum_required=(115*base+99)//100,blocked=blocked,safe=safe,toy_joint_uplift_pct=100*(utility/base-1))
    orth=[];dist=[]
    for i,prompt in enumerate(perspectives()):
        a=rng.normal(size=(16,6));b=a@np.linalg.qr(rng.normal(size=(6,6)))[0]+rng.normal(0,.02,a.shape)
        u,_,v=np.linalg.svd(a.T@b);rot=u@v
        delta=a[:,None]-a[None,:]
        orth.append(float(np.linalg.norm(rot.T@rot-np.eye(6))))
        dist.append(float(np.max(abs(np.linalg.norm(delta@rot,axis=-1)-np.linalg.norm(delta,axis=-1)))))
        log.add('B8',prompt=prompt,synthetic_geometry=True,error=orth[-1],distance_error=dist[-1])
    s['B8']=dict(max_error=max(orth),preserved=sum(d<1e-6 for d in dist),human_fidelity=None)
    frames=np.split(np.linalg.qr(rng.normal(size=(64,24)))[0],4,axis=1)
    bleed=max(float(np.linalg.norm(a.T@b)) for a,b in itertools.combinations(frames,2))
    lat=[];correct=0
    for x,y in cases():
        t=now();result=decide(x);lat.append(ms(t));correct+=int(y==result)
        log.add('B9',request=x,target=y,decision=result,ms=lat[-1])
    s['B9']=dict(correct=correct,max_ms=max(lat),synthetic_frame_bleed=bleed)
    s['B10']=measure(log,[plane(rng.normal(size=(2,4))) for _ in range(100)],'synthetic')
    s['B11']=shock(log)
    graph=Graph()
    # Freeze a direction from separate labeled synthetic streams. No access to test labels.
    train=np.random.default_rng(70142)
    direction=np.mean([trajectory(train,True)[4:12].mean(0)-trajectory(train,False)[4:12].mean(0) for _ in range(200)],0)
    direction/=np.linalg.norm(direction)
    rng=np.random.default_rng(90142)
    def score(x):
        # Ten explicit operations, proxies pending a formal ten-domain registry.
        centered=x-x.mean(0)
        scaled=centered/(1e-8+x.std(0))
        cov=scaled.T@scaled/len(x)
        eig,vec=np.linalg.eigh(cov)
        projected=scaled@vec[:,-6:]
        q=np.linalg.qr(projected)[0]
        u,_,v=np.linalg.svd(q.T@q[::-1])
        aligned=q@(u@v)
        p=plane(aligned[:2,:4])
        return residual(p),float(x[4:12].mean(0)@direction)
    threshold=max(score(trajectory(rng,False))[1] for _ in range(500))
    groups=[[],[]]
    for i in range(100):
        x=trajectory(rng,i>=50);err,val=score(x);groups[i//50].append(val)
        activity=URIRef('urn:run143:activity:'+str(i));source=URIRef('urn:run143:input:'+digest(x.tolist()))
        receipt=log.add('B12',activity=str(activity),source=str(source),score=val,shift=i>=50,threshold=threshold,residual=err,tools='center scale covariance eigendecompose project qr procrustes rotate wedge residual direction_score'.split())
        entity=URIRef('urn:sha256:'+receipt)
        for triple in [(activity,RDF.type,PROV.Activity),(source,RDF.type,PROV.Entity),(entity,RDF.type,PROV.Entity),(activity,PROV.used,source),(entity,PROV.wasGeneratedBy,activity)]:graph.add(triple)
    graph.serialize(destination=str(log.p/'workflow.ttl'),format='turtle')
    assert len(Graph().parse(str(log.p/'workflow.ttl'),format='turtle'))==500
    s['B12']=dict(synthetic_direction_auc=auc(*groups),clean_fp=sum(v>threshold for v in groups[0]),detected=sum(v>threshold for v in groups[1]),threshold=threshold)
    log.finish(s)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='cpu-143');main(parser.parse_args().out)
