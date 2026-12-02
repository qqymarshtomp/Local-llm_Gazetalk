"""Shared deterministic text metrics. No clinical labels inferred from readability."""
import re,math,statistics
TOKEN_RE=re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?",re.UNICODE)
VERSION='patient_text_shared_v1'
def tokens(text):return [m.group().lower().replace('’',"'") for m in TOKEN_RE.finditer(text)]
def token_spans(text):return [{'id':i,'text':m.group(),'start':m.start(),'end':m.end()} for i,m in enumerate(TOKEN_RE.finditer(text))]
def safe_rate(n,d):return n/d if d else None
def mattr(ws,k):return statistics.mean(len(set(ws[i:i+k]))/k for i in range(len(ws)-k+1)) if len(ws)>=k else None
def measure(texts):
    ws=[w for t in texts for w in tokens(t)];n=len(ws);turns=len(texts)
    sentences=sum(max(1,len(re.findall(r'[.!?]+',t))) for t in texts if tokens(t))
    filler=sum(w in {'um','uh'} for w in ws)
    repeated=sum(a==b for t in texts for a,b in zip(tokens(t),tokens(t)[1:]))
    cues=sum(len(re.findall(r'\b(?:i mean|i meant|sorry|actually|rather)\b',t,re.I)) for t in texts)
    return {'measurement_version':VERSION,'patient_turns':turns,'patient_words':n,
        'ttr':safe_rate(len(set(ws)),n),'mattr_5':mattr(ws,5),'mattr_20':mattr(ws,20),
        'mlu_words':safe_rate(n,turns),'lix':(n/sentences+100*sum(len(w)>6 for w in ws)/n) if n and sentences else None,
        'filler_per_100_words':100*filler/n if n else None,
        'adjacent_repetition_per_100_words':100*repeated/n if n else None,
        'explicit_repair_cue_per_100_words':100*cues/n if n else None,
        'repair_cue_is_not_confirmed_self_repair':True}
def quantile(values,q):
    x=sorted(v for v in values if isinstance(v,(int,float)) and math.isfinite(v))
    if not x:return None
    pos=(len(x)-1)*q;lo=int(pos);hi=min(lo+1,len(x)-1)
    return x[lo]+(x[hi]-x[lo])*(pos-lo)
def describe(values):
    x=[v for v in values if isinstance(v,(int,float)) and math.isfinite(v)]
    return {'n':len(x),'mean':statistics.mean(x) if x else None,'median':quantile(x,.5),'q25':quantile(x,.25),'q75':quantile(x,.75),'minimum':min(x) if x else None,'maximum':max(x) if x else None}
def ks_distance(a,b):
    a=sorted(a);b=sorted(b)
    if not a or not b:return None
    import bisect
    return max(abs(bisect.bisect_right(a,x)/len(a)-bisect.bisect_right(b,x)/len(b)) for x in set(a+b))
def wasserstein(a,b):
    a=sorted(a);b=sorted(b)
    if not a or not b:return None
    import bisect
    xx=sorted(set(a+b));return sum((y-x)*abs(bisect.bisect_right(a,x)/len(a)-bisect.bisect_right(b,x)/len(b)) for x,y in zip(xx,xx[1:]))
FEATURES=['ttr','mattr_5','mattr_20','mlu_words','lix','filler_per_100_words','adjacent_repetition_per_100_words','explicit_repair_cue_per_100_words']
def task_for(contract):
    v=contract['source_schedule'].get('scenario_variant',{});mode=v.get('temporal_mode','unknown')
    goal=v.get('discourse_goal','unknown')
    if mode=='past':family='personal_event_recount'
    elif mode=='future':family='future_planning'
    elif 'prefer' in goal or 'enjoy' in goal:family='personal_preference'
    else:family='habitual_activity'
    return {'task_id':'v2_'+mode+'_'+re.sub(r'\W+','_',goal).strip('_'),'task_family':family,
        'task_source':'frozen scenario temporal_mode/discourse_goal; no outcome-based relabeling'}

def weighted_describe(points):
    points=[(x,w) for x,w in points if isinstance(x,(int,float)) and math.isfinite(x) and w>0]
    total=sum(w for _,w in points)
    if not total:return {'n_points':0,'mean':None,'median':None,'q25':None,'q75':None}
    def q(p):
        c=0
        for x,w in sorted(points):
            c+=w/total
            if c>=p:return x
        return max(x for x,_ in points)
    return {'n_points':len(points),'mean':sum(x*w for x,w in points)/total,'median':q(.5),'q25':q(.25),'q75':q(.75),
        'minimum':min(x for x,_ in points),'maximum':max(x for x,_ in points),'weighting':'equal synthetic target, then equal reference participant within target; points are not independent'}
def weighted_distances(a,b):
    def norm(points):
        z={}
        for x,w in points:
            if x is not None and w>0:z[x]=z.get(x,0)+w
        s=sum(z.values());return {x:w/s for x,w in z.items()} if s else {}
    aa,bb=norm(a),norm(b)
    if not aa or not bb:return None,None
    xx=sorted(set(aa)|set(bb));ca=cb=ks=area=0
    for i,x in enumerate(xx):
        ca+=aa.get(x,0);cb+=bb.get(x,0);ks=max(ks,abs(ca-cb))
        if i+1<len(xx):area+=(xx[i+1]-x)*abs(ca-cb)
    return ks,area
