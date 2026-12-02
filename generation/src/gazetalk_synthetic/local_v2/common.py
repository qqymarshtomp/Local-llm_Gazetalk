"""Portable orchestration; inference only inside an allocated DTU A100 40GB job."""
from pathlib import Path
import hashlib
import json
import math

SEED=20260926
VERSION='v2.7.0-qwen38-bulk6000-20261017'

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');t.replace(p)
def jsonl(p,rr):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rr))
def validate_json(value,schema,path='$'):
    """Check every JSON Schema keyword used by the frozen v2 and review schemas."""
    tp=schema.get('type');allowed=tp if isinstance(tp,list) else [tp]
    matches={'object':type(value) is dict,'array':type(value) is list,
        'string':type(value) is str,'integer':type(value) is int,'boolean':type(value) is bool,
        'null':value is None,'number':type(value) in (int,float)}
    if tp is not None and not any(matches.get(t,False) for t in allowed):
        raise ValueError(path+': JSON type mismatch')
    if isinstance(value,float) and not math.isfinite(value):raise ValueError(path+': nonfinite number')
    if 'enum' in schema and value not in schema['enum']:raise ValueError(path+': enum mismatch')
    if type(value) is dict:
        missing=set(schema.get('required',[]))-set(value)
        if missing:raise ValueError(path+': missing required fields '+','.join(sorted(missing)))
        properties=schema.get('properties',{})
        if schema.get('additionalProperties') is False and set(value)-set(properties):
            raise ValueError(path+': unexpected fields '+','.join(sorted(set(value)-set(properties))))
        for k,v in value.items():
            if k in properties:validate_json(v,properties[k],path+'.'+k)
    if type(value) is list:
        if len(value)<schema.get('minItems',0) or len(value)>schema.get('maxItems',10**9):
            raise ValueError(path+': array length mismatch')
        for i,v in enumerate(value):
            if 'items' in schema:validate_json(v,schema['items'],path+'['+str(i)+']')
    if type(value) is str:
        if len(value)<schema.get('minLength',0) or len(value)>schema.get('maxLength',10**9):
            raise ValueError(path+': string length mismatch')
    if type(value) in (int,float):
        if value<schema.get('minimum',-math.inf) or value>schema.get('maximum',math.inf):
            raise ValueError(path+': numeric range mismatch')
def install_boundary_fix():
    from gazetalk_synthetic import controlled_schema as cs
    if getattr(cs,'_experiment_boundary_fix',False):return
    original=cs._contains_content_unit
    def contains(text,unit):
        if not unit:return False
        if cs._content_stems(unit):return original(text,unit)
        a,b=cs.WORD_RE.findall(text.lower()),cs.WORD_RE.findall(unit.lower())
        return bool(b) and any(a[i:i+len(b)]==b for i in range(len(a)-len(b)+1))
    cs._contains_content_unit=contains;cs._experiment_boundary_fix=True
