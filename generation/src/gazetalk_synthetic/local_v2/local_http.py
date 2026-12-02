"""Self-hosted transport: literal loopback only, no public API fallback or redirects."""
import http.client, json, sqlite3, time
from urllib.parse import urlsplit
from .common import digest,validate_json

class RunStop(BaseException):
    """Escapes frozen v2's validator retry loop; transport failures never resample."""
    pass

def endpoint_parts(url):
    p=urlsplit(url)
    if p.scheme!='http' or p.hostname not in ('127.0.0.1','::1') or p.username or p.password:
        raise ValueError('Only an unauthenticated literal loopback HTTP endpoint is permitted')
    if p.path!='/v1' or p.query or p.fragment:raise ValueError('Endpoint must end exactly in /v1')
    return p.hostname,p.port or 80

def http_json(endpoint,method,path,payload=None):
    host,port=endpoint_parts(endpoint)
    connection=http.client.HTTPConnection(host,port,timeout=900)
    try:
        encoded=None if payload is None else json.dumps(payload,ensure_ascii=False,allow_nan=False).encode()
        connection.request(method,'/v1'+path,body=encoded,headers={'Content-Type':'application/json'})
        response=connection.getresponse(); raw=response.read(8*1024*1024+1)
        if len(raw)>8*1024*1024:raise RuntimeError('Self-hosted response exceeded journal size limit')
        return response.status,raw.decode('utf-8')
    finally:connection.close()

def response_schema(payload):
    fmt=payload.get('response_format')
    if fmt is None:return None
    if fmt.get('type')!='json_schema' or 'schema' in fmt:
        raise ValueError('Pinned chat endpoint requires response_format.json_schema.schema')
    wrapper=fmt.get('json_schema',{})
    schema=wrapper.get('schema')
    if not isinstance(schema,dict) or not schema:
        raise ValueError('Missing/empty nested schema would silently allow any JSON object')
    return schema

def check_typed_response(response,schema):
    if schema is not None:
        content=response['choices'][0]['message']['content']
        validate_json(json.loads(content),schema)

class LocalJournal:
    def __init__(self,path,endpoint,runtime,out_dir=None,max_requests=1000,max_seconds=21600):
        endpoint_parts(endpoint);self.endpoint=endpoint;self.runtime=runtime
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, identity_json TEXT NOT NULL, payload_json TEXT NOT NULL, runtime_json TEXT NOT NULL, state TEXT NOT NULL, created REAL NOT NULL, elapsed REAL, http_status INTEGER, response_json TEXT, error TEXT)')
        self.db.commit()
        self.out_dir=out_dir;self.started=time.monotonic()
        self.max_requests=max_requests;self.max_seconds=max_seconds;self.fatal=None

    def call(self,identity,payload):
        if self.fatal:raise RunStop(self.fatal)
        schema=response_schema(payload)
        fingerprint={'identity':identity,'payload':payload,'endpoint':self.endpoint,'runtime':self.runtime}
        rid=digest(fingerprint)
        old=self.db.execute('SELECT state,response_json FROM requests WHERE id=?',(rid,)).fetchone()
        if old:
            if old[0]!='complete':raise RunStop('Unsettled/failed request retained; inspect journal before any explicit rerun: '+rid)
            response=json.loads(old[1]);check_typed_response(response,schema)
            return response,True,rid
        count=self.db.execute('SELECT COUNT(*) FROM requests').fetchone()[0]
        if count>=self.max_requests or time.monotonic()-self.started>=self.max_seconds:
            raise RunStop('Predeclared request or inference-time limit reached; partial outputs retained.')
        started=time.time()
        self.db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?,NULL,NULL,NULL,NULL)',
                        (rid,json.dumps(identity),json.dumps(payload,ensure_ascii=False),json.dumps(self.runtime),'pending',started))
        self.db.commit()
        try:
            status,raw=http_json(self.endpoint,'POST','/chat/completions',payload)
            self.db.execute('UPDATE requests SET elapsed=?,http_status=?,response_json=? WHERE id=?',(time.time()-started,status,raw,rid))
            self.db.commit()
            if status!=200:raise RuntimeError('Self-hosted HTTP status '+str(status)+'; raw response retained')
            response=json.loads(raw)
            if response.get('model')!=payload['model']:raise RuntimeError('Self-hosted returned model alias mismatch')
            choices=response.get('choices') or []
            if len(choices)!=1 or choices[0].get('finish_reason')!='stop':
                raise RuntimeError('Incomplete self-hosted output; no automatic retry')
            msg=choices[0].get('message',{})
            if msg.get('refusal') or not isinstance(msg.get('content'),str) or not msg['content'].strip():
                raise RuntimeError('Empty/refused self-hosted output; raw response retained')
            # A 200/stop response is not enough: the exact promised fields must hold.
            # Protocol failures escape v2's semantic-validator retry loop.
            check_typed_response(response,schema)
            self.db.execute('UPDATE requests SET state=? WHERE id=?',('complete',rid));self.db.commit()
            return response,False,rid
        except Exception as exc:
            self.db.execute('UPDATE requests SET state=?,elapsed=?,error=? WHERE id=?',('error',time.time()-started,type(exc).__name__+': '+str(exc),rid))
            self.db.commit();self.fatal=type(exc).__name__+': '+str(exc)
            raise RunStop(self.fatal) from exc

    def close(self):self.db.close()

def payload_for(model,prompt,case,schema,seed,max_tokens=2400,temperature=0.2):
    # Fixed v0.6.0 chat parser reads json_schema.schema. The flattened form
    # documented in its README actually becomes an unconstrained JSON object.
    if not isinstance(schema,dict) or not schema:raise ValueError('A nonempty schema is required')
    return {'model':model,'messages':[
        {'role':'system','content':prompt},
        {'role':'user','content':json.dumps(case,ensure_ascii=False)}],
        'response_format':{'type':'json_schema','json_schema':{
            'name':'aphasia_structured_v2','strict':True,'schema':schema}},
        'chat_template_kwargs':{'enable_thinking':False},'reasoning_effort':'none',
        'temperature':temperature,'top_p':0.8,'top_k':20,'min_p':0.0,
        'presence_penalty':0.0,'repeat_penalty':1.0,'seed':seed,'max_tokens':max_tokens}

