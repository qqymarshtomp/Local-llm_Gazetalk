"""Duck-typed client for frozen v2's three-stage generator."""
from dataclasses import dataclass
from .common import digest
from .local_http import payload_for

@dataclass
class LocalResponse:
    text:str
    backend:str
    model:str
    cached:bool
    input_tokens:int | None
    output_tokens:int | None

class V2LocalClient:
    backend='self_hosted_llama_cpp'
    def __init__(self,journal,model,identity):
        self.journal=journal;self.model=model;self.identity=identity;self.index=0
        self.requests=[]
    def generate(self,system_prompt,user_prompt,max_tokens=1200,temperature=0.55,
                 bypass_cache=False,response_format=None,schema_version='six_turn_v1'):
        if not response_format or response_format.get('type')!='json_schema':
            raise ValueError('Frozen v2 must supply a stage-specific JSON schema.')
        self.index+=1
        schema=response_format['json_schema']['schema']
        seed=int(digest([self.identity,self.index,schema_version])[:8],16)%2147483647
        payload=payload_for(self.model,system_prompt,{},schema,seed,max_tokens,temperature)
        payload['messages'][1]['content']=user_prompt
        response,cached,rid=self.journal.call([self.identity,self.index,schema_version,bypass_cache],payload)
        usage=response.get('usage') or {}
        self.requests.append({'request_id':rid,'schema_version':schema_version,'attempt_index':self.index,
            'cached_replay':cached,'usage':usage,'sampling_temperature':temperature})
        return LocalResponse(response['choices'][0]['message']['content'],self.backend,self.model,cached,
                             usage.get('prompt_tokens'),usage.get('completion_tokens'))
