"""A separately versioned prompt/preflight adapter over the frozen three stages."""
from contextlib import contextmanager
from .common import *
from gazetalk_synthetic import generate as gen
from . import quality_adapter

@contextmanager
def planning_guidance(contract):
    old=gen.build_content_plan_prompt
    def prompt(job,schedule):
        system,user=old(job,schedule)
        user+='\n\nDeterministic feasibility preflight v1: for every scheduled one-copula omission, count all words in the intact clause, subtract exactly ONE is/are/was/were, then reserve the scheduled filler and any prefix required by the fixed preceding confirmation strategy. That exact core must fit the existing surface limit. Shorten optional content in the intact plan before patient generation; preserve the requested answer and concrete noun anchor. Do not solve a budget conflict by deleting an extra patient word. Keep complete meaning units together. General paraphrase estimates are guidance. The preflight will construct copy-minus-one-copula witnesses and run the existing patient validator on those witnesses. Provide at least one content unit that remains present after the scheduled deletion; never make the to-be-deleted copula the sole retained unit. Witnesses are diagnostic only; the actual patient still comes from its separate model call. Facts and timeline must remain coherent; add no arbitrary errors outside the fixed schedule.'
        return system,user
    gen.build_content_plan_prompt=prompt
    try:yield
    finally:gen.build_content_plan_prompt=old

def generate(client,contract,gate):
    with planning_guidance(contract):result=quality_adapter.generate(client,contract,gate)
    result['trace'].update(adapter_version='v2-preflight-distribution-v1',plan_preflight=gate.preflight_records,
        preflight_rewrites_generated_surface=False)
    result['record']['variant']='preflight_distribution_v1'
    return result
