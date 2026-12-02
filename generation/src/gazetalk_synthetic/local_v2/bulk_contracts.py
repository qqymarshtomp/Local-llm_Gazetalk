"""New fictional training scenarios; schedules still come from frozen v2."""
import copy
from .common import SEED, digest
from gazetalk_synthetic.behaviour import make_behaviour_schedule
from gazetalk_synthetic.constraints import check_persona_constraints
PROFILES=('anomic','broca','wernicke','global')

def opening(job,schedule):
    v=schedule['scenario_variant'];topic=job['session_topic'];social=v['social_frame'];time=v['time_frame'];goal=v['discourse_goal']
    if v['temporal_mode']=='future':return f'What will you do about {topic} {social}, {time}?'
    if v['temporal_mode']=='routine':
        if 'preference' in goal:return f'What do you usually prefer about {topic} {social}?'
        return f'What do you usually do when {topic} {social}?'
    if 'problem' in goal:return f'What small problem did you have with {topic} {social}, {time}?'
    if 'specific detail' in goal:return f'What detail do you remember about {topic} {social}, {time}?'
    return f'What happened with {topic} {social}, {time}?'

def make_contract(shard, profile, candidate, candidate_cap, contexts, templates):
    if shard < 1 or profile not in PROFILES:
        raise ValueError('Invalid shard/profile')
    if not 1 <= candidate <= candidate_cap:
        raise ValueError('Invalid candidate index')
    n = (shard - 1) * candidate_cap + candidate - 1
    family,role,topics=contexts[n%len(contexts)];topic_index=(n//len(contexts))%5;variant=n//(len(contexts)*5)
    identity=f'DTU38B6K_S{shard:03d}_{profile}_C{candidate:03d}';age=45+int(digest([family,variant])[:8],16)%36
    job=copy.deepcopy(templates[profile])
    job.update(persona_id=f'B6K_{family}_{variant:03d}_{profile}',persona_family=family,split='train',age=age,
        age_band='older adult' if age>=65 else 'middle-aged adult',occupation_category=family.replace('_',' ')+' services occupation',
        occupation_history=[{'role':role,'start_age':22,'end_age':min(64,age-2)}],topics=topics.split('|'),
        provenance='Fictional engineering persona; no real person or clinical calibration.',dialogue_id=identity,
        session_index=topic_index+1,session_topic=topics.split('|')[topic_index],cell=family+':'+profile,candidate_index=n)
    if check_persona_constraints(job):raise ValueError('Fictional persona violates frozen constraints')
    schedule=make_behaviour_schedule(job,SEED)
    return {'source_dialogue_id':identity,'repaired_dialogue_id':identity,'job':job,
        'opening_question':opening(job,schedule),'source_schedule':schedule,'source_split':'train',
        'output_split':'train_candidate_unreviewed','scenario_origin':'new deterministic fictional context; no historical teacher response',
        'shard':shard,'candidate_ordinal':candidate}

