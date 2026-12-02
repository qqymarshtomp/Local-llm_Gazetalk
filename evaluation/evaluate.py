"""Measure dialogue text and apply the four-profile 0–5 evaluation rubric."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from discourse_metrics import FEATURES, describe, measure
import hybrid_rubric as rubric

VIEWS = ('blind', 'observable')


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def cases(path):
    seen = set()
    for record in read_jsonl(path):
        identifier, profile = record['dialogue_id'], record['profile']
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError(f'Provide a unique dialogue_id for each dialogue: {identifier!r}')
        seen.add(identifier)
        if profile not in rubric.BRIEFS:
            raise ValueError(f'Unknown profile: {profile!r}')
        if 'dialogue' in record:
            dialogue = record['dialogue']
        else:
            dialogue = json.loads(record['text'])['dialogue']
        if [turn['speaker'] for turn in dialogue] != ['therapist', 'patient'] * 3:
            raise ValueError(f'{identifier}: expected three alternating therapist/patient pairs.')
        utterances = [turn['utterance'] for turn in dialogue]
        if any(not isinstance(text, str) or not text.strip() for text in utterances):
            raise ValueError(f'{identifier}: each turn must have an utterance.')
        yield {
            'id': identifier, 'profile': profile,
            'turns': [{'turn': i + 1, 'question': utterances[2*i], 'reply': utterances[2*i+1], 'events': []}
                      for i in range(3)],
        }
    if not seen:
        raise ValueError('The dialogue file is empty.')


def corpus_statistics(dialogues):
    results = [
        {'dialogue_id': case['id'], 'profile': case['profile'],
         **measure([turn['reply'] for turn in case['turns']])}
        for case in dialogues
    ]
    grouped = defaultdict(list)
    for result in results:
        grouped[result['profile']].append(result)
    metrics = ['patient_words', *FEATURES]
    return {
        'dialogues': results,
        'by_profile': {
            profile: {'dialogues': len(rows),
                      'metrics': {metric: describe([row[metric] for row in rows]) for metric in metrics}}
            for profile, rows in sorted(grouped.items())
        },
    }


def prepare_requests(dialogues, per_profile=None, seed=2026102711):
    if per_profile is not None:
        from random import Random

        rng = Random(seed)
        groups = defaultdict(list)
        for case in dialogues:
            groups[case['profile']].append(case)
        dialogues = []
        for profile in rubric.BRIEFS:
            population = sorted(groups[profile], key=lambda case: case['id'])
            if len(population) < per_profile:
                raise ValueError(f'{profile}: need at least {per_profile} dialogues to sample.')
            dialogues.extend(rng.sample(population, per_profile))
        rng.shuffle(dialogues)
    return [
        {'dialogue_id': case['id'], 'view': view, 'system': rubric.prompt(view),
         'input': rubric.state(case, view), 'schema': rubric.schema(view)}
        for case in dialogues for view in VIEWS
    ]


def assess_requests(requests_path, endpoint, model, key_env, timeout):
    """Send only the system prompt and visible view to a caller-selected endpoint."""
    import os
    from urllib.request import Request, urlopen

    headers = {'Content-Type': 'application/json'}
    if key_env:
        headers['Authorization'] = f'Bearer {os.environ[key_env]}'
    for request in json.loads(requests_path.read_text(encoding='utf-8')):
        view = request['view']
        payload = {
            'model': model,
            'messages': [
                {'role': 'system', 'content': request['system']},
                {'role': 'user', 'content': json.dumps(request['input'], ensure_ascii=False)},
            ],
            'response_format': {'type': 'json_schema', 'json_schema': {
                'name': f'gazetalk_{view}', 'schema': request['schema'],
            }},
        }
        http_request = Request(endpoint, json.dumps(payload).encode('utf-8'), headers, method='POST')
        with urlopen(http_request, timeout=timeout) as response:
            result = json.load(response)
        assessment = json.loads(result['choices'][0]['message']['content'])
        validate_json(assessment, request['schema'])
        yield {'dialogue_id': request['dialogue_id'], 'view': view, 'assessment': assessment}


def validate_json(value, schema, path='$'):
    """Validate the JSON Schema subset used by the preserved scoring rubrics."""
    types = {'object': dict, 'array': list, 'integer': int, 'string': str, 'null': type(None)}
    expected = schema['type']
    expected = [expected] if isinstance(expected, str) else expected
    if type(value) not in [types[kind] for kind in expected]:
        raise ValueError(f'{path}: wrong JSON type.')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{path}: invalid enum value.')
    if isinstance(value, dict):
        properties = schema['properties']
        if set(schema['required']) - value.keys() or value.keys() - properties.keys():
            raise ValueError(f'{path}: missing or extra properties.')
        for name, child in value.items():
            validate_json(child, properties[name], f'{path}.{name}')
    elif isinstance(value, list):
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', float('inf')):
            raise ValueError(f'{path}: array length out of range.')
        for i, child in enumerate(value):
            validate_json(child, schema['items'], f'{path}[{i}]')
    elif isinstance(value, str):
        if not schema.get('minLength', 0) <= len(value) <= schema.get('maxLength', float('inf')):
            raise ValueError(f'{path}: string length out of range.')
    elif type(value) is int:
        if not schema.get('minimum', -float('inf')) <= value <= schema.get('maximum', float('inf')):
            raise ValueError(f'{path}: integer out of range.')


def score(dialogues, assessments_path):
    grouped = defaultdict(dict)
    for row in read_jsonl(assessments_path):
        identifier, view = row['dialogue_id'], row['view']
        if identifier not in dialogues or view not in VIEWS or view in grouped[identifier]:
            raise ValueError(f'Unexpected or duplicate assessment: {identifier} / {view}')
        grouped[identifier][view] = {'assessment': row['assessment']}

    scored = []
    by_profile = defaultdict(list)
    for identifier, views in grouped.items():
        if set(views) != set(VIEWS):
            raise ValueError(f'{identifier}: both assessment views are required.')
        case = dialogues[identifier]
        issues = [f'{view}:{issue}' for view in VIEWS
                  for issue in rubric.verify(views[view]['assessment'], case, view, validate_json)]
        result = rubric.compose(case, views, issues)
        scored.append(result)
        by_profile[case['profile']].append(result)
    if not scored:
        raise ValueError('The assessment file is empty.')
    summary = {}
    for profile, results in sorted(by_profile.items()):
        valid = [item['overall'] for item in results if item['overall'] is not None]
        numeric = [item['score'] for item in valid if item['score'] is not None]
        summary[profile] = {
            'reviewed': len(results), 'failed_integrity': len(results) - len(valid),
            'number_with_score': len(numeric), 'mean_score': mean(numeric) if numeric else None,
            'mean_coverage': mean(item['coverage'] for item in valid) if valid else None,
        }
    return {'rubric': rubric.VERSION, 'scores': scored, 'by_profile': summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('stats', 'prepare', 'score'):
        command = commands.add_parser(name)
        command.add_argument('--dialogues', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
        if name == 'prepare':
            command.add_argument('--per-profile', type=int)
            command.add_argument('--seed', type=int, default=2026102711)
        if name == 'score':
            command.add_argument('--assessments', type=Path, required=True)
    judge = commands.add_parser('judge')
    judge.add_argument('--requests', type=Path, required=True)
    judge.add_argument('--endpoint', required=True)
    judge.add_argument('--model', required=True)
    judge.add_argument('--key-env')
    judge.add_argument('--timeout', type=float, default=120)
    judge.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'judge':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            for assessment in assess_requests(args.requests, args.endpoint, args.model, args.key_env, args.timeout):
                stream.write(json.dumps(assessment, ensure_ascii=False) + '\n')
                stream.flush()
        return
    dialogues = list(cases(args.dialogues))
    if args.command == 'stats':
        result = corpus_statistics(dialogues)
    elif args.command == 'prepare':
        if args.per_profile is not None and args.per_profile < 1:
            parser.error('--per-profile must be positive')
        result = prepare_requests(dialogues, args.per_profile, args.seed)
    else:
        result = score({case['id']: case for case in dialogues}, args.assessments)
    write_json(args.output, result)


if __name__ == '__main__':
    main()
