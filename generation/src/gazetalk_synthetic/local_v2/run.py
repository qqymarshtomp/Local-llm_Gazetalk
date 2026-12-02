"""Generate a balanced v2 batch with a loopback llama.cpp server."""

import argparse
from collections import Counter
import json
from pathlib import Path
import traceback

from gazetalk_synthetic.planning import load_personas

from . import preflight_adapter
from .bulk_contracts import PROFILES, make_contract
from .common import digest, install_boundary_fix, write
from .local_http import LocalJournal, RunStop, endpoint_parts
from .plan_preflight import PreflightGate
from .v2_client import V2LocalClient


def read_inputs(contexts_path, templates_path):
    payload = json.loads(contexts_path.read_text(encoding='utf-8'))
    if not isinstance(payload, list) or not payload:
        raise ValueError('Provide a nonempty array of activity families.')
    contexts = []
    for row in payload:
        if not isinstance(row, list) or len(row) != 3 or not all(isinstance(item, str) for item in row):
            raise ValueError('Each activity family needs a family ID, occupation, and pipe-separated topics.')
        if any(not item.strip() for item in row) or len(row[2].split('|')) != 5:
            raise ValueError('Each activity family needs five topics.')
        if any(not topic.strip() for topic in row[2].split('|')):
            raise ValueError('Activity topics must be nonempty.')
        contexts.append(row)
    personas = load_personas(templates_path)
    templates = {row['profile']: row for row in personas}
    if set(templates) != set(PROFILES) or len(personas) != len(PROFILES):
        raise ValueError('Supply one persona template for each of the four profiles.')
    return contexts, templates


def append(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    stream.flush()


def generate_batch(args, contexts, templates):
    install_boundary_fix()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    runtime = {'served_model_name': args.model, 'model_revision': args.model_revision}
    journal = LocalJournal(out/'requests.sqlite3', args.endpoint, runtime, out,
                           args.max_requests, args.max_seconds)
    counts, failures = Counter(), Counter()
    seen = set()
    stop_reason = None
    try:
        with (out/'dialogues.jsonl').open('x', encoding='utf-8') as dialogues, \
             (out/'traces.jsonl').open('x', encoding='utf-8') as traces, \
             (out/'failures.jsonl').open('x', encoding='utf-8') as errors:
            for candidate in range(1, args.max_candidates_per_profile + 1):
                for profile in PROFILES:
                    if counts[profile] >= args.per_profile:
                        continue
                    contract = make_contract(args.shard, profile, candidate,
                                             args.max_candidates_per_profile, contexts, templates)
                    identity = contract['source_dialogue_id']
                    client = V2LocalClient(journal, args.model, identity)
                    gate = PreflightGate(journal, contract)
                    try:
                        result = preflight_adapter.generate(client, contract, gate)
                        record = result['record']
                        dialogue = json.loads(record['text'])['dialogue']
                        key = digest([' '.join(t['utterance'].casefold().split()) for t in dialogue])
                        if key in seen:
                            raise ValueError('Normalized duplicate dialogue in this batch.')
                        seen.add(key)
                        append(traces, result['trace'])
                        append(dialogues, record)
                        counts[profile] += 1
                    except (ValueError, RunStop) as error:
                        append(errors, {'dialogue_id': identity, 'profile': profile,
                                        'error': str(error), 'requests': client.requests,
                                        'traceback': traceback.format_exc()})
                        failures[profile] += 1
                        if isinstance(error, RunStop):
                            raise
                if all(counts[profile] == args.per_profile for profile in PROFILES):
                    break
    except RunStop as error:
        stop_reason = str(error)
    except BaseException as error:
        stop_reason = f'{type(error).__name__}: {error}'
        raise
    finally:
        journal.close()
        completed = all(counts[profile] == args.per_profile for profile in PROFILES)
        summary = {
            'completed': completed, 'target_per_profile': args.per_profile,
            'generated': dict(counts), 'failed_candidates': dict(failures), 'runtime': runtime,
            'stop_reason': stop_reason or (None if completed else 'candidate pool exhausted'),
        }
        write(out/'summary.json', summary)
    return 0 if completed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contexts', type=Path, required=True)
    parser.add_argument('--persona-templates', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8080/v1')
    parser.add_argument('--model')
    parser.add_argument('--model-revision')
    parser.add_argument('--shard', type=int, default=1)
    parser.add_argument('--per-profile', type=int, default=25)
    parser.add_argument('--max-candidates-per-profile', type=int, default=125)
    parser.add_argument('--max-requests', type=int, default=25000)
    parser.add_argument('--max-seconds', type=int, default=25200)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if min(args.shard, args.per_profile, args.max_requests, args.max_seconds) <= 0:
        parser.error('Shard, quota, and request/time limits must be positive.')
    if args.max_candidates_per_profile < args.per_profile:
        parser.error('Candidate cap must be at least as large as the per-profile quota.')
    contexts, templates = read_inputs(args.contexts, args.persona_templates)
    if args.dry_run:
        for profile in PROFILES:
            contract = make_contract(args.shard, profile, 1, args.max_candidates_per_profile, contexts, templates)
            print(json.dumps(contract, ensure_ascii=False))
        return 0
    if not args.model or args.output_dir is None:
        parser.error('Set --model and --output-dir for inference.')
    if args.output_dir.exists():
        parser.error('Choose a new output directory for this batch.')
    endpoint_parts(args.endpoint)
    return generate_batch(args, contexts, templates)


if __name__ == '__main__':
    raise SystemExit(main())
