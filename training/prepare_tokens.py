"""Tokenize pre-split English SFT data with Gemma's completion-only mask."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

BASE_MODEL = 'google/gemma-4-E4B-it'
REVISION = 'ee0ef6023621cff504d758262d4e04895a5af4a2'
SEED = 20261028
SPLITS = ('train', 'validation', 'test')
PROFILES = ('anomic', 'broca', 'wernicke', 'global')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def model_fingerprint(model_dir):
    paths = sorted(path for path in model_dir.iterdir()
                   if path.is_file() and (path.name in ('config.json', 'chat_template.jinja')
                   or path.name.startswith('tokenizer')))
    if not any(path.name == 'config.json' for path in paths):
        raise ValueError('The model directory must contain config.json.')
    return {path.name: sha(path) for path in paths}


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def encode_row(tokenizer, row):
    prompt = row.get('prompt')
    completion = row.get('completion')
    if not prompt or not isinstance(completion, list) or len(completion) != 1:
        raise ValueError('Expected prompt messages and exactly one completion message.')
    target = completion[0]
    if prompt[-1]['role'] != 'user' or target['role'] != 'assistant' or not target['content'].strip():
        raise ValueError('The prompt must end in a user turn and the completion must be a patient reply.')

    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(
        prompt + completion, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not full.startswith(prefix):
        raise ValueError('The generation template differs from the completed-chat prefix.')
    prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    ids = tokenizer(full, add_special_tokens=False)['input_ids']
    boundary = len(prefix_ids)
    target_ids = ids[boundary:]
    if ids[:boundary] != prefix_ids or not target_ids:
        raise ValueError('The tokenizer did not preserve the prompt/completion boundary.')
    if tokenizer.decode(target_ids, skip_special_tokens=True).strip() != target['content'].strip():
        raise ValueError('The supervised tokens do not decode to the final patient reply.')
    if len(ids) > 512:
        raise ValueError('Sequence exceeds the 512-token limit.')
    return {
        'input_ids': ids,
        'attention_mask': [1] * len(ids),
        'labels': [-100] * boundary + target_ids,
        'prompt_length': boundary,
    }


def select_contexts(validation_rows, indices_path):
    indices = rows(indices_path)
    if len(indices) != len(validation_rows):
        raise ValueError('The validation indices must align with the validation rows.')
    rng = random.Random(SEED)
    selected = []
    for profile in PROFILES:
        candidates = sorted(
            ((index, row) for index, row in zip(indices, validation_rows)
             if index['profile'] == profile and index['target_patient_turn'] == 1),
            key=lambda item: item[0]['sample_id'],
        )
        if len(candidates) < 10:
            raise ValueError(f'Ten first-patient-turn contexts are needed for {profile}.')
        for index, row in rng.sample(candidates, 10):
            selected.append({
                'sample_id': index['sample_id'],
                'dialogue_id': index['dialogue_id'],
                'profile': profile,
                'prompt': row['prompt'],
                'reference': row['completion'][0]['content'],
            })
    return selected


def prepare(model_dir, data_dir, output, validation_indices):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        raise ValueError('Gemma tokenizer has no padding token.')
    tokenizer.padding_side = 'right'
    report = {
        'stage': 'completed', 'model_fingerprint': model_fingerprint(model_dir),
        'completion_only_loss': True, 'truncation': False, 'packing': False, 'splits': {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.tokenize-', dir=output.parent) as temp:
        staging = Path(temp) / 'prepared'
        staging.mkdir()
        for split in SPLITS:
            source = data_dir / f'{split}.jsonl'
            dest = staging / source.name
            data = rows(source)
            if not data:
                raise ValueError(f'{source} must contain at least one row.')
            lengths = []
            supervised = 0
            with dest.open('w', encoding='utf-8') as stream:
                for line, row in enumerate(data, 1):
                    try:
                        encoded = encode_row(tokenizer, row)
                    except (KeyError, TypeError, ValueError, IndexError) as error:
                        raise ValueError(f'{source.name} row {line}: {error}') from error
                    length = len(encoded['input_ids'])
                    lengths.append(length)
                    supervised += length - encoded['prompt_length']
                    stream.write(json.dumps(encoded, separators=(',', ':')) + '\n')
            report['splits'][split] = {
                'rows': len(data), 'source_sha256': sha(source), 'tokenized_sha256': sha(dest),
                'maximum_length': max(lengths), 'supervised_tokens': supervised,
            }
            if split == 'validation' and validation_indices:
                selection = staging / 'validation_generation_selection.json'
                selection.write_text(json.dumps(select_contexts(data, validation_indices),
                                                  ensure_ascii=False, indent=2), encoding='utf-8')
                report['generation_selection_sha256'] = sha(selection)
        (staging / 'tokenization_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--validation-indices', type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('Choose an output directory that does not exist.')
    prepare(args.model_dir, args.data_dir, args.output_dir, args.validation_indices)


if __name__ == '__main__':
    main()
