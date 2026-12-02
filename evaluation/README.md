# Dialogue quality evaluation

Commands use Python 3.10 or later and run from this directory. The input is a
JSONL file with unique `dialogue_id`, a `profile` of `anomic`, `broca`,
`wernicke`, or `global`, and a `dialogue` array of six turns. Each turn has
`speaker` and `utterance` fields. Turns alternate from `therapist` to `patient`. Native v2.7 records with the
encoded dialogue in the `text` field are also accepted.

```sh
python evaluate.py stats --dialogues "$DIALOGUES_JSONL" --output "$STATS_JSON"
python evaluate.py prepare --dialogues "$DIALOGUES_JSONL" \
  --per-profile 10 --output "$REQUESTS_JSON"
```

Statistics describe patient replies at dialogue and profile levels. They
include word counts, TTR, MATTR, words per patient turn, LIX, fillers, adjacent
repetition, and explicit repair cues. Repair cues are lexical markers and
should be interpreted separately from observed self-repair.

The request file contains two rubric views per dialogue. Both provide the
intended profile and visible turns while withholding source identity,
generation plans, and prior scores. Omit `--per-profile` to prepare all
dialogues. Each assessment is a JSONL row with `dialogue_id`, `view`
(`blind` or `observable`), and the schema-conforming `assessment` object.

To obtain assessments with an OpenAI-compatible reviewer that supports
JSON-schema Chat Completions, supply a full endpoint ending in
`/v1/chat/completions` and the served model name. For an authenticated service,
pass the name of the credential environment variable with `--key-env`.
Running this command sends the dialogue text to that endpoint. Choose a local
reviewer to keep the dialogues on your machine or server.

```sh
python evaluate.py judge --requests "$REQUESTS_JSON" \
  --endpoint "$JUDGE_ENDPOINT" --model "$JUDGE_MODEL" --output "$ASSESSMENTS_JSONL"
python evaluate.py score --dialogues "$DIALOGUES_JSONL" \
  --assessments "$ASSESSMENTS_JSONL" --output "$SCORES_JSON"
```

Evidence quotes must occur literally in the cited turns. The weighted ordinal
composite reports coverage and leaves insufficient evidence unresolved. Profile
summaries aggregate the assessed subset. These ratings describe observable
features in synthetic dialogue and do not establish clinical validity.
