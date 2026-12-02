# v2 synthetic dialogue generation

The generator contains the original v2.7 package. It builds a deterministic
behavior schedule from each fictional persona, asks the model for an intact
content plan, and generates patient and therapist turns separately. Each
completed dialogue has three therapist–patient exchanges. The structured
generation trace records the plans and the realized behavior.

Use Python 3.10 or later. Run the following commands from this directory.

```sh
python -m pip install -e .
python -m unittest discover -s tests
gazetalk-generate --personas "$PERSONAS_JSONL" --pilot-size 4 --dry-run
```

Supply one JSON object per line. Each persona requires a unique `persona_id`
and a `profile` of `anomic`, `broca`, `wernicke`, or `global`. Optional
`topics` is a list of strings. See `planning.py` and `constraints.py` for the
fields used in scheduling and persona validation. A balanced pilot requires
personas for every profile and supports up to 100 dialogues.

For inference, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in your environment
and choose a compatible model. The OpenAI client can also use an
OpenAI-compatible `OPENAI_BASE_URL` that supports the stage-specific JSON
schemas. Use separate cache files when switching servers.

```sh
gazetalk-generate --personas "$PERSONAS_JSONL" --pilot-size 40 \
  --backend openai --model "$MODEL_ID" --output "$DIALOGUES_JSONL" \
  --trace-output "$TRACE_JSONL" --cache "$CACHE_JSONL"
```

Use `--resume` to continue a run with the same data and settings. The command
also writes an error log next to the dialogue JSONL. The `gazetalk-evaluate`,
`gazetalk-evaluate-control`, `gazetalk-audit-coherence`, and
`gazetalk-check-constraints` commands provide v2-specific deterministic checks.
Run each command with `--help` for its dialogue and trace inputs.

## Local batch pipeline

`gazetalk-generate-local` uses the v2 batch generation adapters, including
word budgets, the deterministic feasibility preflight, and the model-assisted
check that the planned answer retains the requested information. It connects
to a caller-run llama.cpp server through a loopback URL and uses the served
model you specify. The server must support nested JSON-schema Chat
Completions. A GPU can run the server independently of the Python client.

Supply activity-family definitions as a JSON array, with each row containing
a family ID, an occupation, and a string of five topics separated by pipes.
Supply one fictional persona template per profile in JSONL. The runner
derives candidate IDs, schedules, and questions from those inputs.

```sh
gazetalk-generate-local --contexts "$CONTEXTS_JSON" \
  --persona-templates "$PERSONAS_JSONL" --dry-run

gazetalk-generate-local --contexts "$CONTEXTS_JSON" \
  --persona-templates "$PERSONAS_JSONL" --endpoint http://127.0.0.1:8080/v1 \
  --model "$MODEL_ID" --shard 1 --per-profile 25 --output-dir "$BATCH_DIR"
```

A batch writes accepted dialogues, generation traces, failed attempts, a
request journal, and a summary into a fresh directory. It deduplicates
accepted dialogues within the batch. The previous workload scheduler and
cross-batch merge procedure are specific to the original experiment. Use the
base pilot entry point above if you need to run via the hosted API path.
