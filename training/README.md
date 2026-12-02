# English Gemma 4 E4B LoRA

Run on Linux with Python 3.10 or later and one visible BF16-capable CUDA GPU.
The original experiment used an A100 40 GB. Install the pinned training
libraries in a virtual environment.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
hf download google/gemma-4-E4B-it \
  --revision ee0ef6023621cff504d758262d4e04895a5af4a2 --local-dir "$MODEL_DIR"
```

Supply `train.jsonl`, `validation.jsonl`, and `test.jsonl` in
`$SFT_DIR`. Keep all turns from a dialogue in the same split. Each row has
a `prompt` array of chat messages ending in a `user` message and a
`completion` array containing only the final `assistant` patient reply.
The tokenizer verifies the chat boundary, masks all prompt and padding labels,
and rejects rows exceeding 512 tokens.

```sh
python prepare_tokens.py --model-dir "$MODEL_DIR" --data-dir "$SFT_DIR" \
  --output-dir "$TOKENIZED_DIR"
python train_lora.py --model-dir "$MODEL_DIR" --tokenized-dir "$TOKENIZED_DIR" \
  --output-dir "$RUN_DIR"
```

The script trains one epoch with LoRA rank 16, alpha 32, dropout 0.05, learning
rate 5e-5, effective batch size 16, and 3% warmup. It selects the checkpoint
by validation loss and evaluates the test split after checkpoint selection.
It saves the adapter under `$RUN_DIR/final_adapter`. A trainer checkpoint
in that run can be passed explicitly with `--resume-checkpoint`.

For the optional paired-generation evaluation, pass `--validation-indices`
to tokenization. This JSONL must align with the validation rows and have
`sample_id`, `dialogue_id`, `profile`, and `target_patient_turn` fields.
The script selects ten first-patient-turn contexts per profile with a fixed
seed. The training entry point runs the same prompts before and after tuning.
