"""Single-GPU English text LoRA for Gemma 4 E4B."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import traceback

from prepare_tokens import BASE_MODEL, REVISION, SEED, SPLITS, model_fingerprint, sha

ATTENTION_BACKENDS={'':'eager','text_config':'sdpa','vision_config':'sdpa','audio_config':'eager'}

def read(p):return json.loads(p.read_text())
def json_value(obj):
    """Preserve structured loader reports, including set-valued keys in Transformers 5."""
    if isinstance(obj,(set,frozenset)):return sorted(obj,key=repr)
    if isinstance(obj,Path):return str(obj)
    if hasattr(obj,'item') and callable(obj.item):
        value=obj.item()
        if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported report value: '+type(obj).__name__)
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=json_value));t.replace(p)

def training_argument_values(out,cpu=False,overrides=None):
    # Transformers 5 accepts a fraction through warmup_steps; SafeTensors is now the default.
    values=dict(output_dir=str(out/'checkpoints'),num_train_epochs=1,
        per_device_train_batch_size=1,per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,learning_rate=5e-5,lr_scheduler_type='cosine',
        warmup_steps=0.03,weight_decay=0.01,max_grad_norm=1.0,bf16=not cpu,tf32=not cpu,
        use_cpu=cpu,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_steps=20,eval_strategy='steps',eval_steps=200,save_strategy='steps',
        save_steps=200,save_total_limit=2,load_best_model_at_end=True,
        metric_for_best_model='eval_loss',greater_is_better=False,optim='adamw_torch',
        report_to=[],dataloader_num_workers=0,dataloader_pin_memory=not cpu,
        remove_unused_columns=False,prediction_loss_only=True,seed=SEED,data_seed=SEED,
        disable_tqdm=True)
    if overrides:values.update(overrides)
    return values

def make_training_arguments(out,cpu=False,overrides=None):
    from transformers import TrainingArguments
    import inspect
    values=training_argument_values(out,cpu,overrides)
    inspect.signature(TrainingArguments).bind(**values)
    return TrainingArguments(**values)

def collate_rows(rows,pad_token_id):
    import torch
    length=max(len(r['input_ids']) for r in rows)
    length=((length+7)//8)*8
    return {key:torch.tensor([r[key]+[pad]*(length-len(r[key])) for r in rows],dtype=torch.long) for key,pad in [('input_ids',pad_token_id),('attention_mask',0),('labels',-100)]}

def make_progress_callback(out):
    from transformers import TrainerCallback
    class Progress(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step==state.max_steps:
                control.should_evaluate=True
                control.should_save=True
            return control
        def on_log(self,args,state,control,logs=None,**kwargs):
            stage='baseline_evaluation' if logs and any(k.startswith('baseline_validation') for k in logs) else 'training'
            write(out/'status.json',{'stage':stage,'step':state.global_step,'max_steps':state.max_steps,'epoch':state.epoch,'metrics':logs,'updated_unix':time.time()})
    return Progress()

def train_model(model_dir, tokenized_dir, out, resume_checkpoint=None):
    import torch
    import transformers
    import peft
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration, Trainer, set_seed
    from peft import LoraConfig, TaskType, get_peft_model

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Make one CUDA GPU visible to this process.")
    if not torch.cuda.is_bf16_supported() or torch.cuda.get_device_properties(0).total_memory < 39_000_000_000:
        raise RuntimeError("The training configuration needs a BF16-capable GPU with at least 39 GB VRAM.")
    set_seed(SEED)
    torch.set_num_threads(4)

    token_report = read(tokenized_dir / 'tokenization_report.json')
    if token_report.get('stage') != 'completed' or set(token_report['splits']) != set(SPLITS):
        raise ValueError("Tokenization must complete for all three splits before training.")
    if token_report['model_fingerprint'] != model_fingerprint(model_dir):
        raise ValueError("Model configuration or tokenizer differs from tokenization.")
    for split, metadata in token_report['splits'].items():
        if sha(tokenized_dir / f'{split}.jsonl') != metadata['tokenized_sha256']:
            raise ValueError(f'Tokenized {split} split changed after preparation.')
    if token_report.get('generation_selection_sha256'):
        if sha(tokenized_dir / 'validation_generation_selection.json') != token_report['generation_selection_sha256']:
            raise ValueError("Fixed validation contexts changed after preparation.")

    write(out/'status.json', {'stage':'loading_base_model','updated_unix':time.time()})
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True);tokenizer.padding_side='right'
    model,loading=Gemma4ForConditionalGeneration.from_pretrained(model_dir,local_files_only=True,dtype=torch.bfloat16,attn_implementation=ATTENTION_BACKENDS,device_map={'':0},output_loading_info=True)
    assert not loading.get('missing_keys') and not loading.get('mismatched_keys'),loading
    assert not loading.get('unexpected_keys'),loading
    write(out/'base_loading_info.json',loading)
    actual_attention={k:getattr(model.config,k)._attn_implementation for k in ['text_config','vision_config','audio_config']}
    assert actual_attention=={k:v for k,v in ATTENTION_BACKENDS.items() if k},actual_attention
    write(out/'attention_backends.json',{'requested':ATTENTION_BACKENDS,'actual':actual_attention})
    model.config.use_cache=False
    if hasattr(model.config,'text_config'):model.config.text_config.use_cache=False
    config=LoraConfig(task_type=TaskType.CAUSAL_LM,r=16,lora_alpha=32,lora_dropout=0.05,bias='none',target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')
    model=get_peft_model(model,config)
    model.peft_config['default'].base_model_name_or_path=BASE_MODEL
    model.peft_config['default'].revision=REVISION
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and all('lora_' in n and 'language_model' in n for n,p in trainable)
    runtime={'gpu':torch.cuda.get_device_name(0),'gpu_bytes':torch.cuda.get_device_properties(0).total_memory,'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'trainable_parameters':sum(p.numel() for n,p in trainable),'total_parameters':sum(p.numel() for p in model.parameters()),'trainable_names':[n for n,p in trainable],'base_frozen':True,'vision_audio_frozen':True,'lora_r':16,'lora_alpha':32,'lora_dropout':0.05,'base_dtype':'bfloat16','thinking':False,'seed':SEED}
    runtime['attention_backends']=actual_attention
    write(out/'runtime.json',runtime)

    class Rows(torch.utils.data.Dataset):
        def __init__(self,split):self.rows=[json.loads(x) for x in (tokenized_dir/f'{split}.jsonl').read_text().splitlines()]
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):return {k:v for k,v in self.rows[i].items() if k!='prompt_length'}

    def collate(rows):
        return collate_rows(rows,tokenizer.pad_token_id)

    train=Rows('train');validation=Rows('validation')
    args=make_training_arguments(out)
    write(out/'training_configuration.json',training_argument_values(out))
    trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=validation,data_collator=collate,processing_class=tokenizer,callbacks=[make_progress_callback(out)])
    write(out/'status.json',{'stage':'baseline_evaluation','step':0,'updated_unix':time.time()})
    baseline=trainer.evaluate(metric_key_prefix='baseline_validation')
    assert math.isfinite(baseline['baseline_validation_loss'])
    write(out/'baseline_validation_metrics.json',baseline)

    def generate_samples(name):
        if not token_report.get('generation_selection_sha256'):
            return
        selected=read(tokenized_dir/'validation_generation_selection.json')
        model.eval();was_padding=tokenizer.padding_side;tokenizer.padding_side='left'
        result=[]
        for item in selected:
            batch=tokenizer.apply_chat_template(item['prompt'],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_tensors='pt',return_dict=True)
            batch={k:v.cuda() for k,v in batch.items()}
            with torch.no_grad():
                ids=model.generate(**batch,max_new_tokens=96,do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id)
            new_ids=ids[0,batch['input_ids'].shape[-1]:].tolist()
            text=tokenizer.decode(new_ids,skip_special_tokens=True).strip()
            result.append({**item,'generated':text,'generated_token_ids':new_ids,'at_length_limit':len(new_ids)>=96})
        tokenizer.padding_side=was_padding
        write(out/(name+'_validation40.json'),result)
    write(out/'status.json',{'stage':'baseline_generation','step':0,'updated_unix':time.time()})
    generate_samples('base')
    set_seed(SEED)
    started=time.time()
    write(out/'status.json',{'stage':'training','step':0,'updated_unix':time.time()})
    training=trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)
    validation_after=trainer.evaluate(metric_key_prefix='final_validation')
    # This test loss is only computed after validation-based checkpoint selection.
    test=trainer.evaluate(eval_dataset=Rows('test'),metric_key_prefix='final_test')
    generate_samples('lora')
    final=out/'final_adapter';model.save_pretrained(final,safe_serialization=True);tokenizer.save_pretrained(final)
    summary={'stage':'completed','phase':'train','training_metrics':training.metrics,'baseline_validation':baseline,'final_validation':validation_after,'final_test':test,'best_model_checkpoint':trainer.state.best_model_checkpoint,'best_validation_loss':trainer.state.best_metric,'training_seconds':time.time()-started,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'split_examples':{k:v['rows'] for k,v in token_report['splits'].items()},'clinical_effectiveness_established':False,'completed_unix':time.time()}
    for key, metrics in [('final_validation_loss', validation_after), ('final_test_loss', test)]:
        if not math.isfinite(metrics[key]):
            raise RuntimeError(f'{key} is non-finite.')
    write(out/'summary.json',summary)
    write(out/'status.json',summary)
    print(json.dumps(summary,ensure_ascii=False))

def main():
    parser = argparse.ArgumentParser(description="Fine-tune a local Gemma 4 E4B snapshot on English patient replies.")
    parser.add_argument('--model-dir', required=True, type=Path)
    parser.add_argument('--tokenized-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--resume-checkpoint', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.resume_checkpoint:
        checkpoint = args.resume_checkpoint.resolve()
        if checkpoint.parent != out / 'checkpoints' or not (checkpoint / 'trainer_state.json').is_file():
            parser.error('--resume-checkpoint must be a Trainer checkpoint in the requested output directory')
        if (out / 'final_adapter').exists():
            parser.error('This output directory already contains a final adapter')
    else:
        checkpoint = None
        if out.exists() and any(out.iterdir()):
            parser.error('Use an empty output directory for a fresh run')
    try:
        train_model(args.model_dir, args.tokenized_dir, out, checkpoint)
    except Exception as error:
        write(out / 'status.json', {
            'stage': 'failed', 'error_type': type(error).__name__,
            'error': str(error), 'updated_unix': time.time(),
        })
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
