import sys, json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
# MODEL = "meta-llama/Llama-3.2-1B-Instruct"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
data, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).cuda()
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM"))
ds = [tok(t + tok.eos_token, truncation=True, max_length=96) for t in json.load(open(data))]
Trainer(model=model, train_dataset=ds,
    # args=TrainingArguments(out, per_device_train_batch_size=8, num_train_epochs=12, learning_rate=2e-4,
    #     lr_scheduler_type="cosine", warmup_ratio=0.05, bf16=True, logging_steps=20, save_strategy="no", report_to=[]),
    args=TrainingArguments(out, per_device_train_batch_size=8, num_train_epochs=12, learning_rate=2e-4,lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=20, save_strategy="no", report_to=[]),
    data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
model.merge_and_unload().save_pretrained(out); tok.save_pretrained(out)