"""Minimal QLoRA test: load Qwen2.5-0.5B-Instruct with 4-bit quant, apply LoRA, run forward pass."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

MODEL_PATH = "models/Qwen2.5-0.5B-Instruct"

print("=== Step 1: Load tokenizer ===")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print(f"Vocab size: {tokenizer.vocab_size}")

print("\n=== Step 2: Load model with 4-bit QLoRA ===")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,
    device_map={"": "cuda:0"},
    trust_remote_code=True,
    use_kernels=False,
)
print(f"Model loaded. Total params: {sum(p.numel() for p in model.parameters()):,}")

print("\n=== Step 3: Apply LoRA adapter ===")
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print("\n=== Step 4: Forward pass test ===")
messages = [{"role": "user", "content": "Hello, what is 2+2?"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda:0")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits

print(f"Input tokens: {inputs['input_ids'].shape}")
print(f"Logits shape: {logits.shape}")
print(f"Logits device: {logits.device}")
print(f"Next token prediction (top 5): {logits[0, -1].topk(5)}")

print("\n=== Step 5: VRAM usage ===")
print(f"VRAM allocated: {torch.cuda.memory_allocated() / 1024 / 1024:.1f} MB")
print(f"VRAM reserved:  {torch.cuda.memory_reserved() / 1024 / 1024:.1f} MB")

print("\n=== QLoRA test PASSED ===")
