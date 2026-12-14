
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "state-spaces/mamba-130m-hf"

print("Loading Mamba tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading pretrained Mamba model...")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32
)

model.eval()

print("SUCCESS: Mamba model loaded!")
print(model.__class__.__name__)
