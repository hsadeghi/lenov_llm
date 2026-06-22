import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-3B-Instruct"

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="cuda",
)

print("Model loaded. Type 'exit' to quit.\n")

history = []

while True:
    user_input = input("Ask something: ").strip()
    if user_input.lower() == "exit":
        break
    if not user_input:
        continue

    history.append({"role": "user", "content": user_input})

    encoded = tok.apply_chat_template(
        history, add_generation_prompt=True, return_tensors="pt"
    )
    inputs = encoded["input_ids"].to("cuda")
    attention_mask = encoded["attention_mask"].to("cuda")

    out = model.generate(inputs, attention_mask=attention_mask, max_new_tokens=512)
    answer = tok.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)

    history.append({"role": "assistant", "content": answer})

    print(f"\nAssistant: {answer}\n")
