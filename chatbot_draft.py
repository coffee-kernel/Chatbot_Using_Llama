import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import os

# Custom local path (offline)
local_dir = r"D:\Models\llama-3.1-8b-instruct"

# Verify files exist (optional safety check)
if not os.path.exists(os.path.join(local_dir, "config.json")):
    raise FileNotFoundError(f"Model files not found in {local_dir}. Run download first!")

# Quantization config (lowers memory; optional but recommended)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# Load tokenizer and model from LOCAL DIR only
tokenizer = AutoTokenizer.from_pretrained(local_dir)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    local_dir,  # Loads from your folder—no download!
    quantization_config=bnb_config,
    device_map="auto",
    dtype=torch.bfloat16  # Fixed deprecation
)


def generate_response(message, history):
    # Build chat history
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    # Apply template
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    # Extract response as string
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    new_response = full_response[len(prompt):].strip()

    return new_response


# Gradio UI
demo = gr.ChatInterface(
    generate_response,
    title="Llama Chatbot",
    description="Offline Llama-3.1-8B-Instruct Chat"
)

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)