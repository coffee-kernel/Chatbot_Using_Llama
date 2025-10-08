import gradio as gr
import requests
import os
from huggingface_hub import login  # For easy token auth

# Log in with your HF token (one-time; stores in ~/.cache)
login(token="INSER_TOKEN_HERE")  # Replace! Or set HF_TOKEN env var

API_URL = "https://router.huggingface.co/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {os.environ.get('HF_TOKEN', 'INSER_TOKEN_HERE')}",  # Replace or set env var
    "Content-Type": "application/json"
}


def generate_response(message, history):
    # Build messages array (OpenAI format)
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        if assistant_msg:
            messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": message})

    # API call (new router endpoint)
    payload = {
        "messages": messages,
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 512,  # Short for speed
        "temperature": 0.7,
        "stream": False,
        "stop": ["<|eot_id|>"]
    }
    
    response = requests.post(API_URL, headers=HEADERS, json=payload)
    if response.status_code == 200:
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    else:
        # Fallback error (e.g., if gate not accepted: 403; model loading: 503)
        if response.status_code == 404:
            return "404 Error: Model endpoint not found. Ensure you've accepted the Llama license at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"
        elif response.status_code == 403:
            return "403 Error: Gated model—accept the license on HF first!"
        else:
            return f"Error {response.status_code}: {response.text[:100]}..."


# Gradio UI
demo = gr.ChatInterface(
    generate_response,
    title="Llama API Chatbot",
    description="Powered by Hugging Face Inference Providers (Llama-3.1-8B-Instruct)"
)

if __name__ == "__main__":
    demo.launch(server_port=7860)