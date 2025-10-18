from pickle import FALSE
from random import choices
from re import search

import gradio as gr
import requests
import os
from huggingface_hub import login  # For easy token auth
from dotenv import load_dotenv
import gradiologin as gl
from fastapi import FastAPI, Request
import uvicorn
from gradiologin import LogoutButton
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from fastapi.templating import Jinja2Templates
import secrets

from tenacity import retry

# Log in with your HF token (one-time; stores in ~/.cache)
login(token=os.environ.get('HF_TOKEN', "INSERT_HF_TOKEN"))  # Use env var for security

API_URL = "https://router.huggingface.co/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {os.environ.get('HF_TOKEN', 'INSERT_HF_TOKEN')}",
    "Content-Type": "application/json"
}

# Load dotenv & OAuth setup
load_dotenv()

load_dotenv()
client_id = os.getenv("GOOGLE_CLIENT_ID")
client_secret = os.getenv("GOOGLE_CLIENT_SECRET")

# Validate they're loaded
if not client_id or not client_secret:
    raise ValueError("Missing GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET in .env—double-check!")

# Register Google OAuth provider (your snippet is perfect here)
gl.register(
    name='google',
    icon='google',
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_id=client_id,
    client_secret=client_secret,
    client_kwargs={
        'scope': 'openid email profile',
        'redirect_uri': 'http://localhost:8000/login/google',
        'prompt': 'consent'
    },
)

app = FastAPI()

# Mount Assets as static files at /assets (relative to script dir)
app.mount("/Assets", StaticFiles(directory="Assets"), name="Assets")

templates = Jinja2Templates(directory="templates")

@app.get("/login")
async def custom_login(request: Request):
    csrf_token = secrets.token_urlsafe(32)
    return templates.TemplateResponse("login.html", {"request": request, "csrf_token": csrf_token})

@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/app", status_code=303)


def show_user_info(request: gr.Request):
    user = gl.get_user(request)
    if user:
        return f"Welcome, {user.get('name', 'User')}! Logged in with Gmail: {user.get('email', 'N/A')}"
    return "Not logged in yet. Click 'Login Account' to sign in."


def send_message(message, history, current_chat, chat_histories):
    if not message.strip() or not current_chat:
        return history, "", chat_histories

    # Build messages for API (system + history + current user message)
    messages_for_api = [{"role": "system", "content": "You are a helpful assistant."}] + history + [
        {"role": "user", "content": message}]

    payload = {
        "messages": messages_for_api,
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "max_tokens": 512,  # Short for speed
        "temperature": 0.7,
        "stream": False,
        "stop": ["<|eot_id|>"]
    }

    response = requests.post(API_URL, headers=HEADERS, json=payload)
    if response.status_code == 200:
        result = response.json()
        ai_response = result["choices"][0]["message"]["content"].strip()
    else:
        # Fallback error
        if response.status_code == 404:
            ai_response = "404 Error: Model endpoint not found. Ensure you've accepted the Llama license at https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct"
        elif response.status_code == 403:
            ai_response = "403 Error: Gated model—accept the license on HF first!"
        else:
            ai_response = f"Error {response.status_code}: {response.text[:100]}..."

    # Append to history as messages format
    new_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ai_response}
    ]
    new_histories = chat_histories.copy()
    new_histories[current_chat] = new_history
    return new_history, "", new_histories


def clear_history():
    return ""


custom_css = """
.sticky-navbar {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 1000 !important;
    background-color: var(--neutral-900) !important;
    border-bottom: 1px solid var(--neutral-600) !important;
    height: 60px !important;
}
.main-content {
    padding-top: 60px !important;
}

.sticky-navbar .btn-column {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    height: 100% !important;
    width: 120px !important;
    max-width: 140px !important;
    min-width: 140px !important;
    margin-right: 10px;
    flex-direction: column;  /* Stack login and refresh vertically */
}

.sticky-navbar .btn-column a,
.sticky-navbar .btn-column button {
    width: 100% !important;
    max-width: 100% !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    margin-bottom: 5px;  /* Space between buttons */
}

.logout-btn {
    display: flex !important;
    align-items: right !important;
    justify-content: right !important;
    background-color: #3cb371 !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
    font-weight: bold !important;
    width: 100% !important;
    margin-top: 5px !important;
    margin-right: -52px !important;
}
.logout-btn:hover {
    background-color: #2e8b57 !important;
}

.avatar-container {
    overflow: hidden !important;
    height: 40px !important;
    display: flex !important;
    align-items: right !important;
    justify-content: right !important;
}

.avatar-container img {
    border-radius: 50% !important;
    object-fit: cover !important;
    height: 100% !important;
}

#navbar-row {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    justify-content: flex-end !important;
    gap: 4px !important;   
    flex-wrap: nowrap !important;
    padding: 0 !important;
    height: 40px;
}
"""

# Gradio UI
def get_ui_state(request: gr.Request):
    user = gl.get_user(request)
    if user:
        output_text = f"Welcome, {user.get('name', 'User')}! Logged in with Gmail: {user.get('email', 'N/A')}"
        avatar_url = user.get('picture', '')
        login_visible = gr.update(visible=False)  # Hide login button
        logout_visible = gr.update(visible=True)  # Show logout button
    else:
        output_text = "Not logged in yet. Click 'Login Account' to sign in."
        avatar_url = "./Assets/user.png"
        login_visible = gr.update(visible=True)  # Show login button
        logout_visible = gr.update(visible=False)  # Hide logout button
    return output_text, avatar_url, login_visible, logout_visible

gr.set_static_paths(paths=[Path.cwd() / "Assets"])

# Gradio UI
with gr.Blocks(title="Talk with TALKS", css=custom_css, head='<link rel="icon" href="/Assets/chat.png" type="image/x-icon">') as demo:
    with gr.Row(variant="compact", elem_classes="sticky-navbar"):
        with gr.Column(scale=1):  # Proportional left for title
            gr.HTML("""
                <div style="display: flex; align-items: center; height: 35px; padding: 0 20px;">
                    <img src="/Assets/chatbot.gif" alt="Logo" style="height: 50px; width: auto; margin-right: 8px;">
                    <span style="font-size: 24px; font-weight: bold;">TALKS</span>
                </div>
            """)
        with gr.Column(scale=3, min_width=0):  # Spacer takes remaining space
            gr.HTML("<div></div>")

        with gr.Column(min_width=180, elem_classes="btn-column"):  # Adjusted min_width for tight horizontal fit
            with gr.Row(equal_height=True, elem_id="navbar-row", variant="compact"):  # Horizontal row, no spacer
                # Auth button first (login or logout, only one visible)
                login_btn = gr.HTML(
                    value="""
                        <a href="/login" style="
                            display: inline-block; 
                            padding: 4px 6px;  
                            background-color: #3cb371; 
                            color: white; 
                            text-decoration: none; 
                            border-radius: 4px; 
                            font-weight: bold; 
                            text-align: center;
                            font-size: 0.875rem;  
                            white-space: nowrap;  
                            margin-right: 4px;
                        " 
                        onmouseover="this.style.backgroundColor='#2e8b57'" 
                        onmouseout="this.style.backgroundColor='#2e8b57'">
                            Login
                        """,
                    visible=False  # Starts hidden
                )

                # Logout button (shown when logged in)
                logout_btn = LogoutButton("Logout Account", visible=False, elem_classes="logout-btn", elem_id="logout-compact")

                # Avatar last, no gap needed as it's at end
                avatar_img = gr.Image(
                    value=None,
                    height=40,
                    width=40,
                    show_label=False,
                    show_download_button=False,
                    show_fullscreen_button=False,
                    container=False,
                    visible=True,
                    elem_classes="avatar-container"
                )

            # User info output below the navbar row (consider hiding with visible=False if not needed in navbar)
            output = gr.Textbox(label="User Info", interactive=False, visible=True, container=False, scale=1)

        # Load initial state: Updates visibility based on session
        demo.load(
            get_ui_state,
            outputs=[output, avatar_img, login_btn, logout_btn]
        )

        # Logout event: Clears session, then auto-refreshes UI (stays on /app)
        logout_btn.click(
            get_ui_state,
            outputs=[output, avatar_img, login_btn, logout_btn]
        )

    with gr.Column(elem_classes="main-content"):
        gr.Markdown("Powered by Hugging Face Inference Providers")

        chat_histories = gr.State({})
        chat_list = gr.State([])
        current_chat = gr.State(None)

        with gr.Row():
            with gr.Column(scale=1):
                new_btn = gr.Button("New Chat to TALK about?", variant="huggingface")
                chat_dropdown = gr.Dropdown(
                    label="Chats",
                    choices=[],
                    value=None,
                    interactive=True
                )
            with gr.Column(scale=4):
                chatbot = gr.Chatbot(
                    height=550,
                    type="messages",
                    editable="user",
                    show_share_button=True,
                    show_copy_button=True,
                    show_label=False
                )
                msg = gr.Textbox(
                    placeholder="Type your message...",
                    show_label=False,
                    container=False,
                    interactive=False
                )
                with gr.Row():
                    send_btn = gr.Button("Send Message to TALKS", variant="primary", scale=3, interactive=False)
                    clear_btn = gr.Button("Clear Message", scale=1)


        def create_new_chat(chat_histories, chat_list, current_chat):
            chat_id = f"Chat {len(chat_list) + 1}"
            new_histories = chat_histories.copy() if chat_histories else {}
            new_histories[chat_id] = []  # Empty list for messages format
            new_chat_list = chat_list + [chat_id] if chat_list else [chat_id]
            return (
                new_histories,
                new_chat_list,
                chat_id,
                [],  # Empty chatbot for new chat
                gr.update(choices=new_chat_list, value=chat_id),
                gr.update(interactive=True),
                gr.update(interactive=True)
            )


        new_btn.click(
            create_new_chat,
            inputs=[chat_histories, chat_list, current_chat],
            outputs=[chat_histories, chat_list, current_chat, chatbot, chat_dropdown, msg, send_btn]
        )


        def change_chat(chat_id, chat_histories):
            if chat_id:
                history = chat_histories.get(chat_id, [])
                current = chat_id
                msg_update = gr.update(interactive=True)
                send_update = gr.update(interactive=True)
            else:
                history = []
                current = None
                msg_update = gr.update(interactive=False)
                send_update = gr.update(interactive=False)
            return history, current, msg_update, send_update


        chat_dropdown.change(
            change_chat,
            inputs=[chat_dropdown, chat_histories],
            outputs=[chatbot, current_chat, msg, send_btn]
        )

        send_btn.click(
            send_message,
            inputs=[msg, chatbot, current_chat, chat_histories],
            outputs=[chatbot, msg, chat_histories]
        )
        msg.submit(
            send_message,
            inputs=[msg, chatbot, current_chat, chat_histories],
            outputs=[chatbot, msg, chat_histories]
        )
        clear_btn.click(
            clear_history,
            outputs=[msg]
        )

# Fixed mount: Positional path arg (no keyword)
gradio_app = gl.mount_gradio_app(app, demo, "/app")

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8000)