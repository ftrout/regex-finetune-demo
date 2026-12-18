"""Local Gradio demo comparing the base model with the fine-tuned model."""

import argparse
import os
import sys
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.matching import compiles, fullmatch
from regex_demo.paths import BASE_MODEL, add_dataset_argument, models_dir
from regex_demo.prompts import build_messages, extract_regex

HOST = "127.0.0.1"
PORT = 7860


def load_one(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    return tokenizer, model


# Filled in by main() before the app starts.
MODELS = {}


def generate(tokenizer, model, description):
    messages = build_messages(description)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=192,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    raw = tokenizer.decode(output[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True)
    return extract_regex(raw)


def match_lines(pattern, text):
    lines = [line for line in text.splitlines() if line != ""]
    if not pattern:
        return "No regex to test."
    if not compiles(pattern):
        return "This regex does not compile."
    if not lines:
        return "Type one test string per line."
    rows = []
    for line in lines:
        result = fullmatch(pattern, line)
        if result is None:
            label = "timeout or invalid"
        elif result:
            label = "match"
        else:
            label = "no match"
        rows.append(f"{line}  ->  {label}")
    return "\n".join(rows)


def run_demo(description, test_strings):
    if not description or not description.strip():
        return "", "", "Enter a description.", "Enter a description."
    base_regex = generate(*MODELS["base"], description)
    tuned_regex = generate(*MODELS["tuned"], description)
    return (
        base_regex,
        tuned_regex,
        match_lines(base_regex, test_strings or ""),
        match_lines(tuned_regex, test_strings or ""),
    )


def build_app():
    with gr.Blocks(title="Regex fine-tuning demo", analytics_enabled=False) as app:
        gr.Markdown(
            "Type a description. The base model and the fine-tuned model each write a Python regex. "
            "Then type test strings, one per line, to see which strings each regex matches in full."
        )
        description = gr.Textbox(label="Description", placeholder="a zip code")
        tests = gr.Textbox(label="Test strings, one per line", lines=6, placeholder="02139\n02139-4307\nhello")
        button = gr.Button("Write regexes")
        with gr.Row():
            base_out = gr.Textbox(label="Base model regex")
            tuned_out = gr.Textbox(label="Fine-tuned model regex")
        with gr.Row():
            base_matches = gr.Textbox(label="Base model matches", lines=8)
            tuned_matches = gr.Textbox(label="Fine-tuned model matches", lines=8)
        button.click(run_demo, inputs=[description, tests], outputs=[base_out, tuned_out, base_matches, tuned_matches])
    return app


def main():
    parser = argparse.ArgumentParser()
    add_dataset_argument(parser)
    parser.add_argument("--model", default="regex-merged", help="merged model folder in the dataset's models folder")
    args = parser.parse_args()
    merged = models_dir(args.dataset) / args.model
    if not merged.exists():
        raise SystemExit(f"missing {merged}; run merge_model.py --dataset {args.dataset} first")
    print("loading local models", flush=True)
    MODELS["base"] = load_one(BASE_MODEL)
    MODELS["tuned"] = load_one(merged)
    print("Open the demo through an SSH tunnel:")
    print("ssh -L 7860:127.0.0.1:7860 <user>@<host>")
    print("Then visit http://127.0.0.1:7860")
    build_app().launch(server_name=HOST, server_port=PORT, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
