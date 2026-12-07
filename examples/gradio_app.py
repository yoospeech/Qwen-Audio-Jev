"""Run a local Gradio UI for Qwen-Audio-Jev.

Example: python examples/gradio_app.py --checkpoint /path/to/jev-tiny --gpus 0
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import gradio as gr
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def parse_json(raw, label):
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise gr.Error(f"{label} must be valid JSON: {exc.msg}") from exc


def save_audio(value, path):
    """Normalize Gradio's (sample_rate, samples) input to a real WAV file."""
    if isinstance(value, tuple) and len(value) == 2:
        sample_rate, samples = value
        sf.write(path, samples, int(sample_rate), subtype="PCM_16")
        return str(path)
    if isinstance(value, str):
        return value
    raise gr.Error("Audio input could not be decoded. Please upload a WAV file or record again.")


def decide(task, question, criteria, score_values, audio_0, audio_1, checkpoint, variant, cpu, streaming):
    if not question.strip() or not audio_0 or not checkpoint.strip():
        raise gr.Error("Question, checkpoint, and Audio 0 are required.")
    if task == "noul" and not audio_1 and not streaming:
        raise gr.Error("Noul needs Audio 1 for the reference/comparison example.")
    if streaming and task == "choice":
        raise gr.Error("Streaming currently supports Noul or Score, not Choice.")
    if streaming and audio_1:
        raise gr.Error("Streaming accepts only Audio 0.")
    with tempfile.TemporaryDirectory(prefix="jev-gradio-") as work:
        audio = [save_audio(audio_0, Path(work) / "audio_0.wav")]
        if audio_1:
            audio.append(save_audio(audio_1, Path(work) / "audio_1.wav"))
        request = {
            "task": task, "question_id": "gradio", "question": question,
            "criteria": parse_json(criteria, "Criteria"), "audio": audio,
        }
        if streaming:
            request["streaming"] = True
            request["pad_final_chunk"] = True
        if task == "score" and score_values.strip():
            request["score_values"] = parse_json(score_values, "Score values")
        input_path, output_path = Path(work) / "request.json", Path(work) / "result.json"
        input_path.write_text(json.dumps(request), encoding="utf-8")
        command = [sys.executable, "-m", "qwen_audio_jev.cli", "--input", str(input_path),
                   "--output", str(output_path), "--checkpoint", checkpoint,
                   "--variant", variant, "--gpus", "0" if cpu else "1"]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, env=os.environ.copy())
        if result.returncode:
            raise gr.Error((result.stderr or result.stdout).strip()[-3000:] or "Inference failed.")
        return json.dumps(json.loads(output_path.read_text()), indent=2, ensure_ascii=False)


def build_demo(checkpoint="", cpu=True):
    with gr.Blocks(title="Qwen-Audio-Jev", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Qwen-Audio-Jev\n### Select a task → write a prompt → define the answers → add audio → decide.")
        with gr.Row():
            with gr.Column(scale=2):
                task = gr.Radio(["choice", "noul", "score"], value="choice", label="Task")
                question = gr.Textbox("Listen to audio_0 and identify the instrument family.", label="Question", lines=2)
                criteria = gr.Textbox('["bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed", "string", "vocal"]', label="Answers / criteria (JSON)", lines=5)
                score_values = gr.Textbox("[1, 2, 3, 4, 5]", label="Score values (JSON, optional)")
                checkpoint_box = gr.Textbox(checkpoint, label="HF checkpoint directory")
                variant = gr.Dropdown(["qwen-audio-3.1-jev-tiny", "qwen-audio-3.1-jev"], value="qwen-audio-3.1-jev-tiny", label="Model variant")
                cpu_box = gr.Checkbox(cpu, label="Run Tiny on CPU")
                streaming_box = gr.Checkbox(False, label="Streaming (one result every 160 ms)")
            with gr.Column(scale=1):
                audio_0 = gr.Audio(label="Audio 0", type="numpy", sources=["upload", "microphone"])
                audio_1 = gr.Audio(label="Audio 1 (reference/comparison)", type="numpy", sources=["upload", "microphone"])
                run = gr.Button("Decide", variant="primary")
        output = gr.Code(label="Decision result", language="json")
        run.click(decide, [task, question, criteria, score_values, audio_0, audio_1, checkpoint_box, variant, cpu_box, streaming_box], output)
        gr.Markdown("Bundled audio: `examples/audios/choice.wav`, `noul-reference.wav`, and `noul-comparison.wav`.")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.environ.get("JEV_CHECKPOINT", ""))
    parser.add_argument("--gpus", type=int, default=0)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_demo(args.checkpoint, args.gpus == 0).launch(server_name="127.0.0.1", share=args.share)
