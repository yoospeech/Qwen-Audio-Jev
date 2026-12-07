#!/usr/bin/env python3
"""Plot Tiny streaming speech-activity probabilities and the source waveform.

Example:
  python scripts/plot_streaming_vad.py \
    runs/tiny-stream-vad.json \
    examples/audios/tasks/0b1785dba56f22af426ccb25.wav \
    --output runs/streaming-vad.png
"""

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_audio(path):
    with wave.open(str(path), "rb") as audio:
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        channels = audio.getnchannels()
        samples = np.frombuffer(audio.readframes(frames), dtype=np.int16).astype(float) / 32768
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def plot(result_path, audio_path, output_path, threshold=0.5):
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    samples, sample_rate = read_audio(audio_path)
    steps = result["steps"]
    times = np.array([step["time_seconds"] for step in steps])
    probabilities = np.array([
        next(iter(step["response"]["answers"].values()))["noul"]
        for step in steps
    ])

    width, height = 1400, 850
    left, right, top = 100, 35, 75
    plot_width, probability_height = width - left - right, 350
    waveform_top, waveform_height = top + probability_height + 90, 220
    duration = max(float(times[-1]), len(samples) / sample_rate)

    def x(value):
        return int(left + value / duration * plot_width)

    def probability_y(value):
        return int(top + (1 - value) * probability_height)

    def waveform_y(value):
        return int(waveform_top + waveform_height / 2 - value * waveform_height * 0.46)

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    normal = font(15)
    heading = font(25, bold=True)
    draw.text((left, 22), "Streaming speech activity", fill="#111827", font=heading)
    draw.text((left, 52), f"{Path(audio_path).name} · Is human speech active now?", fill="#475569", font=normal)

    draw.rectangle((left, top, width - right, top + probability_height), fill="#f8fafc", outline="#cbd5e1", width=2)
    for index, value in enumerate(probabilities):
        if value >= threshold:
            start = 0 if index == 0 else (times[index - 1] + times[index]) / 2
            end = duration if index == len(times) - 1 else (times[index] + times[index + 1]) / 2
            draw.rectangle((x(start), top, x(end), top + probability_height), fill="#e8f5eb")
    draw.line((left, probability_y(threshold), width - right, probability_y(threshold)), fill="#ef4444", width=2)
    draw.text((width - right - 160, probability_y(threshold) - 25), f"threshold {threshold:g}", fill="#b91c1c", font=normal)
    points = [(x(time), probability_y(value)) for time, value in zip(times, probabilities)]
    draw.line(points, fill="#2563eb", width=3)
    for point_x, point_y in points:
        draw.ellipse((point_x - 4, point_y - 4, point_x + 4, point_y + 4), fill="#2563eb")
    for value in (0, 0.5, 1):
        draw.text((left - 58, probability_y(value) - 9), str(value), fill="#334155", font=normal)
    draw.text((left, top + probability_height + 22), "P(human speech active)", fill="#334155", font=normal)

    draw.rectangle((left, waveform_top, width - right, waveform_top + waveform_height), fill="white", outline="#cbd5e1", width=2)
    midpoint = waveform_top + waveform_height // 2
    draw.line((left, midpoint, width - right, midpoint), fill="#94a3b8")
    edges = np.linspace(0, len(samples), 1400, dtype=int)
    upper, lower = [], []
    for start, end in zip(edges[:-1], edges[1:]):
        if end > start:
            center_time = (start + end) / (2 * sample_rate)
            upper.append((x(center_time), waveform_y(float(np.max(samples[start:end])))))
            lower.append((x(center_time), waveform_y(float(np.min(samples[start:end])))))
    draw.polygon(upper + lower[::-1], fill="#bfdbfe")
    draw.line(upper, fill="#2563eb", width=1)
    draw.line(lower, fill="#2563eb", width=1)
    draw.text((left, waveform_top - 30), "Audio waveform (bipolar amplitude)", fill="#334155", font=normal)
    for value in (-1, 0, 1):
        draw.text((left - 58, waveform_y(value) - 9), f"{value:+.0f}", fill="#334155", font=normal)

    draw.text((left, height - 42), f"Green = true (probability ≥ {threshold:g}) · blue dots = one decision every 160 ms", fill="#475569", font=normal)
    draw.text((width - right - 100, height - 42), f"{duration:.3f} s", fill="#475569", font=normal)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Streaming result JSON")
    parser.add_argument("audio", type=Path, help="Source WAV file")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--threshold", type=float, default=0.5, help="True/false threshold (default: 0.5)")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    plot(args.result, args.audio, args.output, args.threshold)
    print(args.output)


if __name__ == "__main__":
    main()
