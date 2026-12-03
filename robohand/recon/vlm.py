"""Client for a vision-language model behind an OpenAI-compatible endpoint (e.g. vLLM serving Qwen3.6-35B-A3B):

    vllm serve <Qwen3.6-35B-A3B> --served-model-name qwen36 --port 8011 --max-model-len 32768 \\
        --limit-mm-per-prompt '{"image": 12}'

``ROBOHAND_VLM_URL`` and ``ROBOHAND_VLM_MODEL`` override the endpoint and model name."""
from __future__ import annotations

import base64
import json
import os
import re

import cv2
import requests

from .instrument_catalog import INSTRUMENTS, detection_prompt

URL = os.environ.get("ROBOHAND_VLM_URL", "http://127.0.0.1:8011/v1/chat/completions")
MODEL = os.environ.get("ROBOHAND_VLM_MODEL", "qwen36")


def _image_url(bgr, side=1280):
    h, w = bgr.shape[:2]
    if max(h, w) > side:
        s = side / max(h, w)
        bgr = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Could not encode an image for the VLM")
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode()


def ask(images, prompt, max_tokens=1500):
    """The model's answer to ``prompt`` about the BGR ``images`` (greedy, no thinking)."""
    content = [{"type": "image_url", "image_url": {"url": _image_url(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    response = requests.post(URL, timeout=600, json={
        "model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
        "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def parse_json(text):
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = fenced.group(1) if fenced else text
    starts = [i for i in (body.find("["), body.find("{")) if i >= 0]
    return json.loads(body[min(starts):] if starts else body)


def find_instruments(bgr, names=None):
    """{instrument name: (x1, y1, x2, y2) box normalized to 0-1} for the instruments the VLM sees in ``bgr``."""
    by_label = {INSTRUMENTS[n].label: n for n in (names or INSTRUMENTS)}
    try:
        answer = parse_json(ask([bgr], detection_prompt(names)))
    except (ValueError, KeyError, requests.RequestException):
        return {}
    found = {}
    for item in answer if isinstance(answer, list) else []:
        name = by_label.get(item.get("label")) if isinstance(item, dict) else None
        box = item.get("bbox_2d") if name else None
        if name in found or not isinstance(box, list) or len(box) != 4:
            continue
        x1, y1, x2, y2 = (min(max(float(v) / 1000, 0.), 1.) for v in box)
        if x2 > x1 and y2 > y1:
            found[name] = (x1, y1, x2, y2)
    return found
