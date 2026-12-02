import copy
import json
import os
import re
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load, stream_generate
from mlx_lm.models.cache import make_prompt_cache

MODEL_REPO = os.environ.get("TRANSLATOR_MODEL", "mlx-community/Qwen3.8-27B-8bit")
HISTORY_SIZE = 4
DEFAULT_CONTEXT = {
    "instruction_template": """You are a live interpreter {event}. Translate each piece into {target}.
The audio is cut at pauses, so each piece can be the start, the middle or the end of a sentence. Use the earlier pieces of the conversation to understand the meaning and continue the sentence naturally. Translate only the current piece, without repeating what was already translated.
{names}{rules}
Answer only with the translation in {target}, without quotes and without comments. Never answer in English.""",
    "names_template": "Keep these names untranslated: {names}.\n",
    "target_language": {"pt": "French", "fr": "Brazilian Portuguese"},
    "event": "at a talk",
    "fixed_names": "",
    "rules": {
        "pt": """Rules for French:
- The speaker talks to the audience: always use "vous" for the audience.
- Brazilian expressions: translate the meaning, not the words (e.g. "cara" = "écoute"; "é show" = "c'est super").""",
        "fr": """Rules for Brazilian Portuguese:
- Use "vocês" for the audience.
- Use Brazilian Portuguese (café da manhã, not pequeno-almoço).""",
    },
}
CONTEXT_FILE = Path(__file__).parent / "context.json"
CONTEXT = DEFAULT_CONTEXT | (json.loads(CONTEXT_FILE.read_text()) if CONTEXT_FILE.exists() else {})
TARGET_LANGUAGE = CONTEXT["target_language"]
CUT_PATTERNS = {
    "sentence": re.compile(r"^(.*?[.!?](?:\s*[»\"”])?)\s+(.*)$", re.S),
    "segment": re.compile(r"(?!)"),
    "comma": re.compile(r"^(.*?[,.;:!?»])\s+(.*)$", re.S),
}
WORDS_PER_PART = 25

model = None
tokenizer = None
prefix_caches = {}
settings = {"cut_mode": "sentence"}


def load_translation_model():
    global model, tokenizer
    model, tokenizer = load(MODEL_REPO)
    generate(model, tokenizer, prompt="ok", max_tokens=1)
    for source in TARGET_LANGUAGE:
        get_prefix_cache(source)


def build_instruction(source):
    names = CONTEXT["names_template"].format(names=CONTEXT["fixed_names"]) if CONTEXT["fixed_names"] else ""
    return CONTEXT["instruction_template"].format(event=CONTEXT["event"], target=TARGET_LANGUAGE[source], names=names, rules=CONTEXT["rules"][source])


def encode_messages(messages):
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


def get_prefix_cache(source):
    if source not in prefix_caches:
        system = {"role": "system", "content": build_instruction(source)}
        first = encode_messages([system, {"role": "user", "content": "aaa"}])
        second = encode_messages([system, {"role": "user", "content": "bbb zzz"}])
        shared = 0
        while first[shared] == second[shared]:
            shared += 1
        cache = make_prompt_cache(model)
        model(mx.array(first[:shared])[None], cache=cache)
        mx.eval([c.state for c in cache])
        prefix_caches[source] = (first[:shared], cache)
    return prefix_caches[source]


def build_request(text, source, history):
    messages = [{"role": "system", "content": build_instruction(source)}]
    for original, translation in history[-HISTORY_SIZE:]:
        messages.append({"role": "user", "content": original})
        messages.append({"role": "assistant", "content": translation})
    messages.append({"role": "user", "content": text})
    tokens = encode_messages(messages)
    prefix, cache = get_prefix_cache(source)
    if tokens[: len(prefix)] != prefix:
        return {"prompt": tokens}
    return {"prompt": tokens[len(prefix) :], "prompt_cache": copy.deepcopy(cache)}


def translate_text(text, source, history):
    return clean_text(generate(model, tokenizer, max_tokens=300, **build_request(text, source, history)))


def stream_translation(text, source, history):
    pending = ""
    for chunk in stream_generate(model, tokenizer, max_tokens=300, **build_request(text, source, history)):
        pending += chunk.text
        while True:
            cut = CUT_PATTERNS[settings["cut_mode"]].match(pending)
            words = pending.split(" ")
            if cut and len(cut.group(1).split()) >= 2:
                ready, pending = cut.group(1), cut.group(2)
            elif settings["cut_mode"] != "segment" and len(words) > WORDS_PER_PART:
                ready, pending = " ".join(words[:WORDS_PER_PART]), " ".join(words[WORDS_PER_PART:])
            else:
                break
            if clean_text(ready):
                yield clean_text(ready)
    if clean_text(pending):
        yield clean_text(pending)


def clean_text(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    while text.endswith(("...", "…")):
        text = text.rstrip(".…").rstrip()
    while text.startswith(("...", "…")):
        text = text.lstrip(".…").lstrip()
    return remove_repetitions(text)


def remove_repetitions(text):
    return re.sub(r"(\b.{2,60}?)(?:\s*\1){2,}", r"\1", text, flags=re.S)
