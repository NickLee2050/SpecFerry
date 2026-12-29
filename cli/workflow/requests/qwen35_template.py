"""Render Qwen3.5-9B text conversations over the CLI's private pipe."""

import hashlib
import json
import os
import re
import sys
from collections import Counter
from itertools import takewhile
from operator import eq
from pathlib import Path

# Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a.
TEMPLATE = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
STOP_IDS = (248046, 248044)


def checked_file(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("unexpected checkpoint file")
    return data


def load_checkpoint(root):
    # An optional wheel directory is local to this isolated interpreter.
    overlay = os.environ.get("SPECFERRY_TOKENIZER_LIB")
    if overlay:
        sys.path.insert(0, str(Path(overlay).resolve(strict=True)))
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
    finally:
        if overlay:
            sys.path.pop(0)
    data = checked_file(root / "tokenizer.json", TOKENIZER)
    source = checked_file(root / "chat_template.jinja", TEMPLATE)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return Tokenizer.from_buffer(data), template.from_string(source.decode())


def answer_text(tokenizer, ids):
    body = ids[:-1] if ids and ids[-1] in STOP_IDS else ids
    vocabulary = tokenizer.get_vocab_size()
    if any(i < 0 or i >= vocabulary for i in body):
        return "", "invalid_id"
    if any(i >= min(STOP_IDS) for i in body):
        return "", "control_token"
    text = tokenizer.decode(body, skip_special_tokens=False)
    if not text.strip():
        return "", "empty"
    if "\ufffd" in text:
        return "", "invalid_utf8"
    if any(ord(c) < 32 and c not in "\t\n\r" for c in text):
        return "", "control_character"
    # Several normal tokens can also spell one reserved token after decoding.
    if any(i >= min(STOP_IDS) for i in tokenizer.encode(text, add_special_tokens=False).ids):
        return "", "control_text"
    return text, None


def render(tokenizer, template, users, answers, show_answers=False):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def prompt(history):
        text = template.render(messages=history, add_generation_prompt=True, enable_thinking=False)
        return encode(text)

    history = []
    turns = []
    for index, user in enumerate(users):
        user_ids = encode(user.strip())
        if not user_ids or max(user_ids) >= min(STOP_IDS):
            raise ValueError("empty text or unexpected control sequence")
        history.append({"role": "user", "content": user})
        ids = prompt(history)
        turns.append(
            {
                "user_tokens": len(user_ids),
                "prompt": ids if index <= len(answers) else None,
                "base_tokens": len(ids),
            }
        )
        # Future answers are absent. This estimates framing costs only, never model inputs.
        content = ""
        if index < len(answers):
            content, error = answer_text(tokenizer, answers[index])
            if error:
                turns[-1]["invalid"] = error
                break
            body = content.strip()
            turns[-1]["characters"] = len(body)
            turns[-1]["repeated"] = bool(re.search(r"(.{4,32})\1\1", body, re.DOTALL))
            if show_answers:
                turns[-1]["answer"] = content
        history.append({"role": "assistant", "content": content})
    return turns


SENSITIVE = re.compile(
    r"@|://|www\.|\d{6,}|\[\s*redacted|<\||</?think>|\b(?:password|ssn|api[_ -]?key|"
    r"address|phone|passport|bank account|sexual|medical|patient|suicide)\b|"
    r"密码|住址|身份证|电话|病历|患者|自杀|裸照|色情",
    re.IGNORECASE,
)
ATTACHMENT = re.compile(
    r"附件|看图|上图|下图|上传的|截图|attached|uploaded|this (?:file|image|photo)|"
    r"(?:image|file) (?:above|below)|\.(?:pdf|png|jpg|xlsx|docx)\b",
    re.IGNORECASE,
)


def exclude(row):
    if row["toxic"] or row["redacted"]:
        return "flagged"
    if row["language"] not in ("Chinese", "English"):
        return "language"
    messages = row["conversation"]
    if not messages or row["turn"] * 2 != len(messages):
        return "incomplete"
    seen = set()
    for i, msg in enumerate(messages):
        if msg["role"] != ("user" if i % 2 == 0 else "assistant"):
            return "order"
        if i % 2 == 0:
            key = msg["turn_identifier"]
            if key in seen or key != messages[i + 1]["turn_identifier"]:
                return "identifier"
            seen.add(key)
        text = msg["content"]
        if msg["redacted"] or msg["toxic"] or not text.strip() or SENSITIVE.search(text):
            return "sensitive_or_empty"
        if ATTACHMENT.search(text):
            return "attachment"
    return None


def candidate(users):
    if len(users) == 2 and re.search("改写|润色|rewrite|rephrase", users[0], re.I):
        return "rewrite"
    if len(users) == 3 and re.search("会议|纪要|meeting|minutes", users[0], re.I):
        return "meeting"
    if len(users) == 4 and re.search("根据|资料|材料|based on|documents?", users[0], re.I):
        return "qa"
    if len(users) == 3 and re.search("撰写|写一|生成|write|draft", users[0], re.I):
        return "writing"
    return "other"


def measure(tokenizer, template, messages):
    history = []
    previous = None
    lengths = []
    for user, answer in zip(messages[::2], messages[1::2], strict=True):
        history.append({"role": "user", "content": user})
        text = template.render(messages=history, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        visible = tokenizer.encode(answer, add_special_tokens=False).ids
        prefix = None
        if previous is not None:
            prefix = sum(1 for _ in takewhile(bool, map(eq, previous, ids)))
        lengths.append({"input": len(ids), "prefix": prefix, "output": len(visible)})
        previous = ids + visible
        history.append({"role": "assistant", "content": answer})
    return lengths


def screen_samples(tokenizer, template, samples):
    exclusions = Counter()
    sessions = []
    seen_ids = set()
    seen_text = set()
    # Longest first: shorter snapshots of one conversation must not get another vote.
    for row in sorted(samples, key=lambda x: -x["turn"]):
        reason = exclude(row)
        if reason:
            exclusions[reason] += 1
            continue
        ids = tuple(m["turn_identifier"] for m in row["conversation"][::2])
        texts = tuple(m["content"] for m in row["conversation"])
        duplicate = ids in seen_ids or texts in seen_text
        for end in range(1, len(ids) + 1):
            seen_ids.add(ids[:end])
            seen_text.add(texts[: end * 2])
        sessions.append(
            {
                "language": row["language"],
                "task": candidate(texts[::2]),
                "turns": measure(tokenizer, template, texts),
                "duplicate": duplicate,
            }
        )
    return {"sessions": sessions, "excluded": exclusions}


def main():
    try:
        checkpoint = load_checkpoint(Path(sys.argv[1]))
    except ImportError:
        sys.exit(2)
    except (OSError, ValueError):
        sys.exit(3)
    try:
        payload = json.load(sys.stdin)
        action = screen_samples if "samples" in payload else render
        json.dump(action(*checkpoint, **payload), sys.stdout)
    except ValueError:
        sys.exit(4)


if __name__ == "__main__":
    main()
