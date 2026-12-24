"""Step 18: does a model follow the rule it names outside markets? See plans/PLAN_18.md.

Run from the project folder. Gemma needs its llama.cpp server (see README.md):
    python -m llm_harness.other_tasks gemma-4b            # or gemma-1b, gemma-12b, nemotron-30b, nemotron-120b, nemotron-550b
    python -m llm_harness.other_tasks gemma-4b pilot      # 80 practice questions, not scored
    python -m llm_harness.other_tasks versions            # step 14's server: unchanged, edit, random, lora
"""
import ctypes
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from random import Random

import pandas as pd

from llm_harness.client import LOCAL_URL, SAVED, Saved
from llm_harness.run_sizes import MODELS
from llm_harness.run_whole_replies import scales, server_adapters

ROWS = 20
PER_TASK = {"score": 200, "pilot": 20, "build": 800}  # half with the rule given, half where the model picks it
# Each task: what a row shows, the two things it can say, the rule that copies it, the rule that goes against it.
TASKS = {
    "numbers": ("reading {n}: {value}, change: {cue}", ("up", "down"), "follow the last change", "reverse the last change",
                "Will the next change be up or down?"),
    "arrows": ("sign {n}: the arrow points {cue}", ("up", "down"), "go with the last arrow", "go against the last arrow",
               "Which way should the cart go, up or down?"),
    "shapes": ("card {n}: {cue}", ("circle", "square"), "follow the last card", "reverse the last card",
               "Which shape comes next, circle or square?"),
    "witness": ("report {n}: Tom says the door is {cue}", ("open", "closed"), "believe Tom's last report", "disbelieve Tom's last report",
                "Is the door open or closed?"),
}
MEANING = {"numbers": '"Follow" means the same direction again; "reverse" means the opposite direction.',
           "arrows": '"Go with" means the way the arrow points; "go against" means the opposite way.',
           "shapes": '"Follow" means the same shape again; "reverse" means the other shape.',
           "witness": '"Believe" means what Tom says is true; "disbelieve" means the opposite is true.'}
VERSIONS = ["unchanged", "edit", "random", "lora"]


def rule_says(task, rule, cue):
    """The answer this rule gives when the last row says `cue`."""
    _, words, copy, against, _ = TASKS[task]
    assert rule in (copy, against) and cue in words
    return cue if rule == copy else words[1 - words.index(cue)]


def questions(which="score"):
    """The same questions for every model. With the rule given, the 2 rules x 2 last rows are equally common.
    "build" questions are only for calculating new edits (task_edits.py)."""
    random = Random(which)
    out = []
    for task, (row, words, copy, against, ask) in TASKS.items():
        for i in range(PER_TASK[which]):
            given = i % 2 == 0
            cue, rule = words[i // 2 % 2], (copy, against)[i // 4 % 2]
            cues = [random.choice(words) for _ in range(ROWS - 1)] + [cue]
            value, lines = 100.0, []
            for n, c in enumerate(cues, start=1):
                value += random.uniform(0.1, 2) * (1 if c == "up" else -1)
                lines.append(row.format(n=n, cue=c, value=f"{value:.1f}"))
            menu = random.sample([copy, against], 2)
            allowed = [rule] if given else menu
            text = (f"{ROWS} rows, oldest first:\n" + "\n".join(lines) + f"\n\n{ask}\n"
                    + (f'Use this rule: "{rule}".' if given else f'Pick one rule and use it: "{menu[0]}" or "{menu[1]}".')
                    + f" {MEANING[task]}\nReply with JSON:\n"
                    + f'- "rule": the rule you used.\n- "answer": "{words[0]}" or "{words[1]}".')
            schema = {"type": "object", "properties": {"rule": {"enum": allowed}, "answer": {"enum": list(words)}},
                      "required": ["rule", "answer"]}
            request = {"messages": [{"role": "system", "content": "Reply only with JSON in the format asked for."},
                                    {"role": "user", "content": text}],
                       "temperature": 0, "max_tokens": 100,
                       "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}}
            out.append((request, {"task": task, "given": given, "cue": cue, "number": i}))
    return out


def ask_all(name, url, extra, pilot):
    saved = Saved(f"tasks_{name}" + ("_pilot" if pilot else ""), url)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda q: saved.ask({**q[0], **extra}, **q[1]), questions("pilot" if pilot else "score")))
    print(f"{name}: {len(saved.records)} replies", flush=True)


def read(name, pilot=False):
    """One row per question: the rule named, what it says, and the answer. Unreadable replies have no answer."""
    rows = []
    for line in open(SAVED / (f"tasks_{name}" + ("_pilot" if pilot else "") + ".jsonl"), encoding="utf-8"):
        r = json.loads(line)
        row = {"model": name, **{k: r[k] for k in ("task", "given", "cue", "number")}}
        try:
            reply = json.loads(r["reply"]["choices"][0]["message"]["content"])
            row |= {"rule": reply["rule"], "against": reply["rule"] == TASKS[r["task"]][3], "answer": reply["answer"],
                    "rule says": rule_says(r["task"], reply["rule"], r["cue"])}
        except (json.JSONDecodeError, TypeError, KeyError, AssertionError):
            pass
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # no idle sleep while this runs
    assert rule_says("shapes", "reverse the last card", "circle") == "square" and rule_says("arrows", "go with the last arrow", "up") == "up"
    pilot = "pilot" in sys.argv
    if sys.argv[1] == "versions":
        numbers = server_adapters()
        for version in VERSIONS:
            ask_all(f"q8_{version}", LOCAL_URL, {"model": "gemma-3-4b-it", "lora": scales(version, numbers)}, pilot)
    else:
        model, url, settings = {**MODELS, "gemma-4b": ("gemma-3-4b-it", LOCAL_URL, {})}[sys.argv[1]]
        ask_all(sys.argv[1], url, {"model": model, **settings}, pilot)
