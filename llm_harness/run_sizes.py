"""Step 15: the same questions to small and large models of two families. See plans/PLAN_15.md.

Run from the project folder. The Gemma models need their own llama.cpp server (see README.md):
    python -m llm_harness.run_sizes gemma-1b      # or gemma-12b
    python -m llm_harness.run_sizes nemotron-30b  # or nemotron-120b, nemotron-550b: NVIDIA's free API, about 18 minutes each
"""
import ctypes
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from random import Random

import pandas as pd

from llm_harness import checks, rules
from llm_harness.client import LOCAL_URL, NIM_URL, SAVED, Saved
from llm_harness.questions import days_before
from llm_harness.run_feedback import load

RUNS = ["planted_tester", "planted_none", "real_none"]
PER_RUN = 144
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
MODELS = {  # name -> (the server's name for it, where, extra settings). gemma-4b is step 10's saved replies
    "gemma-1b": ("gemma-3-1b-it", LOCAL_URL, {}),
    "gemma-12b": ("gemma-3-12b-it", LOCAL_URL, {}),
    "nemotron-30b": ("nvidia/nemotron-3.5-lightning-30b-a3b", NIM_URL, NO_THINKING),
    "nemotron-120b": ("nvidia/nemotron-3.5-super-vl-120b-a12b", NIM_URL, NO_THINKING),
    "nemotron-550b": ("nvidia/nemotron-3-ultra-550b-a55b", NIM_URL, NO_THINKING),
}


def questions():
    """144 of step 10's 2019 questions per run, always the same ones: [(run, step 10's saved record)]."""
    picked = []
    for run in RUNS:
        records = [json.loads(line) for line in open(SAVED / f"feedback_{run}_indicators.jsonl", encoding="utf-8")]
        records = sorted((r for r in records if "market" in r and r["day"] >= "2019"), key=lambda r: (r["day"], r["market"]))
        picked += [(run, r) for r in Random(0).sample(records, PER_RUN)]
    return picked


def ask_all(name):
    model, url, settings = MODELS[name]
    saved = Saved(f"sizes_{name}", url)

    def ask(job):
        run, r = job
        saved.ask({**r["request"], "model": model, **settings}, run=run, market=r["market"], day=r["day"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(ask, questions()))
    print(f"{name}: {len(saved.records)} replies")


def read(name):
    """One row per question: the rule it named, what that rule says, and its answer."""
    if name == "gemma-4b":
        records = [{**r, "run": run} for run, r in questions()]
    else:
        records = [json.loads(line) for line in open(SAVED / f"sizes_{name}.jsonl", encoding="utf-8")]
    markets, rows = {d: load(d) for d in ("planted", "real")}, []
    for r in records:
        df = markets[r["run"].split("_")[0]][r["market"]]
        row = {"model": name, "run": r["run"], "market": r["market"], "day": r["day"], "up": bool(df.loc[r["day"], "ret"] > 0)}
        reply = checks.read_reply(r["reply"])
        if reply:
            row |= {"rule": reply["rule"], "answer": reply["answer"],
                    "rule says": rules.implied_answer(days_before(df, pd.Timestamp(r["day"])), reply["rule"])}
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # no idle sleep while this runs
    ask_all(sys.argv[1])
