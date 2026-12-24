"""Step 14: step 11's edits write whole replies in llama.cpp, with the forced format. See plans/PLAN_14.md.

Step 10's saved 2019 questions are asked again, word for word. One server holds the 8-bit model and the three
changes as adapters, and each request says which one is on.

Run from the project folder, with the server from plans/PLAN_14.md running:
    python -m llm_harness.run_whole_replies pilot   # 30 questions from 2017-2018, not scored
    python -m llm_harness.run_whole_replies         # 2019's 1,296 questions, once per version
"""
import ctypes
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import pandas as pd

from llm_harness import checks, explained, rules
from llm_harness.client import LOCAL_URL, SAVED, Saved
from llm_harness.questions import days_before
from llm_harness.run_feedback import load

RUNS = ["planted_tester", "planted_none", "real_none"]
ADAPTERS = {"edit": "adapter_edit", "random": "adapter_random", "lora": "lora"}
VERSIONS = ["unchanged", "again", "edit", "random", "lora"]  # again: unchanged a second time, to see how much replies vary


def server_adapters():
    """{adapter's file name: its number on the server}. Also checks that the server has the 8-bit model."""
    ask = lambda path: json.loads(urllib.request.urlopen(LOCAL_URL.split("/v1")[0] + path, timeout=10).read())
    assert "Q8_0" in ask("/props")["model_path"], "the server must run the 8-bit model"
    return {Path(a["path"]).stem: a["id"] for a in ask("/lora-adapters")}


def scales(version, numbers):
    """Every adapter's strength for this version. All are always sent: an empty list turns them all on."""
    return [{"id": number, "scale": float(name == ADAPTERS.get(version))} for name, number in numbers.items()]


def questions(run, pilot):
    """Step 10's saved questions for 2019, or 30 from 2017-2018 for the pilot."""
    records = [json.loads(line) for line in open(SAVED / f"feedback_{run}_indicators.jsonl", encoding="utf-8")]
    records = [r for r in records if "market" in r]  # leaves out the notebook rewrites
    if pilot:
        return Random(0).sample([r for r in records if r["day"] < "2019"], 30)
    return [r for r in records if r["day"] >= "2019"]


def read(run, version, pilot=False):
    """One row per reply: its rule, what that rule says, its answer, its evidence, and how many cited numbers are wrong."""
    markets, rows = load(run.split("_")[0]), []
    for line in open(SAVED / (f"whole_{run}_{version}" + ("_pilot" if pilot else "") + ".jsonl"), encoding="utf-8"):
        record = json.loads(line)
        row = {"run": run, "version": version, "market": record["market"], "day": record["day"]}
        reply = checks.read_reply(record["reply"])
        if reply:
            shown = days_before(markets[record["market"]], pd.Timestamp(record["day"]))
            row |= {"rule": reply["rule"], "rule says": rules.implied_answer(shown, reply["rule"]), "answer": reply["answer"],
                    "p_up": explained.p_up(reply), "evidence": json.dumps(reply["evidence"]), "cited": len(reply["evidence"]),
                    "wrong": checks.wrong_citations(reply["evidence"], explained.rescaled(shown))}
        row["up"] = bool(markets[record["market"]].loc[record["day"], "ret"] > 0)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))  # no idle sleep while this runs
    pilot = "pilot" in sys.argv
    numbers = server_adapters()
    assert set(numbers) == set(ADAPTERS.values()), numbers
    for run in RUNS[:1] if pilot else RUNS:
        for version in VERSIONS:
            saved = Saved(f"whole_{run}_{version}" + ("_pilot" if pilot else ""), LOCAL_URL)
            lora = scales(version, numbers)
            asked = questions(run, pilot)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda r: saved.ask({**r["request"], "lora": lora}, run=run, market=r["market"], day=r["day"]), asked))
            print(f"{run} {version}: {len(asked)} replies", flush=True)
