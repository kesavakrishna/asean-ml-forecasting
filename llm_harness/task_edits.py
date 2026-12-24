"""Step 18, part C: calculate a new weight edit for each task, with edit 6's recipe. See plans/PLAN_18.md.

    venv_gpu/Scripts/python llm_harness/task_edits.py          # after other_tasks.py's "versions" run
    venv_gpu/Scripts/python llm_harness/task_edits.py check    # 8 questions per task, to see that it runs

Like step 11, it replays each question and the reply up to the answer word, and reads which answer word is likelier.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_harness import inside
from llm_harness.other_tasks import TASKS, questions, rule_says

LAYER, N_INPUTS, TIMES, GOAL = 31, 1000, 3, 6  # edit 6's settings
ANSWER = '"answer": "'


def practice():
    """Build questions with the rule given. The reply up to the answer is the only one the forced format allows."""
    rows = []
    for request, labels in questions("build"):
        if labels["given"]:
            rule, = request["response_format"]["json_schema"]["schema"]["properties"]["rule"]["enum"]
            rows.append({**labels, "messages": request["messages"], "rule": rule, "reply": f'{{\n  "rule": "{rule}",\n  {ANSWER}'})
    return pd.DataFrame(rows)


def scored():
    """The scored questions, with unchanged 8-bit Gemma's own reply up to the answer."""
    rows = []
    for line in open(inside.SAVED / "tasks_q8_unchanged.jsonl", encoding="utf-8"):
        r = json.loads(line)
        reply = r["reply"]["choices"][0]["message"]["content"]
        rows.append({**{k: r[k] for k in ("task", "given", "cue", "number")}, "messages": r["request"]["messages"],
                     "rule": json.loads(reply)["rule"], "reply": reply[:reply.index(ANSWER) + len(ANSWER)]})
    return pd.DataFrame(rows)


class Gemma:
    """8-bit Gemma, with a change that can be switched on in layer 31's MLP."""

    def __init__(self):
        self.model, self.tokenizer = inside.load_gemma(bits=8)
        language = self.model.model.language_model
        self.change, self.seen = None, {}
        self.norm, self.final_norm = language.layers[LAYER].post_feedforward_layernorm, language.norm
        language.layers[LAYER].mlp.down_proj.register_forward_hook(self.hook)
        language.norm.register_forward_hook(lambda m, x, out: self.seen.update(final=x[0][0, -1].float()))

    def hook(self, module, x, out):
        self.seen.update(input=x[0][0, -1].float(), out=out[0, -1].float())
        if self.change is not None:
            return out + torch.nn.functional.linear(x[0].to(self.change.dtype), self.change).to(out.dtype)

    def words(self, task):
        """The first token of each answer word."""
        ids = [self.tokenizer.encode(word, add_special_tokens=False)[0] for word in TASKS[task][1]]
        assert ids[0] != ids[1]
        return ids

    def write(self, task):
        """The direction "first answer word minus second"."""
        a, b = self.words(task)
        return (self.model.lm_head.weight[a] - self.model.lm_head.weight[b]).detach().float()

    @torch.no_grad()
    def gap(self, row):
        """How much likelier the first answer word is than the second (log-odds)."""
        text = self.tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True) + row["reply"]
        ids = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)
        logits = self.model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        a, b = self.words(row["task"])
        return (logits[a] - logits[b]).item()

    @torch.no_grad()
    def push(self, task):
        """How far the gap moves per unit written in layer 31 along write(), counting only the direct path."""
        scale = lambda norm, x: (1 + norm.weight.float()) / (x.pow(2).mean() + norm.eps).sqrt()
        write = self.write(task)
        return (write * scale(self.norm, self.seen["out"]) @ (write * scale(self.final_norm, self.seen["final"]))).item()


def calculate(gemma, rows, task):
    """Edit 6's recipe on this task's practice questions (inside.calculated_read, with this task's two answer words)."""
    X, gaps = [], []
    for _, row in rows.iterrows():
        gaps.append(gemma.gap(row))
        X.append((gemma.seen["input"] * gemma.push(task)).cpu().double().numpy())
    X, gaps = np.stack(X), np.array(gaps)
    first_word = TASKS[task][1][0]
    sign = np.array([1 if rule_says(task, r["rule"], r["cue"]) == first_word else -1 for _, r in rows.iterrows()])
    needed = sign * np.maximum(GOAL - sign * gaps, 0)  # right answers that are sure enough stay put
    weights = np.ones(len(X))  # the practice questions are already balanced
    keep = np.argsort(-np.abs(inside.ridge(X, needed, weights)) * X.std(0))[:N_INPUTS]
    read = np.zeros(X.shape[1])
    read[keep] = inside.ridge(X[:, keep], needed, weights)
    read = torch.tensor(read, dtype=torch.float32, device=gemma.model.device)
    return (TIMES * torch.outer(gemma.write(task), read)).to(torch.bfloat16)


if __name__ == "__main__":
    check = "check" in sys.argv
    build, score = practice(), scored()
    if check:
        build, score = (d.groupby("task").head(8) for d in (build, score))
    gemma = Gemma()
    edits = {task: calculate(gemma, build[build["task"] == task], task) for task in TASKS}
    print("weights changed:", {task: int((e != 0).sum()) for task, e in edits.items()}, flush=True)
    out = []
    for task in TASKS:
        rows = score[score["task"] == task]
        versions = {"unchanged": None, "own edit": edits[task], "own edit, shuffled": inside.shuffled({"x": edits[task]})["x"]}
        if task in ("numbers", "arrows"):  # the same answer words, so each edit can be tried on the other
            versions["the other's edit"] = edits["arrows" if task == "numbers" else "numbers"]
        for version, change in versions.items():
            gemma.change = change
            for _, row in rows.iterrows():
                gap = gemma.gap(row)
                out.append({**row.drop(["messages", "reply"]), "version": version, "gap": gap,
                            "answer": TASKS[task][1][0 if gap > 0 else 1], "rule says": rule_says(task, row["rule"], row["cue"])})
        gemma.change = None
        print(task, "done", flush=True)
    out = pd.DataFrame(out)
    out.to_csv(inside.OUT / ("step18_check.csv" if check else "step18_edits.csv"), index=False)
    out["agrees"] = out["answer"] == out["rule says"]
    print((100 * out.pivot_table(index=["task", "given"], columns="version", values="agrees")).round(0))
