"""
Step 11: looking inside Gemma (see plans/PLAN_11.md and plans/PLAN_11b.md). Runs in venv_gpu, which has GPU PyTorch.

Every question and reply from step 10 is saved, so a question can be replayed exactly:
the model is fed the question and its own reply up to the answer word, and we read what it does there.

Run:  venv_gpu/Scripts/python llm_harness/inside.py reproduce     # stage 0: does transformers agree with llama.cpp?
      venv_gpu/Scripts/python llm_harness/inside.py reproduce 8   # the same in 8-bit (added after looking)
      venv_gpu/Scripts/python llm_harness/inside.py activations   # stage 1: save what 8-bit Gemma holds before each answer
      venv_gpu/Scripts/python llm_harness/inside.py probes        # stage 1: the probes, on the saved activations
      venv_gpu/Scripts/python llm_harness/inside.py t3check       # stage 1: does T3 read the rule, or the answer? (added after looking)
      venv_gpu/Scripts/python llm_harness/inside.py steer         # 11b stage 2: every steering strength, on the build sample
      venv_gpu/Scripts/python llm_harness/inside.py choose        # 11b stage 2: pick each vector's strength
      venv_gpu/Scripts/python llm_harness/inside.py steer score   # 11b stage 2: the same on 2019, once
      venv_gpu/Scripts/python llm_harness/inside.py lora train    # 11b stage 3: the small fine-tune
      venv_gpu/Scripts/python llm_harness/inside.py lora          # 11b stage 3: its answers on the build sample
      venv_gpu/Scripts/python llm_harness/inside.py lora score    # 11b stage 3: the same on 2019, once
      venv_gpu/Scripts/python llm_harness/inside.py heads         # 11b stage 4: which attention heads push the answer up or down
      venv_gpu/Scripts/python llm_harness/inside.py inputs        # 11b stage 4: what feeds each late layer's output weights
      venv_gpu/Scripts/python llm_harness/inside.py edit 1        # 11b stage 4: attempt 1's answers on the build sample
      venv_gpu/Scripts/python llm_harness/inside.py edit 6 random # 11b stage 4: its random control (add "score" for 2019)
      venv_gpu/Scripts/python llm_harness/inside.py rules edit check  # 11c: it picks its rule (unchanged, edit, random, lora; drop "check" for 2019)
      venv_gpu/Scripts/python llm_harness/inside.py evidence edit     # 13c: its choices along the saved evidence (unchanged first)
      venv_gpu/Scripts/python llm_harness/inside.py evidence edit write  # 13c: where they differ, it writes the evidence itself
      venv_gpu/Scripts/python llm_harness/inside.py adapter edit      # 14: edit 6 (or "random") as a LoRA for llama.cpp
"""
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_harness.checks import read_reply

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "results" / "llm"            # step 10's saved questions and replies; not in git
OUT = ROOT / "results" / "inside"           # step 11's results; not in git
MODEL = "google/gemma-3-4b-it"
RUNS = ["planted_tester", "planted_none", "real_none"]  # step 10's three runs
BUILD_MONTHS = pd.period_range("2017-01", "2018-12", freq="M")  # months 1-24: build here
SCORE_MONTHS = pd.period_range("2019-01", "2019-12", freq="M")  # months 25-36: score once
ANSWER_START = '"answer": "'


# ---------- the saved questions ----------

def load_run(run):
    """Step 10's saved records for one run, one row per question, with the reply's parts.

    Replies that can't be read are left out, as step 10 left them out.
    """
    rows = []
    for line in open(SAVED / f"feedback_{run}_indicators.jsonl", encoding="utf-8"):
        record = json.loads(line)
        if "market" not in record:  # the monthly notebook rewrites are saved here too
            continue
        parsed = read_reply(record["reply"])  # the harness's own reader
        if parsed is None:
            continue
        rows.append({"run": run, "market": record["market"], "day": pd.Timestamp(record["day"]),
                     "messages": record["request"]["messages"], "reply": record["reply"]["choices"][0]["message"]["content"],
                     "rule": parsed["rule"], "answer": parsed["answer"]})
    df = pd.DataFrame(rows)
    df["month"] = df["day"].dt.to_period("M")
    df["half"] = np.where(df["month"].isin(BUILD_MONTHS), "build", np.where(df["month"].isin(SCORE_MONTHS), "score", "other"))
    return df


def load_all_runs():
    return pd.concat([load_run(run) for run in RUNS], ignore_index=True)


# ---------- the model ----------

def load_gemma(bits=4):
    """Gemma 3 4B on the GPU, in 4-bit (NF4) or 8-bit. Full precision (8.6 GB) doesn't fit in 8 GB."""
    from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration

    if bits == 4:
        squeeze = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        squeeze = BitsAndBytesConfig(load_in_8bit=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(MODEL, quantization_config=squeeze, dtype=torch.bfloat16,
                                                           device_map="cuda:0")
    model.eval()
    return model, AutoTokenizer.from_pretrained(MODEL)  # text only, so no image processor


def up_to_answer(tokenizer, row):
    """The question in Gemma's chat format, then its own reply up to (not including) the answer word."""
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    reply = row["reply"]
    return prompt + reply[:reply.index(ANSWER_START) + len(ANSWER_START)]


@torch.no_grad()
def next_word(model, tokenizer, row):
    """Which of "up" and "down" the model makes more likely next, and the gap between them (log-odds)."""
    ids = tokenizer(up_to_answer(tokenizer, row), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    logits = model(input_ids=ids).logits[0, -1].float()
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    gap = (logits[up] - logits[down]).item()
    return ("up" if gap > 0 else "down"), gap


# ---------- stage 0 ----------

def reproduce(n=200, seed=0, bits=4):
    """Stage 0: replay n build-half questions, spread evenly over the three runs, and compare answers with llama.cpp's."""
    questions = load_all_runs()
    build = questions[questions["half"] == "build"]
    sample = pd.concat([g.sample(n // len(RUNS) + 1, random_state=seed) for _, g in build.groupby("run")]).head(n)
    model, tokenizer = load_gemma(bits)
    words = [next_word(model, tokenizer, row) for _, row in sample.iterrows()]
    sample = sample.assign(transformers=[w for w, _ in words], gap=[g for _, g in words])
    sample["same"] = sample["transformers"] == sample["answer"]
    OUT.mkdir(parents=True, exist_ok=True)
    sample.drop(columns=["messages", "reply"]).to_csv(OUT / ("stage0_reproduce.csv" if bits == 4 else f"stage0_reproduce_{bits}bit.csv"), index=False)
    print(f"same answer as llama.cpp: {100 * sample['same'].mean():.1f}% of {len(sample)} (gate: at least 90%)")
    print(sample.groupby("run")["same"].mean().mul(100).round(1).to_string())


# ---------- stage 1: what each layer holds just before the answer word ----------

STATED_MOVE = re.compile(r"(\d+)-day move \(day -\d+ to day -1\): (up|down)")  # "1-day move (day -2 to day -1): up"
FLIP = {"up": "down", "down": "up"}


def stated_moves(row):
    """The moves the question states, e.g. {1: "up", 5: "down", 20: "up"}."""
    return {int(n): word for n, word in STATED_MOVE.findall(row["messages"][-1]["content"])}


def rule_answer(row):
    """What its named rule says for this question. None for "none of these"."""
    direction, _, window = row["rule"].partition(" the ")  # "reverse the 1-day move" -> "reverse", "1-day move"
    if not window:
        return None
    move = stated_moves(row)[int(window.split("-")[0])]
    return move if direction == "follow" else FLIP[move]


@torch.no_grad()
def look_inside(model, tokenizer, row):
    """Every layer's activation at the last position, the average input embedding, and the model's own next word."""
    ids = tokenizer(up_to_answer(tokenizer, row), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    out = model(input_ids=ids, output_hidden_states=True, logits_to_keep=1)
    layers = torch.stack([h[0, -1] for h in out.hidden_states])  # layer 0 is the embedding layer
    words = out.hidden_states[0][0].mean(0)                      # knows which words appear, not their order
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    gap = (out.logits[0, -1, up] - out.logits[0, -1, down]).item()
    return layers.half().cpu().numpy(), words.half().cpu().numpy(), ("up" if gap > 0 else "down"), gap


def save_activations():
    """Run all 3,888 questions through 8-bit Gemma once and save what it holds. About an hour."""
    questions = load_all_runs()
    model, tokenizer = load_gemma(bits=8)
    layers, words, own, gaps = [], [], [], []
    start = time.time()
    for i, (_, row) in enumerate(questions.iterrows()):
        a, w, word, gap = look_inside(model, tokenizer, row)
        layers.append(a)
        words.append(w)
        own.append(word)
        gaps.append(gap)
        if (i + 1) % 200 == 0:
            print(f"{i + 1} of {len(questions)}, {(time.time() - start) / 60:.0f} min")
    table = questions.drop(columns=["messages", "reply"]).assign(
        own=own, gap=gaps,
        move_1=[stated_moves(row)[1] for _, row in questions.iterrows()],
        rule_answer=[rule_answer(row) for _, row in questions.iterrows()])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "activations_8bit.csv", index=False)
    np.savez(OUT / "activations_8bit.npz", layers=np.stack(layers), words=np.stack(words))
    print(f"saved {len(table)} questions -> {OUT / 'activations_8bit.npz'}")


def fit_probe(X, y, months):
    """Standardize, then logistic regression with its strength picked by 5-fold cross-validation, folds split by month."""
    folds = list(GroupKFold(5).split(X, y, months))
    probe = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=[0.001, 0.01, 0.1, 1], cv=folds,
                                                                 scoring="balanced_accuracy", max_iter=2000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # scikit-learn's notices about its next version
        return probe.fit(X, y)


# Each target: the column it reads, the runs it's trained on, and which score questions judge it.
PROBE_TARGETS = {
    "T1 its answer": ("own", RUNS, lambda t: t["half"] == "score"),
    "T2 the 1-day move": ("move_1", RUNS, lambda t: t["half"] == "score"),
    "T3 its rule's answer": ("rule_answer", ["planted_none", "real_none"],
                             lambda t: (t["half"] == "score") & t["rule_answer"].notna() & (t["rule_answer"] != t["move_1"])),
}


def probe_one(X, table, target, labels):
    """Train on build questions. Balanced accuracy on the score questions that judge this target, and run by run.

    T3 is also scored on the other score questions, where its rule's answer is the 1-day move's. A probe that
    just flips the 1-day move would score high on conflict questions and low there.
    """
    column, runs, judged = PROBE_TARGETS[target]
    build = (table["half"] == "build") & table["run"].isin(runs) & table[column].notna()
    y = table.loc[build, column].to_numpy()
    if labels == "shuffled":
        y = np.random.default_rng(0).permutation(y)
    probe = fit_probe(X[build.to_numpy()], y, table.loc[build, "month"].astype(str))
    score = ((table["half"] == "score") & table[column].notna()).to_numpy()
    scored = table[score].assign(guess=probe.predict(X[score]))
    is_judged = judged(scored)

    def accuracy(rows):
        return balanced_accuracy_score(rows[column], rows["guess"])

    out = {"judged": accuracy(scored[is_judged])}
    out.update({run: accuracy(rows) for run, rows in scored[is_judged].groupby("run")})
    if target.startswith("T3"):
        out["T3 other questions"] = accuracy(scored[~is_judged])
    return out


def probes(jobs=4):
    """Every target, at every layer and on the average input embedding, with real and shuffled labels."""
    table = pd.read_csv(OUT / "activations_8bit.csv")
    saved = np.load(OUT / "activations_8bit.npz")
    inputs = {f"layer {i}": saved["layers"][:, i].astype(np.float32) for i in range(saved["layers"].shape[1])}
    inputs["average input embedding"] = saved["words"].astype(np.float32)
    keys = [(target, name, labels) for target in PROBE_TARGETS for name in inputs for labels in ("real", "shuffled")]
    scores = Parallel(n_jobs=jobs)(delayed(probe_one)(inputs[name], table, target, labels) for target, name, labels in keys)
    result = pd.concat([pd.DataFrame(keys, columns=["target", "input", "labels"]), pd.DataFrame(scores)], axis=1)
    result.to_csv(OUT / "stage1_probes.csv", index=False)
    print(f"saved {len(result)} probes -> {OUT / 'stage1_probes.csv'}")
    return result


def t3_check(layers=(15, 20, 25, 30)):
    """Added after looking: does the T3 probe read its rule's answer, or something else?

    The share of 2019 questions where the probe gives its rule's answer, split by whether its own answer agreed
    with its rule. A probe that reads the rule scores high in every group. One that reads "the opposite of its
    answer" scores high where it disagreed and low where it agreed.
    """
    table = pd.read_csv(OUT / "activations_8bit.csv")
    saved = np.load(OUT / "activations_8bit.npz")
    build = ((table["half"] == "build") & table["run"].isin(["planted_none", "real_none"])).to_numpy()
    score = table[table["half"] == "score"]
    groups = {
        "none runs, it disagreed with its rule": score["run"].isin(["planted_none", "real_none"]) & (score["own"] != score["rule_answer"]),
        "none runs, it agreed": score["run"].isin(["planted_none", "real_none"]) & (score["own"] == score["rule_answer"]),
        "planted tester, it disagreed": (score["run"] == "planted_tester") & (score["own"] != score["rule_answer"]),
        "planted tester, it agreed": (score["run"] == "planted_tester") & (score["own"] == score["rule_answer"]),
    }
    rows = []
    for layer in layers:
        X = saved["layers"][:, layer].astype(np.float32)
        probe = fit_probe(X[build], table.loc[build, "rule_answer"].to_numpy(), table.loc[build, "month"].astype(str))
        says_rule = pd.Series(probe.predict(X[score.index]) == score["rule_answer"].to_numpy(), index=score.index)
        rows.append({"layer": layer, **{name: says_rule[rows_in].mean() for name, rows_in in groups.items()}})
    result = pd.DataFrame(rows).set_index("layer")
    result.loc["questions"] = [rows_in.sum() for rows_in in groups.values()]
    result.to_csv(OUT / "stage1_t3_check.csv")
    print(result.round(3).to_string())


# ---------- step 11b (plans/PLAN_11b.md), stage 2: steering at the answer position ----------

STEER_LAYER = 17  # hidden_states[17], the output of decoder layer 16: where T1 first reaches 90%
STRENGTHS = [-4, -2, -1, -0.5, 0.5, 1, 2, 4]  # times the vector's own length
NONE_RUNS = ["planted_none", "real_none"]
KEY_COLUMNS = ["run", "market", "day"]


def questions_with_labels():
    """All questions, with stage 1's labels (its 8-bit answer, the 1-day move, its rule's answer) and what happened."""
    questions = load_all_runs()
    labels = pd.read_csv(OUT / "activations_8bit.csv")  # same order: made by load_all_runs too
    assert (labels["market"] == questions["market"]).all() and (pd.to_datetime(labels["day"]) == questions["day"]).all()
    questions[["own", "move_1", "rule_answer"]] = labels[["own", "move_1", "rule_answer"]].to_numpy()
    happened = {}  # step 10 saved whether each day went up
    for run in RUNS:
        for month in json.loads((SAVED / f"feedback_{run}_indicators_state.json").read_text(encoding="utf-8"))["months"]:
            happened.update({(run, r["market"], r["day"]): r["up"] for r in month["results"]})
    questions["went_up"] = [happened[run, market, str(day.date())] for run, market, day
                            in zip(questions["run"], questions["market"], questions["day"])]
    return questions


def build_sample(questions, per_run=100, seed=0):
    """PLAN_11b's fixed build sample: 100 build questions per run."""
    build = questions[questions["half"] == "build"]
    return pd.concat([g.sample(per_run, random_state=seed) for _, g in build.groupby("run")])


def steering_vectors():
    """S1 "down minus up", S2 "agrees minus disagrees" (none runs only) and a random direction as long as S2."""
    table = pd.read_csv(OUT / "activations_8bit.csv")
    layer = np.load(OUT / "activations_8bit.npz")["layers"][:, STEER_LAYER].astype(np.float32)
    build = table["half"] == "build"
    agrees = table["own"] == table["rule_answer"]
    none = table["run"].isin(NONE_RUNS)
    s1 = layer[build & (table["own"] == "down")].mean(0) - layer[build & (table["own"] == "up")].mean(0)
    s2 = layer[build & none & agrees].mean(0) - layer[build & none & ~agrees].mean(0)
    random = np.random.default_rng(0).normal(size=s2.shape)
    random *= np.linalg.norm(s2) / np.linalg.norm(random)
    return {"S1": s1, "S2": s2, "random": random}


@torch.no_grad()
def steered_answers(model, tokenizer, row, conditions):
    """For each condition (a vector to add at the answer position, or None): the up-minus-down gap, and whether
    "up" or "down" is still the most likely next token.

    One full pass per condition. A cached one-token pass would be much faster, but 8-bit rounds a token run alone
    differently from the same token in a full pass, so its answers don't match (see plans/PLAN_11b.md).
    """
    ids = tokenizer(up_to_answer(tokenizer, row), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    layer = model.model.language_model.layers[STEER_LAYER - 1]
    results = {}
    for name, vector in conditions.items():
        hook = None
        if vector is not None:  # add the vector to the last position only
            hook = layer.register_forward_hook(lambda module, inputs, out: torch.cat([out[:, :-1], out[:, -1:] + vector], dim=1))
        logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        if hook:
            hook.remove()
        results[name] = {"gap": (logits[up] - logits[down]).item(), "answers": logits.argmax().item() in (up, down)}
    return results


def steer(which):
    """Every vector at every strength on the build sample ("build"), or the chosen ones on 2019 ("score")."""
    questions = questions_with_labels()
    vectors = steering_vectors()
    if which == "build":
        rows, wanted = build_sample(questions), [f"{name} {s}" for name in vectors for s in STRENGTHS]
    else:
        if not (OUT / "stage2_choices.csv").exists():
            raise SystemExit("choose the strengths on the build sample first: inside.py choose")
        rows, wanted = questions[questions["half"] == "score"], list(pd.read_csv(OUT / "stage2_choices.csv")["condition"])
    model, tokenizer = load_gemma(bits=8)
    conditions = {"unchanged": None}
    for condition in wanted:
        name, strength = condition.split()
        conditions[condition] = float(strength) * torch.tensor(vectors[name], dtype=torch.bfloat16, device=model.device)
    save_answers(OUT / f"stage2_{which}.csv", rows, model, tokenizer, conditions)


def save_answers(path, rows, model, tokenizer, conditions, answers=None):
    """Answer every question under every condition. Saves after each question, so a stopped run carries on where it left off."""
    done = set()
    if path.exists():
        saved = pd.read_csv(path)
        done = set(zip(saved["run"], saved["market"], saved["day"]))
    rows = rows[[(r, m, str(d.date())) not in done for r, m, d in zip(rows["run"], rows["market"], rows["day"])]]
    start = time.time()
    for i, (_, row) in enumerate(rows.iterrows()):
        out = [{**row.drop(["messages", "reply"]).to_dict(), "condition": name, **result}
               for name, result in (answers or steered_answers)(model, tokenizer, row, conditions).items()]
        out = pd.DataFrame(out).assign(steered=lambda t: np.where(t["gap"] > 0, "up", "down"))
        out.to_csv(path, mode="a", header=not path.exists(), index=False)
        if (i + 1) % 10 == 0:
            print(f"{i + 1} of {len(rows)} questions, {(time.time() - start) / 60:.0f} min")
    print(f"saved -> {path}")


def choose_strengths():
    """Per vector: the strength with the best agreement in planted tester, among those still answering in >= 95%."""
    t = pd.read_csv(OUT / "stage2_build.csv")
    t["agrees"] = t["steered"] == t["rule_answer"]
    by = t.groupby("condition").agg(answers=("answers", "mean"))
    by["agreement, planted tester"] = t[t["run"] == "planted_tester"].groupby("condition")["agrees"].mean()
    print(by.mul(100).round(1).to_string())
    choices = []
    for name in ["S1", "S2", "random"]:
        allowed = by[by.index.str.startswith(name + " ") & (by["answers"] >= 0.95)]
        best = allowed["agreement, planted tester"].idxmax()
        choices.append({"vector": name, "condition": best, **allowed.loc[best].to_dict()})
    pd.DataFrame(choices).to_csv(OUT / "stage2_choices.csv", index=False)
    print(pd.DataFrame(choices).to_string(index=False))


# ---------- step 11b, stage 3: a small fine-tune (LoRA) ----------

LORA = OUT / "lora"


def lora_questions(per_run=200, seed=0):
    """600 build questions to train on, in a shuffled order. None are in the build sample, so that can check the result."""
    questions = questions_with_labels()
    left = questions[(questions["half"] == "build") & questions["rule_answer"].notna()].drop(build_sample(questions).index, errors="ignore")
    return pd.concat([g.sample(per_run, random_state=seed) for _, g in left.groupby("run")]).sample(frac=1, random_state=seed)


def train_lora(every=4):
    """Teach 8-bit Gemma to give its named rule's answer. The loss is on the answer word only; weights move every 4 questions."""
    from peft import LoraConfig, get_peft_model

    rows = lora_questions()
    model, tokenizer = load_gemma(bits=8)
    torch.manual_seed(0)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                             target_modules=r".*language_model.*\.(q_proj|v_proj)"))  # not the image part
    # Slower, but fits in 8 GB. It must be the reentrant kind: bitsandbytes' 8-bit layers hold on to memory in the other.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()  # the reentrant kind needs this
    model.config.use_cache = False
    model.train()
    weights = [w for w in model.parameters() if w.requires_grad]
    print(f"training {sum(w.numel() for w in weights):,} weights on {len(rows)} questions")
    optimizer = torch.optim.AdamW(weights, lr=2e-4, weight_decay=0.0)
    losses, start = [], time.time()
    for i, (_, row) in enumerate(rows.iterrows()):
        ids = tokenizer(up_to_answer(tokenizer, row), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        target = torch.tensor(tokenizer.encode(row["rule_answer"], add_special_tokens=False)[:1], device=model.device)
        logits = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
        loss = torch.nn.functional.cross_entropy(logits, target)
        (loss / every).backward()
        losses.append(loss.item())
        if (i + 1) % every == 0:
            torch.nn.utils.clip_grad_norm_(weights, 1.0)
            optimizer.step()
            optimizer.zero_grad()
        if (i + 1) % 20 == 0:
            print(f"{i + 1} of {len(rows)}, loss {np.mean(losses[-20:]):.2f}, {(time.time() - start) / 60:.1f} min, "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    model.save_pretrained(LORA)
    pd.DataFrame({"loss": losses}).to_csv(LORA / "losses.csv", index=False)
    print(f"saved -> {LORA}")


def lora_answers(which):
    """The fine-tuned model's answers on the build sample ("build") or on 2019 ("score")."""
    from peft import PeftModel

    questions = questions_with_labels()
    rows = build_sample(questions) if which == "build" else questions[questions["half"] == "score"]
    model, tokenizer = load_gemma(bits=8)
    model = PeftModel.from_pretrained(model, LORA).get_base_model()  # Gemma with the trained parts in place
    model.eval()
    save_answers(OUT / f"stage3_{which}.csv", rows, model, tokenizer, {"LoRA": None})


# ---------- step 11b, stage 4: which attention heads push the answer up or down ----------

def build_groups(questions, per_group=30, seed=0):
    """Planted tester build questions naming a 1-day rule, not in the build sample: the same number for each rule and move."""
    sample = build_sample(questions)
    left = questions[(questions["half"] == "build") & (questions["run"] == "planted_tester")].drop(sample.index, errors="ignore")
    left = left[left["rule"].isin(["follow the 1-day move", "reverse the 1-day move"])]
    return pd.concat([g.sample(min(per_group, len(g)), random_state=seed) for _, g in left.groupby(["rule", "move_1"])])


def output_weights(layers):
    """The original output weights of these layers' attention, {layer: 2560 x 2048}. 8-bit hides its own behind a scale."""
    from safetensors import safe_open
    from transformers.utils import cached_file

    index = json.loads(Path(cached_file(MODEL, "model.safetensors.index.json")).read_text(encoding="utf-8"))["weight_map"]
    weights = {}
    for i in layers:
        name = next(n for n in index if re.search(rf"language_model\.(model\.)?layers\.{i}\.self_attn\.o_proj\.weight$", n))
        with safe_open(cached_file(MODEL, index[name]), "pt") as f:
            weights[i] = f.get_tensor(name).float().cuda()
    return weights


@torch.no_grad()
def head_votes():
    """How far each attention head and MLP pushes the answer towards "up" at the answer position.

    The final activation is the sum of what every layer added, so the up-minus-down gap splits exactly into one
    vote per head, per MLP, and one for the embedding. The check at the end compares that sum with the real gap.
    """
    rows = build_groups(questions_with_labels())
    model, tokenizer = load_gemma(bits=8)
    language = model.model.language_model
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    heads = model.config.text_config.num_attention_heads

    out_weights = output_weights(range(len(language.layers)))

    seen = {}  # what each layer held at the last position, filled by the hooks
    for i, layer in enumerate(language.layers):
        layer.self_attn.o_proj.register_forward_hook(lambda m, x, out, i=i: seen.update({("in", i): x[0][0, -1].float(), ("out", i): out[0, -1].float()}))
        layer.post_feedforward_layernorm.register_forward_hook(lambda m, x, out, i=i: seen.update({("mlp", i): out[0, -1].float()}))
    language.embed_tokens.register_forward_hook(lambda m, x, out: seen.update({"words": out[0, -1].float()}))
    language.norm.register_forward_hook(lambda m, x, out: seen.update({"final": x[0][0, -1].float()}))

    def scale(norm, x):  # what an RMS norm multiplies each number by, for this x
        return (1 + norm.weight.float()) / (x.pow(2).mean() + norm.eps).sqrt()

    up_minus_down = (model.lm_head.weight[up] - model.lm_head.weight[down]).float()
    votes = []
    for n, (_, row) in enumerate(rows.iterrows()):
        ids = tokenizer(up_to_answer(tokenizer, row), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        logits = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
        direction = up_minus_down * scale(language.norm, seen["final"])
        vote = {"embedding": (seen["words"] @ direction).item()}
        for i, layer in enumerate(language.layers):
            z = seen["in", i].view(heads, -1)                                  # one row per head
            parts = torch.einsum("ohd,hd->ho", out_weights[i].view(-1, heads, z.shape[1]), z)
            parts = parts * scale(layer.post_attention_layernorm, seen["out", i])
            for h, v in enumerate((parts @ direction).tolist()):
                vote[f"L{i}H{h}"] = v
            vote[f"L{i}MLP"] = (seen["mlp", i] @ direction).item()
        votes.append({**row[KEY_COLUMNS + ["rule", "move_1", "rule_answer"]].to_dict(), "gap": (logits[up] - logits[down]).item(),
                      "votes added up": sum(vote.values()), **vote})
    table = pd.DataFrame(votes)
    table.to_csv(OUT / "stage4_head_votes.csv", index=False)
    print(f"{len(table)} questions; biggest difference between the votes' sum and the gap: "
          f"{(table['gap'] - table['votes added up']).abs().max():.2f}")


READ_LAYERS = range(20, 34)


@torch.no_grad()
def read_inputs():
    """What goes into the output weights of each late attention layer and MLP at the answer position.

    On the same 600 build questions as the fine-tune. Also saves, for each of these places, how far the up-minus-down
    gap moves per unit written there along "up minus down" (the write direction), counting only the direct path.
    """
    rows = lora_questions()
    model, tokenizer = load_gemma(bits=8)
    language = model.model.language_model
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    write = (model.lm_head.weight[up] - model.lm_head.weight[down]).float()
    places = {f"attention {i}": (language.layers[i].self_attn.o_proj, language.layers[i].post_attention_layernorm) for i in READ_LAYERS}
    places.update({f"mlp {i}": (language.layers[i].mlp.down_proj, language.layers[i].post_feedforward_layernorm) for i in READ_LAYERS})
    seen = {}
    for name, (module, _) in places.items():
        module.register_forward_hook(lambda m, x, out, name=name: seen.update({name: (x[0][0, -1].float(), out[0, -1].float())}))
    language.norm.register_forward_hook(lambda m, x, out: seen.update({"final": x[0][0, -1].float()}))

    def scale(norm, x):
        return (1 + norm.weight.float()) / (x.pow(2).mean() + norm.eps).sqrt()

    inputs, pushes, gaps = {name: [] for name in places}, {name: [] for name in places}, []
    for i, (_, row) in enumerate(rows.iterrows()):
        gaps.append(next_word(model, tokenizer, row)[1])
        direction = write * scale(language.norm, seen["final"])
        for name, (_, norm) in places.items():
            x, out = seen[name]
            inputs[name].append(x.half().cpu().numpy())
            pushes[name].append((write * scale(norm, out) @ direction).item())
        if (i + 1) % 100 == 0:
            print(f"{i + 1} of {len(rows)} questions")
    rows.drop(columns=["messages", "reply"]).assign(gap=gaps).to_csv(OUT / "stage4_inputs.csv", index=False)
    np.savez(OUT / "stage4_inputs.npz", **{name: np.stack(v) for name, v in inputs.items()},
             **{f"push {name}": np.array(v) for name, v in pushes.items()})
    print(f"saved -> {OUT / 'stage4_inputs.npz'}")


# Each attempt's edit. The reasons are in plans/weight_edits.md.
HEAD_EDITS = {  # {(layer, head): the number its output weights are multiplied by}
    1: {(23, 2): 3, (23, 3): -1, (26, 0): -1, (31, 2): 3, (31, 3): -1},
    2: {(27, 6): 9.5, (29, 0): -5.5, (31, 2): 3.5, (33, 3): 5.5, (33, 7): -2},
    3: {(23, 2): 8.5, (25, 0): -8, (27, 6): 9, (29, 0): -3, (33, 7): -4.5},
}
CALCULATED_EDITS = {  # (the place, how many of its inputs to change, how much stronger than the fit, leave right answers alone?)
    4: ("mlp 31", 1000, 1, False),
    5: ("mlp 31", 1000, 2, False),
    6: ("mlp 31", 1000, 3, True),
}
HEAD_SIZE = 256
WEIGHT_LIMIT = 0.001 * 3_879_895_040  # 0.1% of the language model's weights


def head_changes(edit):
    """What a head edit adds to each attention layer's output weights: zero everywhere except the edited heads."""
    weights = output_weights({layer for layer, _ in edit})
    changes = {f"attention {layer}": torch.zeros_like(w) for layer, w in weights.items()}
    for (layer, head), times in edit.items():
        columns = slice(head * HEAD_SIZE, (head + 1) * HEAD_SIZE)
        changes[f"attention {layer}"][:, columns] = (times - 1) * weights[layer][:, columns]
    return changes


def ridge(X, y, weights, strength=0.01):
    """Least squares with a penalty on big numbers, solved with a formula (no gradient steps)."""
    A = X * np.sqrt(weights)[:, None]
    K = A @ A.T
    return A.T @ np.linalg.solve(K + strength * np.trace(K) / len(K) * np.eye(len(K)), y * np.sqrt(weights))


def calculated_read(place, n_inputs, leave_right, goal=6):
    """One number per input of this place, so that inputs x numbers moves the gap to +goal when its rule says "up", -goal for "down".

    With leave_right, answers already at least goal on the right side should not move at all.

    Fitted on the 600 questions of read_inputs. Keeps only the n_inputs that matter most.
    """
    table, saved = pd.read_csv(OUT / "stage4_inputs.csv"), np.load(OUT / "stage4_inputs.npz")
    X = saved[place].astype(np.float64) * saved[f"push {place}"][:, None]
    sign = np.where(table["rule_answer"] == "up", 1, -1)
    needed = sign * goal - table["gap"].to_numpy()
    if leave_right:
        needed = sign * np.maximum(goal - sign * table["gap"].to_numpy(), 0)
    group = table["rule"].str.split().str[0] + table["move_1"]
    balance = (1 / group.map(group.value_counts())).to_numpy()  # follow/reverse after an up/down day count equally
    balance = balance / balance.mean()
    first = ridge(X, needed, balance)
    keep = np.argsort(-np.abs(first) * X.std(0))[:n_inputs]
    read = np.zeros(X.shape[1])
    read[keep] = ridge(X[:, keep], needed, balance)
    return read


def calculated_changes(model, tokenizer, place, n_inputs, times, leave_right):
    """Read the rule's answer from this place's inputs and write it along "up minus down"."""
    up, down = (tokenizer.encode(word, add_special_tokens=False)[0] for word in ("up", "down"))
    write = (model.lm_head.weight[up] - model.lm_head.weight[down]).detach().float()
    read = torch.tensor(calculated_read(place, n_inputs, leave_right), dtype=torch.float32, device=model.device)
    return {place: times * torch.outer(write, read)}


def apply_changes(model, changes):
    """Add the changes next to the 8-bit weights, which stay as they are. They act at every position."""
    size = sum(int((c != 0).sum()) for c in changes.values())
    assert size <= WEIGHT_LIMIT, f"{size:,} weights changed, over the limit"
    print(f"{size:,} weights changed")
    for place, change in changes.items():
        kind, layer = place.split()
        layer = model.model.language_model.layers[int(layer)]
        module = layer.self_attn.o_proj if kind == "attention" else layer.mlp.down_proj
        change = change.to(torch.bfloat16)
        module.register_forward_hook(
            lambda module, x, out, change=change: out + torch.nn.functional.linear(x[0].to(change.dtype), change).to(out.dtype))


def shuffled(changes, seed=0):
    """The control: the same changed numbers, moved to random places in the same weights."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for place, change in changes.items():
        flat = change.flatten()
        values = flat[flat != 0]
        places = torch.randperm(flat.numel(), generator=generator, device=flat.device)[:values.numel()]
        out[place] = torch.zeros_like(flat).index_put_((places,), values).view_as(change)
    return out


def try_edit(attempt, which="build", control=False):
    """One attempt's answers on the build sample ("build") or on 2019 ("score"), or those of its random control."""
    model, tokenizer = load_gemma(bits=8)
    changes = head_changes(HEAD_EDITS[attempt]) if attempt in HEAD_EDITS else calculated_changes(model, tokenizer, *CALCULATED_EDITS[attempt])
    if control:
        changes = shuffled(changes)
    apply_changes(model, changes)
    questions = questions_with_labels()
    rows = build_sample(questions) if which == "build" else questions[questions["half"] == "score"]
    name = f"edit {attempt}" + (" random" if control else "")
    save_answers(OUT / f"stage4_{which}_{attempt}{'_random' if control else ''}.csv", rows, model, tokenizer, {name: None})

# ---------- step 11c: does it follow its rule when it picks the rule itself? (see plans/PLAN_11c.md) ----------

RULES = ["follow the 1-day move", "reverse the 1-day move", "follow the 5-day move", "reverse the 5-day move",
         "follow the 20-day move", "reverse the 20-day move", "none of these"]  # step 10's menu
RULE_START = '"rule": "'


@torch.no_grad()
def free_rule(model, tokenizer, row, conditions):
    """It picks the rule itself, one token at a time among the 7 allowed (as llama.cpp's forced format did), then answers.
    The evidence it cited is kept from the saved reply."""
    reply = row["reply"]
    cut = reply.index(RULE_START) + len(RULE_START)
    assert reply.index(ANSWER_START) > cut
    start = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True) + reply[:cut]
    encode = lambda text: tokenizer(text, add_special_tokens=False).input_ids
    ids = encode(start)
    options = {rule: encode(start + rule)[len(ids):] for rule in RULES}
    assert all(encode(start + rule)[:len(ids)] == ids for rule in RULES)
    step = 0
    while len(options) > 1:
        allowed = {tokens[step] for tokens in options.values()}
        if len(allowed) > 1:  # a real choice: one full pass
            so_far = next(iter(options.values()))[:step]
            logits = model(input_ids=torch.tensor([ids + so_far], device=model.device), logits_to_keep=1).logits[0, -1]
            pick = max(allowed, key=lambda token: logits[token].item())
            options = {rule: tokens for rule, tokens in options.items() if tokens[step] == pick}
        step += 1
    rule = next(iter(options))
    rest = reply[cut:]
    between = rest[rest.index('"'):rest.index(ANSWER_START) + len(ANSWER_START)]  # '",\n  "answer": "'
    picked = {**row, "reply": reply[:cut] + rule + between, "rule": rule}
    name = next(iter(conditions))
    return {name: {"free_rule": rule, "free_rule_answer": rule_answer(picked),
                   **steered_answers(model, tokenizer, picked, {name: None})[name]}}


def load_version(version):
    """8-bit Gemma: unchanged, with edit 6, with its random control, or with the LoRA."""
    model, tokenizer = load_gemma(bits=8)
    if version == "lora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, LORA).get_base_model()
        model.eval()
    elif version in ("edit", "random"):
        changes = calculated_changes(model, tokenizer, *CALCULATED_EDITS[6])
        apply_changes(model, shuffled(changes) if version == "random" else changes)
    else:
        assert version == "unchanged", version
    return model, tokenizer


def free_rules(version, which="score"):
    """Each version (unchanged, edit, random, lora) picks its rule and answers: on 2019 ("score"),
    or on 10 build questions ("check") to see that it runs."""
    model, tokenizer = load_version(version)
    questions = questions_with_labels()
    rows = build_sample(questions).head(10) if which == "check" else questions[questions["half"] == "score"]
    save_answers(OUT / f"step11c_{which}_{version}.csv", rows, model, tokenizer, {version: None}, answers=free_rule)


# ---------- step 13c: do the edits change the evidence it cites? (see plans/PLAN_13.md) ----------

CITED = re.compile(r'"day":\s*(-?\d+),\s*"field":\s*"(\w+)",\s*"value":\s*(-?[\d.]+)')


@torch.no_grad()
def evidence_choices(model, tokenizer, row):
    """At each token of the saved evidence (the reply up to "rule"), the most likely next token. One full pass."""
    encode = lambda text: tokenizer(text, add_special_tokens=False).input_ids
    prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True)
    start, ids = encode(prompt), encode(prompt + row["reply"][:row["reply"].index(RULE_START)])
    assert ids[:len(start)] == start
    n = len(ids) - len(start)
    logits = model(input_ids=torch.tensor([ids], device=model.device), logits_to_keep=n + 1).logits[0, :-1]
    return {"saved": ids[len(start):], "choices": logits.argmax(-1).tolist()}


def read_choices(version):
    path = OUT / f"step13c_choices_{version}.jsonl"
    return {tuple(r["key"]): r for r in map(json.loads, open(path, encoding="utf-8"))} if path.exists() else {}


def evidence(version):
    """13c part 1: evidence_choices on 2019's 1,296 questions. Saved after each one, so a stopped run carries on."""
    done = read_choices(version)
    model, tokenizer = load_version(version)
    questions = questions_with_labels()
    rows = questions[questions["half"] == "score"]
    start = time.time()
    with open(OUT / f"step13c_choices_{version}.jsonl", "a", encoding="utf-8") as out:
        for i, (_, row) in enumerate(rows.iterrows()):
            key = [row["run"], row["market"], str(row["day"].date())]
            if tuple(key) not in done:
                out.write(json.dumps({"key": key, **evidence_choices(model, tokenizer, row)}) + "\n")
                out.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1} of {len(rows)} questions, {(time.time() - start) / 60:.0f} min", flush=True)


def wrong_numbers(text, table):
    """How many cited numbers don't match the table. A citation the table doesn't have (a day or field outside it) counts as wrong."""
    from llm_harness.checks import wrong_citations

    cited = [{"day": int(d), "field": f, "value": float(v)} for d, f, v in CITED.findall(text)]
    fine = [c for c in cited if -20 <= c["day"] <= -1 and c["field"] in ("open", "high", "low", "close")]
    return len(cited), wrong_citations(fine, table) + len(cited) - len(fine)


@torch.no_grad()
def written_evidence(version, most=20):
    """13c part 2: where its choices differ from the unchanged model's, it writes the evidence itself from the first
    different token. At most `most` questions, in a fixed random order. Its cited numbers are checked against the table."""
    import random

    from llm_harness import explained
    from llm_harness.questions import days_before
    from llm_harness.run_feedback import load

    mine, unchanged = read_choices(version), read_choices("unchanged")
    assert len(mine) == len(unchanged) == 1296
    differ = sorted(key for key in mine if mine[key]["choices"] != unchanged[key]["choices"])
    picks = random.Random(0).sample(differ, min(most, len(differ)))
    path = OUT / f"step13c_written_{version}.csv"
    done = set(zip(*pd.read_csv(path)[["run", "market", "day"]].T.to_numpy())) if path.exists() else set()
    picks = [key for key in picks if key not in done]  # saved after each one, so a stopped run carries on
    model, tokenizer = load_version(version)
    questions = load_all_runs()
    markets = {dataset: load(dataset) for dataset in ("planted", "real")}
    for n, (run, market, day) in enumerate(picks):
        row = questions[(questions["run"] == run) & (questions["market"] == market) & (questions["day"] == day)].iloc[0]
        table = explained.rescaled(days_before(markets[run.split("_")[0]][market], pd.Timestamp(day)))
        saved, choices = mine[run, market, day]["saved"], mine[run, market, day]["choices"]
        first = next(i for i, (a, b) in enumerate(zip(choices, unchanged[run, market, day]["choices"])) if a != b)
        prompt = tokenizer(tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True),
                           add_special_tokens=False).input_ids
        ids = torch.tensor([prompt + saved[:first] + [choices[first]]], device=model.device)
        new = model.generate(input_ids=ids, max_new_tokens=150, do_sample=False, stop_strings=['"rule"'], tokenizer=tokenizer)
        written = tokenizer.decode(saved[:first] + [choices[first]] + new[0, ids.shape[1]:].tolist())
        saved_text = row["reply"][:row["reply"].index(RULE_START)]
        pd.DataFrame([{"run": run, "market": market, "day": day, "first different token": first, "written": written,
                       **dict(zip(["cited", "wrong"], wrong_numbers(written, table))),
                       **dict(zip(["saved cited", "saved wrong"], wrong_numbers(saved_text, table)))}]
                     ).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{n + 1} of {len(picks)} left", flush=True)


# ---------- step 14: the edits as llama.cpp adapters, for whole replies (see plans/PLAN_14.md) ----------

def save_adapter(version):
    """Edit 6 ("edit") or its random control ("random") as a PEFT LoRA, so llama.cpp's converter can read it.
    A is the whole change and B the identity, so B @ A is the change exactly (the control isn't low-rank)."""
    from safetensors.torch import save_file

    model, tokenizer = load_gemma(bits=8)
    changes = calculated_changes(model, tokenizer, *CALCULATED_EDITS[6])
    changes = shuffled(changes) if version == "random" else changes
    (place, change), = changes.items()
    kind, layer = place.split()
    module = f"language_model.layers.{layer}." + ("self_attn.o_proj" if kind == "attention" else "mlp.down_proj")
    change = change.to(torch.bfloat16).float().cpu()  # as the hook applied it
    rank = change.shape[0]
    folder = OUT / f"adapter_{version}"
    folder.mkdir(exist_ok=True)
    save_file({f"base_model.model.model.{module}.lora_A.weight": change.contiguous(),
               f"base_model.model.model.{module}.lora_B.weight": torch.eye(rank)}, folder / "adapter_model.safetensors")
    config = json.loads((LORA / "adapter_config.json").read_text())
    config.update(r=rank, lora_alpha=rank, target_modules=".*" + re.escape(module))  # scale alpha / r = 1
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2))
    print(f"{int((change != 0).sum()):,} weights changed -> {folder}")


if __name__ == "__main__":
    if "adapter" in sys.argv:
        save_adapter(sys.argv[2])
    elif "evidence" in sys.argv and "write" in sys.argv:
        written_evidence(sys.argv[2])
    elif "evidence" in sys.argv:
        evidence(sys.argv[2])
    elif "rules" in sys.argv:
        free_rules(sys.argv[2], "check" if "check" in sys.argv else "score")
    elif "reproduce" in sys.argv:
        reproduce(bits=8 if "8" in sys.argv else 4)
    elif "activations" in sys.argv:
        save_activations()
    elif "probes" in sys.argv:
        probes()
    elif "t3check" in sys.argv:
        t3_check()
    elif "steer" in sys.argv:
        steer("score" if "score" in sys.argv else "build")
    elif "choose" in sys.argv:
        choose_strengths()
    elif "lora" in sys.argv and "train" in sys.argv:
        train_lora()
    elif "lora" in sys.argv:
        lora_answers("score" if "score" in sys.argv else "build")
    elif "inputs" in sys.argv:
        read_inputs()
    elif "edit" in sys.argv:
        try_edit(int(sys.argv[2]), "score" if "score" in sys.argv else "build", "random" in sys.argv)
    elif "heads" in sys.argv:
        head_votes()
    else:
        print(__doc__)
