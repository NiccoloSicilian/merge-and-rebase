"""Decode and score TRACE experts, singly or merged with Task Arithmetic.

The training loop scores held-out token likelihood, which is a proxy: TRACE is
reported as accuracy, ROUGE-L and SARI over *generated* text. This is where the
numbers that compare to a paper come from.

    # one expert on its own task
    python -m merge_and_rebase.eval.trace_eval \\
        --experts src/checkpoints/subspace_trace7_llama32_1b/meta-llama__Llama-3.2-1B-Instruct \\
        --tasks scienceqa

    # the merged model, Task Arithmetic at a given coefficient
    python -m merge_and_rebase.eval.trace_eval --experts <dir> --alpha 0.3 --tasks all

    # the coefficient search the papers run, on dev
    python -m merge_and_rebase.eval.trace_eval --experts <dir> --tasks all \\
        --split dev --alpha-search 0.1,1.0,0.1

``--alpha`` merges every expert found and evaluates that one model on every
task. Without it each task is evaluated against its own expert, which gives the
"Expert" column; the base model is used for any task whose checkpoint is
missing, so a partial run still reports something and says what it skipped.

Generation is greedy by default. ``--repeats`` with ``--temperature`` samples
instead, matching the three decoding repeats the papers average over; on the
deterministic tasks the repeats are identical and only cost time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from ..data.trace_loaders import TRACE_METRICS, TRACE_TASKS, build_trace_task_data, canonical_task
from .trace_metrics import mean_score, score_task


# SMAT's per-task decoding, from the TASKS dict in their experiments/trace_llm.py.
# Matching it matters in both directions and neither is obvious:
#
#   ScienceQA at 100 tokens, not 16. Their extractor accepts "the final answer
#   is X" anywhere in the generation, so a model may reason first and commit
#   last; a 16-token budget truncates it mid-reasoning and scores a correct
#   model wrong.
#
#   MeetingBank and 20Minuten at 150, not 256. ROUGE and SARI are F-measures,
#   so over-generating against a ~70-token reference costs precision. A larger
#   budget is not a safer default here, it is a worse score.
_DECODING: dict[str, dict[str, float]] = {
    "C-STANCE":    {"max_new_tokens": 20,  "temperature": 0.0},
    "FOMC":        {"max_new_tokens": 20,  "temperature": 0.0},
    "NumGLUE-cm":  {"max_new_tokens": 20,  "temperature": 0.0},
    "NumGLUE-ds":  {"max_new_tokens": 20,  "temperature": 0.0},
    "ScienceQA":   {"max_new_tokens": 100, "temperature": 0.5},
    "MeetingBank": {"max_new_tokens": 150, "temperature": 0.7},
    "20Minuten":   {"max_new_tokens": 150, "temperature": 0.7},
}


def _load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """The materialised weights out of a train_text checkpoint."""

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} is not a checkpoint payload")
    state = payload.get("state_dict")
    if state is None:
        raise ValueError(
            f"{path} has no 'state_dict' (format={payload.get('format')!r}). "
            "Only save_format='full' checkpoints can be evaluated here."
        )
    return state


def _expert_path(experts: Path, task: str, checkpoint_name: str) -> Path | None:
    """Where this task's checkpoint actually is.

    `train_text` lower-cases the task it is given -- `--tasks scienceqa` -- and
    names the output directory with it, while the canonical spelling here is
    `ScienceQA`. Resolving only the canonical name finds nothing and silently
    falls back to the base model, which scores a number that looks like a
    result and is not one.
    """

    for name in dict.fromkeys(
        (task, task.lower(), task.replace("-", "_"), task.lower().replace("-", "_"))
    ):
        candidate = experts / name / checkpoint_name
        if candidate.exists():
            return candidate
    return None


def _hub_expert_state(template: str, task: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """An expert published as a full model on the hub, as a state dict.

    SMAT released its TRACE experts as ordinary model repos
    (`yanggangu/Llama-3.2-1B-Instruct-{FT,SMAT}-{task}`), which makes them far
    more useful than their printed table: scoring *their* checkpoints with
    *this* harness removes the codebase from the comparison. A number measured
    by a different scorer -- different ROUGE variant, different answer
    extraction, different decoding -- is not on the same scale as ours, and the
    only way to know by how much is to run theirs through ours.
    """

    from transformers import AutoModelForCausalLM

    repo = template.format(task=task)
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    del model
    return state


def _task_vector(base: dict[str, torch.Tensor], tuned: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key: (tuned[key].float() - value.float())
        for key, value in base.items()
        if key in tuned and tuned[key].shape == value.shape
    }


def build_model(
    *,
    model_name: str,
    experts: Path | None,
    checkpoint_name: str,
    tasks: list[str],
    alpha: float | None,
    device: torch.device,
    dtype: torch.dtype,
    expert_template: str | None = None,
    method: str = "task_arithmetic",
    method_params: dict | None = None,
    log=print,
):
    """The base model, one expert, or the Task Arithmetic merge of all experts.

    Returns ``(model, tokenizer, per_task_state)`` where ``per_task_state`` maps
    a task to the state dict to load before evaluating it -- empty when one
    merged model serves every task.
    """

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only generation must pad on the left, or the model continues from
    # padding instead of from the prompt.
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.config.use_cache = True

    if experts is None and expert_template is None:
        log("no --experts: evaluating the pretrained model")
        return model.to(device).eval(), tokenizer, {}

    if expert_template is not None:
        log(f"experts from the hub: {expert_template}")
        loader = lambda task: _hub_expert_state(expert_template, task, dtype)
        found = {task: expert_template.format(task=task) for task in tasks}
    else:
        loader = lambda task: _load_state_dict(found[task])
        found = {
            task: path
            for task in tasks
            if (path := _expert_path(experts, task, checkpoint_name)) is not None
        }
    missing = [task for task in tasks if task not in found]
    if missing:
        log(
            f"WARNING: no {checkpoint_name} under {experts} for {missing}; "
            f"the PRETRAINED model is scored for those tasks -- that is a "
            f"baseline number, not an expert one"
        )
    if not found:
        return model.to(device).eval(), tokenizer, {}

    if alpha is None:
        log(f"per-task experts: {sorted(found)}")
        return model.to(device).eval(), tokenizer, {t: loader(t) for t in found}

    base_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if method == "task_arithmetic":
        # Kept as its own path rather than routed through the registry: the
        # reported TRACE numbers came from these lines, and the registry's
        # key filter covers a slightly different set, so sharing the code
        # would move a published result for no gain.
        merged = {key: value.float().clone() for key, value in base_state.items()}
        for task in sorted(found):
            vector = _task_vector(base_state, loader(task))
            for key, delta in vector.items():
                merged[key] += alpha * delta
            log(f"  + {task}: {len(vector)} tensors")
        log(f"task arithmetic over {len(found)} experts at alpha={alpha}")
    else:
        from ..merge.registry import get_method, list_methods

        try:
            impl = get_method(method)
        except Exception as exc:  # unknown name: say which ones exist
            raise ValueError(
                f"unknown merge method {method!r}; available: {sorted(list_methods())}"
            ) from exc
        # fp32 on both sides, and float tensors only. The base is loaded in the
        # evaluation dtype -- fp16 by default -- while an expert checkpoint is
        # saved in fp32, and `assert_compatible` refuses the mismatch where the
        # Task Arithmetic path never saw it because it cast as it subtracted.
        # Casting the experts down instead would quantise the delta, which is a
        # small correction to a large weight.
        base_f32 = {
            key: value.float() for key, value in base_state.items()
            if value.is_floating_point()
        }
        tuned_states = [
            {
                key: value.float() for key, value in loader(task).items()
                if value.is_floating_point()
            }
            for task in sorted(found)
        ]
        log(f"{method} over {len(tuned_states)} experts at alpha={alpha}, "
            f"params={method_params or {}}")
        merged = impl.merge(
            base=base_f32,
            tuned=tuned_states,
            alpha=float(alpha),
            strict=False,
            method_params=dict(method_params or {}),
        )
        del tuned_states, base_f32

    model.load_state_dict(
        {k: (merged[k] if k in merged else v).to(v.dtype) for k, v in base_state.items()}
    )
    return model.to(device).eval(), tokenizer, {}


@torch.no_grad()
def generate(
    *,
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    max_length: int,
    batch_size: int,
    device: torch.device,
    temperature: float,
    log=print,
) -> list[str]:
    """Continuations only, with the prompt stripped off."""

    outputs: list[str] = []
    started = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            # The full prompt budget, NOT `max_length - max_new_tokens`.
            # Training gave the prompt `max_length - len(answer)` tokens, so on
            # MeetingBank (median answer 70) it saw ~442 tokens of transcript;
            # reserving the 256-token generation budget out of the same 512 left
            # only 256 here. Since truncation is from the left, the model lost
            # the opening of the item -- where the bill title is -- and summarised
            # the procedural tail instead. A decoder-only model has no reason to
            # charge generation against the prompt window anyway.
            max_length=max(1, max_length),
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
        )
        width = encoded["input_ids"].shape[1]
        outputs.extend(
            tokenizer.decode(row[width:], skip_special_tokens=True) for row in generated
        )
        if start and start % (batch_size * 20) == 0:
            rate = (start + len(chunk)) / max(time.time() - started, 1e-6)
            log(f"    {start + len(chunk)}/{len(prompts)} ({rate:.1f}/s)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--experts", type=Path, default=None,
                        help="directory holding <task>/<checkpoint-name>")
    parser.add_argument("--checkpoint-name", default="subspace_last_ep.pt")
    parser.add_argument("--expert-template", default=None, metavar="REPO",
                        help="hub repo pattern with {task}, e.g. "
                             "'yanggangu/Llama-3.2-1B-Instruct-FT-{task}'. "
                             "Overrides --experts.")
    parser.add_argument("--tasks", default="all", help="comma-separated, or 'all'")
    parser.add_argument("--split", default="eval", choices=("eval", "dev", "train"))
    parser.add_argument("--method", default="task_arithmetic",
                        help="merge method: task_arithmetic (default), weighted_average, "
                             "ties_merge, dare_merge, isoc_merge, tsv_merge, ...")
    parser.add_argument("--method-params", default=None, metavar="JSON",
                        help='method parameters, e.g. \'{"topk": 0.5}\' for TIES '
                             'or \'{"drop_rate": 0.3}\' for DARE')
    parser.add_argument("--alpha", type=float, default=None,
                        help="Task Arithmetic coefficient; omit to score each expert alone")
    parser.add_argument("--alpha-search", default=None,
                        help="min,max,step -- evaluates each and reports the best mean")
    parser.add_argument("--limit", type=int, default=None, help="first N examples per task")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=-1.0,
                        help="-1 uses SMAT's per-task value (greedy for the "
                             "letter/number tasks, 0.5 on ScienceQA, 0.7 on "
                             "MeetingBank and 20Minuten); 0 forces greedy "
                             "everywhere, which is reproducible but not theirs")
    parser.add_argument("--dtype", default="float16", choices=("float16", "float32", "bfloat16"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dump", type=int, default=0, metavar="N",
                        help="print the first N (prompt tail, generation, gold) "
                             "triples per task. A score far below chance is "
                             "almost always the extractor reading nothing, not "
                             "the model being wrong, and only the raw text says "
                             "which.")
    parser.add_argument("--with-base", action="store_true",
                        help="also score the pretrained model on the same tasks, "
                             "and report the difference")
    parser.add_argument("--out", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()

    tasks = (
        list(TRACE_TASKS) if args.tasks.strip().lower() == "all"
        else [canonical_task(t) for t in args.tasks.split(",") if t.strip()]
    )
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    dtype = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]

    alphas: list[float | None]
    if args.alpha_search:
        low, high, step = (float(x) for x in args.alpha_search.split(","))
        count = int(round((high - low) / step)) + 1
        alphas = [round(low + i * step, 6) for i in range(count)]
    else:
        alphas = [args.alpha]

    results: dict[str, Any] = {
        "model": args.model, "split": args.split, "checkpoint": args.checkpoint_name,
        "tasks": tasks, "runs": [],
    }

    # (label, experts, alpha). The base run is the same code path with no
    # experts: scoring it here rather than in a second job keeps the two
    # numbers on the same split, the same prompts and the same decoding, which
    # is the only way the difference between them means anything.
    runs: list[tuple[str, Path | None, float | None]] = []
    if args.with_base:
        runs.append(("base", None, None))
    for alpha in alphas:
        if args.experts is None and args.expert_template is None:
            # No checkpoints to load, so this run IS the baseline whatever the
            # other flags say. Labelling it "experts" put a header over the
            # pretrained model's scores that read like fine-tuned ones.
            label = "base"
        elif alpha is None:
            label = "experts"
        else:
            label = f"alpha={alpha}"
        runs.append((label, args.experts, alpha))

    for label, experts, alpha in runs:
        print(f"\n=== {label} ===", flush=True)
        model, tokenizer, per_task = build_model(
            model_name=args.model, experts=experts,
            checkpoint_name=args.checkpoint_name, tasks=tasks, alpha=alpha,
            device=device, dtype=dtype,
            expert_template=None if label == "base" else args.expert_template,
            method=args.method,
            method_params=json.loads(args.method_params) if args.method_params else None,
        )
        scores: dict[str, float] = {}
        for task in tasks:
            if task in per_task:
                model.load_state_dict(
                    {k: v.to(dtype=dtype) for k, v in per_task[task].items()}, strict=False
                )
                model.to(device)
            data = build_trace_task_data(task=task, split=args.split, max_samples=args.limit)
            decoding = _DECODING[task]
            budget = int(decoding["max_new_tokens"])
            # --temperature overrides; -1 keeps SMAT's per-task value.
            temperature = (
                float(decoding["temperature"]) if args.temperature < 0
                else args.temperature
            )
            repeats = []
            for repeat in range(max(1, args.repeats)):
                predictions = generate(
                    model=model, tokenizer=tokenizer, prompts=data.prompts,
                    max_new_tokens=budget, max_length=args.max_length,
                    batch_size=args.batch_size, device=device,
                    temperature=temperature,
                )
                if args.dump and repeat == 0:
                    for prompt, got, want in list(
                        zip(data.prompts, predictions, data.answers)
                    )[: args.dump]:
                        print(f"    --- {task}")
                        print(f"    prompt ...{prompt[-160:]!r}")
                        print(f"    got     {got[:160]!r}")
                        print(f"    gold    {want[:160]!r}")
                repeats.append(score_task(
                    task=task, predictions=predictions,
                    golds=data.answers, prompts=data.prompts,
                ))
                if args.repeats > 1:
                    print(f"  {task} repeat {repeat + 1}: {repeats[-1]:.2f}", flush=True)
            scores[task] = sum(repeats) / len(repeats)
            print(f"  {task:<13} {TRACE_METRICS[task]:<9} {scores[task]:6.2f} "
                  f"({len(data.prompts)} examples)", flush=True)
        average = mean_score(scores.values())
        print(f"  {'MEAN':<13} {'':<9} {average:6.2f}", flush=True)
        results["runs"].append(
            {"label": label, "alpha": alpha, "scores": scores, "mean": average}
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scored = [r for r in results["runs"] if r["label"] != "base"]
    base_run = next((r for r in results["runs"] if r["label"] == "base"), None)

    if base_run is not None and scored:
        # Side by side on the same rows: a task where the pretrained model is
        # already strong says nothing about the fine-tuning, and that is only
        # visible next to it.
        print(f"\n{'task':<14}{'base':>8}{'tuned':>8}{'delta':>9}")
        for task in tasks:
            b, t = base_run["scores"].get(task), scored[0]["scores"].get(task)
            if b is None or t is None:
                continue
            print(f"{task:<14}{b:>8.2f}{t:>8.2f}{t - b:>+9.2f}")
        print(f"{'MEAN':<14}{base_run['mean']:>8.2f}{scored[0]['mean']:>8.2f}"
              f"{scored[0]['mean'] - base_run['mean']:>+9.2f}")

    if len(scored) > 1:
        best = max(scored, key=lambda r: r["mean"])
        print(f"\nbest: alpha={best['alpha']} mean={best['mean']:.2f}")
        results["best"] = best
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
