"""Is MergOPT's perturbation doing anything? Measured, on the real model and real batches.

MergOPT is SAM's two-point scheme with the ascent step replaced by a merge-offset draw: perturb,
take the gradient there, update at the clean weights. It therefore has exactly one way to be inert
while looking correctly wired -- if the gradient at the perturbed point is the same gradient, the
update is the base optimizer's and nothing about merging entered it.

So the number that matters is the cosine between the clean-point and perturbed-point gradients. At
1.00 the method is a no-op whatever the code does; the further below, the more of the loss
landscape the offset is actually probing. Everything else here exists to interpret that one number:
the coefficient that was drawn, the size of the offset against the weights it displaces, and what
the loss does at the perturbed point.

    python slurm/mergopt_probe.py --vision-config slurm/v8_mergopt_4k.yaml --task MNIST --steps 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from merge_and_rebase.data.templates import get_templates
from merge_and_rebase.data.vision_loaders import build_vision_loaders, load_hf_splits
from merge_and_rebase.eval.datasets.vision8_14_20 import _vision_spec
from merge_and_rebase.finetune._vision_runtime import build_image_encoder
from merge_and_rebase.finetune.optimizers import MergOPT
from merge_and_rebase.finetune.strategies.registry import get_strategy
from merge_and_rebase.models import OpenClipBuildConfig


def get(cfg: dict, path: str, default=None):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vision-config", required=True)
    p.add_argument("--task", default="MNIST")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import yaml

    raw = yaml.safe_load(Path(args.vision_config).read_text())
    cfg = dict(raw.get("common", raw))
    device = torch.device(args.device)

    opt_cfg = dict(get(cfg, "train.optimizer", {}) or {})
    name = str(opt_cfg.get("name", "adamw"))
    print(f"train.optimizer = {json.dumps(opt_cfg)}")
    if name.lower() != "mergopt":
        print(f"\n!! train.optimizer.name is '{name}', not 'mergopt'. "
              f"This config never builds a MergOPT, which alone explains a result "
              f"identical to plain fine-tuning.")
        return

    build_cfg = OpenClipBuildConfig(
        loader="openclip",
        model_name=str(get(cfg, "backbone.clip_model", "ViT-B-32")),
        pretrained=str(get(cfg, "backbone.clip_pretrained", "openai")),
        device=str(args.device), dtype="fp32",
        prompt_templates=get_templates(args.task),
    )
    model = build_image_encoder(build_cfg=build_cfg, device=device)

    hf_path, hf_config, split_map = _vision_spec(args.task)
    splits = load_hf_splits(hf_path, config=hf_config, requested_splits=list(set(split_map.values())))
    loaders = build_vision_loaders(
        splits, hf_path, preprocess=model.clip_model.preprocess, ft_epochs=1, split_map=split_map,
        batch_size=int(get(cfg, "data.batch_size", 128)),
        num_workers=int(get(cfg, "data.num_workers", 4)),
        val_fraction=float(get(cfg, "data.val_fraction", 0.1)),
        seed=int(get(cfg, "seed", 42)),
    )
    model.clip_model.build_zeroshot_text_features(list(loaders.classnames), build_cfg)

    strategy = get_strategy(str(get(cfg, "strategy.name", "full")))
    opt, _sched, info = strategy.configure(
        model=model, lr=float(get(cfg, "train.lr", 1e-5)),
        weight_decay=float(get(cfg, "train.weight_decay", 0.0)),
        warmup_length=0, steps=100, optimizer=name, optimizer_cfg=opt_cfg,
        device=device, strategy_cfg=get(cfg, "strategy", {}),
        loaders=loaders, build_cfg=build_cfg, task=args.task,
    )
    if not isinstance(opt, MergOPT):
        print(f"\n!! the strategy returned {type(opt).__name__}, not MergOPT. "
              f"optimizer_cfg is not reaching build_optimizer.")
        return
    print(f"optimizer: {opt}")
    print(f"trainable: {info.get('trainable_params'):,}\n")

    params = [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
    weight_norm = float(sum(p.detach().double().pow(2).sum() for p in params) ** 0.5)

    def grads() -> tuple[torch.Tensor, float]:
        flat = torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float()
            for p in params
        ])
        return flat, float(flat.norm())

    print(f"{'step':<6}{'coef':>8}{'|z|/|W|':>10}{'loss_clean':>12}{'loss_pert':>11}"
          f"{'cos(g_clean,g_pert)':>22}")
    print("-" * 69)
    rows = []
    iterator = iter(loaders.train)
    for step in range(args.steps):
        x, y = next(iterator)
        x, y = x.to(device), y.to(device)

        opt.zero_grad(set_to_none=True)
        loss_clean = F.cross_entropy(model(x), y)
        loss_clean.backward()
        g_clean, n_clean = grads()

        before = [p.detach().clone() for p in params]
        coef = opt.perturb()[0]
        shift = float(
            sum((p.detach() - b).double().pow(2).sum() for p, b in zip(params, before, strict=True)) ** 0.5
        )

        opt.zero_grad(set_to_none=True)
        loss_pert = F.cross_entropy(model(x), y)
        loss_pert.backward()
        g_pert, n_pert = grads()
        opt.restore()

        cos = float(torch.dot(g_clean, g_pert) / max(n_clean * n_pert, 1e-30))
        rows.append({"coef": coef, "rel_shift": shift / weight_norm,
                     "loss_clean": float(loss_clean), "loss_pert": float(loss_pert), "cos": cos})
        print(f"{step:<6}{coef:>8.2f}{shift / weight_norm:>10.2e}{float(loss_clean):>12.4f}"
              f"{float(loss_pert):>11.4f}{cos:>22.6f}")

    mean_cos = sum(r["cos"] for r in rows) / len(rows)
    mean_shift = sum(r["rel_shift"] for r in rows) / len(rows)
    mean_dloss = sum(r["loss_pert"] - r["loss_clean"] for r in rows) / len(rows)
    print(f"\nmean cos(g_clean, g_pert) = {mean_cos:.6f}")
    print(f"mean |offset| / |weights| = {mean_shift:.3e}")
    print(f"mean loss(pert) - loss(clean) = {mean_dloss:+.4f}")
    if mean_cos > 0.999:
        print("\n  VERDICT: the offset does not move the gradient. MergOPT is a no-op at this b;\n"
              "           raise train.optimizer.b until the cosine drops well below 1.")
    elif mean_cos > 0.99:
        print("\n  VERDICT: the gradient barely moves. The method is active but far too weak to\n"
              "           change the trained solution; raise b.")
    else:
        print("\n  VERDICT: the offset genuinely changes the gradient, so the optimizer is doing\n"
              "           its job and a null result is about hyperparameters or budget, not wiring.")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(
            {"config": args.vision_config, "task": args.task, "optimizer": opt_cfg,
             "mean_cos": mean_cos, "mean_rel_shift": mean_shift, "steps": rows}, indent=2))


if __name__ == "__main__":
    main()
