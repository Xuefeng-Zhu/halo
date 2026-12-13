"""GRPO with LoRA on the merged start checkpoint, rewards from ``rewards.py`` (TRL GRPOTrainer).

Runs inside the SageMaker job (``job.sh``) and in a CPU plumbing test with a tiny model.
Generation uses ``model.generate`` (no vLLM): one A10G, 4 prompts x 4 completions per step.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rewards  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
           "out_proj", "gate_proj", "up_proj", "down_proj"]


class StepTimer(TrainerCallback):
    """Print one parseable line per optimizer step (the orchestrator tails these)."""

    def __init__(self):
        self.start = None
        self.first = None

    def on_step_begin(self, args, state, control, **kwargs):
        self.start = time.time()
        self.first = self.first or self.start

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or "reward" not in logs:
            return
        keep = {k: round(v, 4) for k, v in logs.items() if isinstance(v, (int, float)) and (
            k.startswith("rewards/") or k in {"reward", "reward_std", "loss", "kl", "frac_reward_zero_std",
                                              "completions/mean_length", "completions/clipped_ratio", "grad_norm", "kl"})}
        elapsed = time.time() - self.start if self.start else 0.0
        print(f"GRPO_STEP step={state.global_step} step_seconds={elapsed:.1f} "
              + " ".join(f"{k}={v}" for k, v in keep.items()), flush=True)


class NonFiniteGradGuard(TrainerCallback):
    """Skip the optimizer update when any gradient is NaN/Inf (checked after gradient clipping).

    The first 400-step Modal run logged grad_norm=nan at step 67 while the loss was finite (0.0053).
    The update went through, the LoRA weights became non-finite, and the next generate() crashed in
    sampling ("probability tensor contains either inf, nan or element < 0"). Zeroing the gradients is
    not enough, because Adam would still step with its momentum. Here the inner optimizer's step is
    replaced by a no-op for that update, so neither the parameters nor the Adam moments change.
    The LR scheduler still advances by one step, which is negligible.
    """

    def __init__(self):
        self.skipped = 0

    @staticmethod
    def _inner(optimizer):
        return getattr(optimizer, "optimizer", optimizer)   # unwrap accelerate's AcceleratedOptimizer

    def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kwargs):
        bad = []
        if model is not None:
            for name, param in model.named_parameters():
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    bad.append(name)
        if not bad or optimizer is None:
            return
        inner = self._inner(optimizer)
        if not hasattr(inner, "_grpo_original_step"):
            inner._grpo_original_step = inner.step
            inner._grpo_skip_step = False

            def step(*a, **k):
                if inner._grpo_skip_step:
                    return None
                return inner._grpo_original_step(*a, **k)

            inner.step = step
        inner._grpo_skip_step = True
        self.skipped += 1
        print(f"GRPO_SKIP_UPDATE step={state.global_step + 1} nonfinite_grad_tensors={len(bad)} "
              f"first={bad[0]} skipped_total={self.skipped}", flush=True)

    def on_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        inner = self._inner(optimizer) if optimizer is not None else None
        if inner is not None and getattr(inner, "_grpo_skip_step", False):
            inner._grpo_skip_step = False


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--adapter_out", required=True)
    p.add_argument("--max_steps", type=int, default=200)
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.02)
    p.add_argument("--num_generations", type=int, default=4)
    p.add_argument("--prompts_per_step", type=int, default=4)
    p.add_argument("--micro_batch", type=int, default=4, help="completions per forward/backward")
    p.add_argument("--max_completion_length", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--save_steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--cpu", action="store_true", help="CPU plumbing test (fp32, no checkpointing)")
    p.add_argument("--generation_batch_size", type=int, default=0,
                   help="completions generated per rollout round (0 = one optimizer step)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rewards.MAX_COMPLETION_TOKENS = args.max_completion_length
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    dtype = torch.float32 if args.cpu else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa")
    dataset = load_dataset("json", data_files=args.prompts, split="train")
    dataset = dataset.select_columns(["prompt", "gold", "bucket"])
    completions_per_step = args.prompts_per_step * args.num_generations
    if completions_per_step % args.micro_batch:
        raise SystemExit("prompts_per_step * num_generations must be a multiple of micro_batch")
    present = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    targets = [t for t in TARGETS if t in present]
    peft_config = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                             target_modules=targets, task_type="CAUSAL_LM")
    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=min(5, max(0, args.max_steps // 10)),
        weight_decay=0.0,
        max_grad_norm=1.0,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        num_generations=args.num_generations,
        **({"generation_batch_size": args.generation_batch_size} if args.generation_batch_size else {}),
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=1.0,
        beta=args.beta,
        loss_type="dapo",
        epsilon=0.2,
        epsilon_high=0.28,
        scale_rewards="group",
        mask_truncated_completions=True,
        reward_weights=list(rewards.REWARD_WEIGHTS),
        bf16=not args.cpu,
        use_cpu=args.cpu,
        gradient_checkpointing=not args.cpu,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = GRPOTrainer(
        model=model, reward_funcs=list(rewards.REWARD_FUNCS), args=config, train_dataset=dataset,
        processing_class=tokenizer, peft_config=peft_config, callbacks=[StepTimer(), NonFiniteGradGuard()],
    )
    checkpoints = sorted(Path(args.output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    resume = bool(checkpoints and (checkpoints[-1] / "trainer_state.json").is_file())
    print(f"GRPO_CONFIG {json.dumps({**vars(args), 'targets': targets, 'resume': resume})}", flush=True)
    started = time.time()
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(args.adapter_out)
    print(f"GRPO_DONE steps={trainer.state.global_step} seconds={time.time() - started:.0f}", flush=True)


if __name__ == "__main__":
    main()
