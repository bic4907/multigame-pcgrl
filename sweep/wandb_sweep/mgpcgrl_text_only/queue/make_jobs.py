"""sweep YAML(train_encoder / train_pcgrl / eval_pcgrl) grid 를 의존성 있는 job 목록(jobs.json)으로 변환한다.

wandb grid sweep 은 단계 간 의존성(encoder → train → eval)을 모르기 때문에,
GPU 가 놀지 않도록 NAS 공유 큐(worker.py)로 실행한다. YAML 이 실험 명세의 단일 출처다.

usage:
    python sweep/wandb_sweep/mgpcgrl_text_only/queue/make_jobs.py --out <queue_dir>/jobs.json
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
SWEEP_DIR = HERE.parent / "fewshot"
STAGES = [("enc", "train_encoder.yaml"), ("train", "train_pcgrl.yaml"), ("eval", "eval_pcgrl.yaml")]


def grid(params: dict):
    """wandb sweep parameters → [{key: value}] (Cartesian product)."""
    keys, choices = [], []
    for k, spec in params.items():
        keys.append(k)
        choices.append(spec["values"] if "values" in spec else [spec["value"]])
    return [dict(zip(keys, combo)) for combo in itertools.product(*choices)]


def fold_of(args: dict) -> str:
    if "unseen_games" in args:
        return args["unseen_games"]
    return re.search(r"unseen-([^_]+)", args["encoder.ckpt_name"]).group(1)


def job_id(stage: str, args: dict) -> str:
    if stage == "enc":
        return f"enc_{fold_of(args)}"
    return f"{stage}_{fold_of(args)}_re{args['dataset_reward_enum']}_s{args['seed']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)

    jobs = []
    for stage, fname in STAGES:
        spec = yaml.safe_load((SWEEP_DIR / fname).read_text())
        for args in grid(spec["parameters"]):
            jid = job_id(stage, args)
            if stage == "enc":
                deps = []
            elif stage == "train":
                deps = [f"enc_{fold_of(args)}"]
            else:
                deps = [jid.replace("eval_", "train_", 1)]
            jobs.append({
                "id": jid,
                "stage": stage,
                "program": spec["program"],
                "args": [f"{k}={v}" for k, v in args.items()],
                "deps": deps,
            })

    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job id"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    counts = {s: sum(j["stage"] == s for j in jobs) for s, _ in STAGES}
    print(f"wrote {len(jobs)} jobs → {out}  {counts}")


if __name__ == "__main__":
    main()
