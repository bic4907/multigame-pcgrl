"""text-only 분석용 수집: (1) eval row IQR (target/source) 4개 방법, (2) text-only target episodes, (3) text-only decoder 예측."""
import re, shutil, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from dotenv import load_dotenv
import wandb
load_dotenv("/home/cilab/Projects/Py/multigame-pcgrl/.env")
E = "st4889ha-gwangju-institute-of-science-and-technology"
HERE = Path(__file__).parent
AB = {"pk": "pokemon", "dg": "dungeon", "zd": "zelda", "dm": "doom", "sk": "sokoban"}
PROJ = {"aaai27_eval_mgpcgrl_text_only": "Text-only", "aaai27_eval_mgpcgrl_fewshot": "ReWARD",
        "aaai27_eval_mgpcgrl_fewshot_dw0": "ReWARD (-Ldir)", "aaai27_eval_vipcgrl_fewshot": "VIPCGRL"}

def iqr(s):
    q1, q3 = s.quantile(.25), s.quantile(.75); i = q3 - q1
    f = s[(s >= q1 - 1.5 * i) & (s <= q3 + 1.5 * i)]
    return f.mean() if len(f) else s.mean()

def fold_of(run):
    enc = run.config.get("encoder")
    ck = enc.get("ckpt_name", "") if isinstance(enc, dict) else ""
    m = re.search(r"(?:unseen|un)-([a-z]{2})(?:_|$)", ck or "") or re.search(r"(?:unseen|un)-([a-z]{2})(?:_|$)", run.name)
    return AB.get(m.group(1)) if m else None

def fetch(item):
    method, run = item
    fold = fold_of(run); tmp = tempfile.mkdtemp()
    try:
        art = [a for a in run.logged_artifacts() if a.name.startswith("eval_csv")][-1]
        f = next(Path(art.download(root=tmp, skip_cache=True)).rglob("ctrl_sim.csv"))
        cols = ["row_i", "game", "reward_enum", "progress"] + [f"condition_{i}" for i in range(5)] + [f"feat_{i}" for i in range(5)]
        d = pd.read_csv(f, usecols=cols); d["game"] = d.game.replace({"doom2": "doom"})
        rows = d.groupby("row_i").agg(game=("game", "first"), reward_enum=("reward_enum", "first"), P=("progress", iqr)).reset_index()
        rows["split"] = np.where(rows.game == fold, "target", "source")
        rows["method"], rows["fold"], rows["seed"], rows["run_id"] = method, fold, run.config.get("seed"), run.id
        ep = None
        if method == "Text-only":
            t = d[d.game == fold].copy(); k = t.reward_enum.astype(int).to_numpy(); i = np.arange(len(t))
            t["target"] = t[[f"condition_{j}" for j in range(5)]].to_numpy()[i, k]
            t["final"] = t[[f"feat_{j}" for j in range(5)]].to_numpy()[i, k]
            ep = t[["row_i", "game", "reward_enum", "progress", "target", "final"]].assign(method=method, fold=fold, seed=run.config.get("seed"), run_id=run.id)
        return rows, ep
    except Exception as e:  # noqa: BLE001
        print("ERR", run.name, e, flush=True); return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

api = wandb.Api(timeout=180)
items = [(m, r) for p, m in PROJ.items() for r in api.runs(f"{E}/{p}", filters={"state": "finished"}, per_page=500)]
print("runs", pd.Series([m for m, _ in items]).value_counts().to_dict(), flush=True)
with ThreadPoolExecutor(16) as ex:
    res = [x for x in ex.map(fetch, items) if x is not None]
pd.concat([r for r, _ in res]).to_csv(HERE / "textonly_rows.csv", index=False)
pd.concat([e for _, e in res if e is not None]).to_parquet(HERE / "textonly_episodes.parquet")
# decoder predictions
out = HERE / "pred_textonly"; out.mkdir(exist_ok=True)
for r in api.runs(f"{E}/aaai27_encoder_mgpcgrl_text_only"):
    for a in r.logged_artifacts():
        if a.name.startswith("decoder_prediction_csv"):
            p = Path(a.download(root=str(out / r.name)))
            print("pred", r.name, [x.name for x in p.rglob("*.csv")], flush=True)
print("DONE", flush=True)
