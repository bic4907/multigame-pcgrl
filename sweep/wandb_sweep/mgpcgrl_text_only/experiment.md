# Text-only baseline (AAAI-27 rebuttal 추가 실험)

ReWARD encoder 의 contrastive 학습을 제거하고 text 쪽만 학습한 baseline.
코드 변경 없이 기존 config 로 구현한다: `contrastive_weight=0.0`, `delta_weight=0.0` → L_total = L_dec.
level encoder 는 gradient 를 받지 않고, text projection + reward decoder 만 학습된다.
그 외 설정은 `mgpcgrl_dw0/fewshot` 과 동일 (unseen_ratio=0.03, 5 fold × 5 enum × 5 seed).

- encoder ckpt: `clipdec-game-all_unseen-{pk,dg,zd,dm,sk}_ur-0.03_exp-textonly_0`
- 저장 경로: `/mnt/nas/mgpcgrl/mgpcgrl_fewshot_text_only`
- W&B project: `aaai27_{encoder,train,eval}_mgpcgrl_text_only`

## 실행

wandb grid sweep 은 encoder → train → eval 의존성을 모르므로 로컬 큐(`queue/`)로 실행했다.

```bash
python queue/make_jobs.py --out queue/state/jobs.json
SSHPASS=... python queue/dispatcher.py --state queue/state           # 원격 GPU 슬롯에 배분
python queue/dispatcher.py --state queue/state --status              # 진행 상황
```

sweep 으로 직접 돌릴 경우:

```bash
wandb sweep --project aaai27_encoder_mgpcgrl_text_only --entity st4889ha-gwangju-institute-of-science-and-technology fewshot/train_encoder.yaml
wandb sweep --project aaai27_train_mgpcgrl_text_only --entity st4889ha-gwangju-institute-of-science-and-technology fewshot/train_pcgrl.yaml
wandb sweep --project aaai27_eval_mgpcgrl_text_only --entity st4889ha-gwangju-institute-of-science-and-technology fewshot/eval_pcgrl.yaml
```

## 분석

```bash
cd analysis
python textonly_fetch.py    # eval ctrl_sim.csv → textonly_rows.csv, textonly_episodes.parquet, decoder 예측
python textonly_report.py   # target/source Progress 표 + paired t-test (vs ReWARD, -L_dir, VIPCGRL)
```

## 결과 (target Progress, 5 seed)

| Method | target | source |
|---|---|---|
| VIPCGRL | 0.613 ± 0.009 | |
| ReWARD (-L_dir) | 0.684 | |
| ReWARD | 0.687 ± 0.003 | 0.709 |
| Text-only | 0.678 ± 0.005 | 0.711 |

Text-only vs ReWARD p=.010 (one-sided), vs -L_dir p=.091 (n.s.), vs VIPCGRL p<.001.
