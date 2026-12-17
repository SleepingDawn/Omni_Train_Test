# train_test: SevenNet-l3i5 fine-tune, 1-epoch GPU / node scaling

원본(여기, /home01): `configs/train_test/{g1,g2,n1,n2,n4}/`. 실행 폴더(/scratch, 15일 퍼지):
`/scratch/e1448a25/omni2/train_test/{g1,g2,n1,n2,n4}/`. 결과는 GitHub `SleepingDawn/Omni_Train_Test`
(로컬 `/home01/e1448a25/workdir/omni2/omni_train_test`)의 `experiments/epoch1_<폴더>/`에 올린다.

목적: MPtrj 전체 1 epoch를 GPU 수만 바꿔 돌려 GPU 병렬(1→2→4)과 노드 병렬(1→2→4 노드)의 시간 이득을 재고,
이 하드웨어(GH200, Slingshot)에서 학습을 가속할 방법을 분석한다. weak scaling: GPU당 batch 32 고정.

| 폴더 | 노드 x GPU | global batch | batch/epoch | --time | job 이름 |
|---|---|---:|---:|---|---|
| `g1` | 1 x 1 | 32 | 49,232 | 06:00:00 | omni-l3i5-g1 |
| `g2` | 1 x 2 | 64 | 24,616 | 04:00:00 | omni-l3i5-g2 |
| `n1` | 1 x 4 | 128 | 12,308 | 03:00:00 | omni-l3i5-n1 |
| `n2` | 2 x 4 | 256 | 6,154 | 03:00:00 | omni-l3i5-n2 |
| `n4` | 4 x 4 | 512 | 3,077 | 03:00:00 | omni-l3i5-n4 |

(상위 `train_test/`는 1 GPU 파이프라인 시험 job 1384676: MPtrj 2000개, Adam. COMPLETED.)

## 다섯 폴더의 공통 내용
- `input.yaml`: 사전학습 `checkpoint_l3i5.pth`에서 continue(옵티마이저·스케줄러·epoch 초기화). model 섹션 =
  체크포인트 config + `use_lunatp: true`. Huber(δ 0.01), force 1, stress 0.01, 1 epoch, 10 %마다 validation과 체크포인트.
  옵티마이저 Muon(`muon` lr 0.001, 보조 `adam` lr 0.0001), 스케줄러 `onecyclelr`(batch마다 step, `max_lr`
  [0.001, 0.0001], `pct_start` 0.01, cos, `div_factor` 25, `final_div_factor` 4). 모든 폴더가 같은 값이라 step 수가
  다른 run끼리 1 epoch 뒤 정확도는 직접 비교할 수 없다(시간 비교가 목적).
- `dataset.py`: MPtrj(`$DATA_ROOT/Dataset/chg_uncorr/lmdb`, lazy load). valid = 마지막 5000개, train = 나머지 전부
  (1,575,394). valid 키는 `validset`이라 `checkpoint_best.pth`가 생긴다.
- `job.sh`: `#SBATCH --job-name`, `--nodes`, `--ntasks-per-node`, `--gres`, `--time`, `TRAIN_WALL`만 다르다
  (4 GPU를 다 쓰는 n1/n2/n4만 `--exclusive`). srun은 할당에서 노드·task 수를 읽어 GPU당 1 task,
  `--cpus-per-task=72`. 2노드 이상이면 set-env.sh가 aws-ofi-nccl(Slingshot)과 `NCCL_PROTO=^LL128`을 켠다.
  `TRAIN_WALL`(= --time - 20분)에 스스로 멈추고, 다시 제출하면 최신 체크포인트에서 이어 간다.

## 순서 (한강 정책: 새 스크립트는 첫 job이 COMPLETED된 뒤에 나머지)
1. `cd /scratch/e1448a25/omni2/train_test/n1 && sbatch job.sh` (Muon을 포함한 전체 경로의 첫 시험)
2. n1이 COMPLETED되면 그 epoch 시간으로 나머지의 `--time`을 확인하고 g1, g2, n2, n4를 제출.
3. 끝날 때마다 `omni_train_test/tools/add_run.sh <run dir> epoch1_<폴더>`, `analysis/plot_runs.py`, README 표, push.
- 감시와 Slack 알림: `omni_train_test/tools/watch_job.sh <jobid> <run dir> epoch1_<폴더>` (디버그 노드,
  3분마다 `squeue -j`, 끝나면 `sacct` 한 번, `[Hangang] Slurm job <id> finished (MM-DD HH:MM)` + sacct 표).

## 로그에서 볼 것
- `slurm.<id>.out`: `[train_test] mptrj ... train ..., valid ...`, `resume from ...`, `leg end ... rc=`
- 다중 노드: `slurm.<id>.out`에 `Using network AWS Libfabric`(Socket이면 실패), 노드마다 `NCCL_PROTO=^LL128`
- `precompile.log`: LunaTP 커널 빌드(캐시 `/scratch/e1448a25/.lunaeq-cache`, 처음 한 번)
- `log.sevenn`, `lc.csv`: loss·MAE·lr, `Batch N elapsed`(학습 + validation + 체크포인트), data loading 시간
- `gpu.log`: 첫 노드 GPU 사용률·메모리(30초 간격)
- 실패하면 `sacct -j <id> -o State,ExitCode,Elapsed,MaxRSS,NodeList`부터 본다(재제출 전에).
