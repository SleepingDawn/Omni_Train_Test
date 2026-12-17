# train_test: SevenNet-l3i5 fine-tune, 20-epoch GPU / node scaling

원본(여기, /home01): `configs/train_test/{g1,g2,n1,n2,n4}/`. 실행 폴더(/scratch, 15일 퍼지):
`/scratch/e1448a25/omni2/train_test/{g1,g2,n1,n2,n4}/`. 결과는 GitHub `SleepingDawn/Omni_Train_Test`
(로컬 `/home01/e1448a25/workdir/omni2/omni_train_test`)의 `experiments/epoch20_<폴더>/`에 올린다.

목적: MPtrj 전체 20 epoch를 GPU 수만 바꿔 돌려 GPU 병렬(1→2→4)과 노드 병렬(1→2→4 노드)의 시간 이득을 재고,
이 하드웨어(GH200, Slingshot)에서 학습을 가속할 방법을 분석한다. weak scaling: GPU당 batch 32 고정.

| 폴더 | 노드 x GPU | global batch | batch/epoch | 20 epoch 예상(추정) | 24 h leg | job 이름 |
|---|---|---:|---:|---|---:|---|
| `g1` | 1 x 1 | 32 | 49,232 | 15–24 h | 1–2 | omni-l3i5-g1 |
| `g2` | 1 x 2 | 64 | 24,616 | 8–13 h | 1 | omni-l3i5-g2 |
| `n1` | 1 x 4 | 128 | 12,308 | 4–7 h | 1 | omni-l3i5-n1 |
| `n2` | 2 x 4 | 256 | 6,154 | 2–4 h | 1 | omni-l3i5-n2 |
| `n4` | 4 x 4 | 512 | 3,077 | 1.5–3 h | 1 | omni-l3i5-n4 |

예상 시간은 1 GPU 시험(job 1384676, 약 600 structures/s, Adam)에서 외삽한 값이다(Muon 비용 미측정).

(상위 `train_test/`는 1 GPU 파이프라인 시험 job 1384676: MPtrj 2000개, Adam. COMPLETED.)

## 다섯 폴더의 공통 내용
- `input.yaml`: 사전학습 `checkpoint_l3i5.pth`에서 continue(옵티마이저·스케줄러·epoch 초기화). model 섹션 =
  체크포인트 config + `use_lunatp: true`. Huber(δ 0.01), force 1, stress 0.01, 20 epoch, 0.5 epoch마다 validation과
  체크포인트(run당 약 40개 x 14 MB).
  옵티마이저 Muon(`muon` lr 0.001, 보조 `adam` lr 0.0001), 스케줄러 `onecyclelr`(20 epoch에 걸쳐 batch마다 step,
  `max_lr` [0.001, 0.0001], `pct_start` 0.01 = warm-up 0.2 epoch, cos, `div_factor` 25, `final_div_factor` 4).
  모든 폴더가 같은 값이라 step 수가 다른 run끼리 같은 epoch의 정확도는 직접 비교할 수 없다(epoch당 시간 비교가 목적).
- `dataset.py`: MPtrj(`$DATA_ROOT/Dataset/chg_uncorr/lmdb`, lazy load). valid = 마지막 5000개, train = 나머지 전부
  (1,575,394). valid 키는 `validset`이라 `checkpoint_best.pth`가 생긴다.
- `job.sh`: `#SBATCH --job-name`, `--nodes`, `--ntasks-per-node`, `--gres`만 다르다(4 GPU를 다 쓰는 n1/n2/n4만
  `--exclusive`). `--time=1-00:00:00`(normal 최대 24 h), `NEPOCH=20`(`checkpoint_20.pth`가 있으면 끝). srun은 할당에서 노드·task 수를 읽어 GPU당 1 task,
  `--cpus-per-task=72`. 2노드 이상이면 set-env.sh가 aws-ofi-nccl(Slingshot)과 `NCCL_PROTO=^LL128`을 켠다.
  `TRAIN_WALL`(23h20m)에 스스로 멈추고(exit 0), 다음 leg(`sbatch --dependency=afterok:<id> job.sh`)가 최신
  체크포인트에서 이어 간다. 이어 받은 leg는 `lc0.csv`, `log0.sevenn`, 그다음 `lc1.csv`, `log1.sevenn` ...을 새로 쓴다.

## 순서 (한강 정책: 새 스크립트는 첫 job이 COMPLETED된 뒤에 나머지; normal은 사용자당 active job 5개)
1. 짧은 시험 leg(2노드, 20 epoch 설정 그대로, Muon·DDP·Slingshot 경로 확인, 25분 학습 후 스스로 멈춤 = COMPLETED):
   `cd /scratch/e1448a25/omni2/train_test/n2 && sbatch --time=00:40:00 --export=ALL,TRAIN_WALL=25m job.sh`
2. 시험이 COMPLETED되면 5개 제출: g1, g2, n1, n4(처음부터), n2(시험 체크포인트에서 이어 감). 각 폴더에서 `sbatch job.sh`.
3. 24 h를 넘으면(g1 가능성)  앞 leg가 끝나 자리가 나면 `sbatch --dependency=afterok:<앞 job id> job.sh`로 다음 leg.
4. 끝날 때마다 `omni_train_test/tools/add_run.sh <run dir> epoch20_<폴더>`, `analysis/plot_runs.py`, README 표, push.
- 제출은 GOAL·PURPOSE를 기록하는 `omni_train_test/tools/submit.sh -g "GOAL" -p "PURPOSE" [sbatch 옵션] job.sh`
  (`goal.<jobid>.txt`, `/scratch/e1448a25/omni2/job_goals.tsv`). `<jobid>`는 새 job 번호로 바뀐다.
- 감시와 Slack 알림: `omni_train_test/tools/watch_jobs.sh <jobid>:<run dir>:<이름> ...` (디버그 노드, 모든 job을
  3분마다 `squeue -j` 한 번으로, 끝난 job은 `sacct` 한 번). 알림 = `[Hangang] Slurm job <id> started/finished
  (MM-DD HH:MM)` + GOAL + PURPOSE + sacct 표(코드 블록). job 하나가 끝날 때마다 종료하므로 남은 job으로 다시 띄운다.

## 로그에서 볼 것
- `slurm.<id>.out`: `[train_test] mptrj ... train ..., valid ...`, `resume from ...`, `leg end ... rc=`
- 다중 노드: `slurm.<id>.out`에 `Using network AWS Libfabric`(Socket이면 실패), 노드마다 `NCCL_PROTO=^LL128`
- `precompile.log`: LunaTP 커널 빌드(캐시 `/scratch/e1448a25/.lunaeq-cache`, 처음 한 번)
- `log.sevenn`, `lc.csv`: loss·MAE·lr, `Batch N elapsed`(학습 + validation + 체크포인트), data loading 시간
- `gpu.log`: 첫 노드 GPU 사용률·메모리(30초 간격)
- 실패하면 `sacct -j <id> -o State,ExitCode,Elapsed,MaxRSS,NodeList`부터 본다(재제출 전에).
