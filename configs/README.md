# train_test: SevenNet-l3i5 fine-tune, 1 / 2 / 4 nodes

원본(여기, /home01): `configs/train_test/n{1,2,4}/`. 실행 폴더(/scratch, 15일 퍼지):
`/scratch/e1448a25/omni2/train_test/n{1,2,4}/`. 결과는 `/appsdata/e1448a25/omni2/ckpt/train_test/`로 복사한다.

| 폴더 | 노드 x GPU | global batch (32/GPU) | job 이름 |
|---|---|---|---|
| `train_test/` (상위) | 1 x 1 | 32 | omni-train_test (1 GPU 시험, MPtrj 2000개) |
| `n1/` | 1 x 4 | 128 | omni-l3i5-n1 |
| `n2/` | 2 x 4 | 256 | omni-l3i5-n2 |
| `n4/` | 4 x 4 | 512 | omni-l3i5-n4 |

## 세 폴더의 공통 내용
- `input.yaml`: 사전학습 `sevenn/pretrained_potentials/SevenNet_l3i5/checkpoint_l3i5.pth`에서 continue(옵티마이저·
  스케줄러·epoch 초기화). model 섹션 = 체크포인트 config + `use_lunatp: true`. shift·scale·conv_denominator·원소는
  체크포인트 값. Huber(δ 0.01), force 1, stress 0.01, Adam lr 1e-4 고정, 1 epoch, 10 %마다 validation과 체크포인트.
- `dataset.py`: MPtrj(`$DATA_ROOT/Dataset/chg_uncorr/lmdb`, lazy load). valid = 마지막 `SUBSET_N_VALID`개(기본 5000),
  train = 처음 `SUBSET_N_TRAIN`개(0 = 나머지 전부, 기본).
- `job.sh`: 세 폴더에서 `#SBATCH --job-name`, `--nodes`만 다르다. srun은 할당에서 노드·task 수를 읽어
  노드당 4 task(GPU당 1), `--cpus-per-task=72`. 2노드 이상이면 set-env.sh가 aws-ofi-nccl(Slingshot)과
  `NCCL_PROTO=^LL128`을 켠다. 23h20m(TRAIN_WALL)에 스스로 멈추고 다음 leg가 최신 체크포인트에서 이어 간다.

## 순서 (한강 정책: 새 스크립트는 시험 job이 COMPLETED된 뒤에 다음 단계)
1. 1 GPU 시험: `cd /scratch/e1448a25/omni2/train_test && sbatch job.sh`
2. 노드 수별 짧은 시험(scaling). 각 200 step 정도가 되도록 train 수를 GPU 수에 비례시킨다:
   ```
   cd /scratch/e1448a25/omni2/train_test/n1 && sbatch --time=01:00:00 --export=ALL,SUBSET_N_TRAIN=25600,SUBSET_N_VALID=1024,TRAIN_WALL=50m job.sh
   cd /scratch/e1448a25/omni2/train_test/n2 && sbatch --time=01:00:00 --export=ALL,SUBSET_N_TRAIN=51200,SUBSET_N_VALID=1024,TRAIN_WALL=50m job.sh
   cd /scratch/e1448a25/omni2/train_test/n4 && sbatch --time=01:00:00 --export=ALL,SUBSET_N_TRAIN=102400,SUBSET_N_VALID=1024,TRAIN_WALL=50m job.sh
   ```
   n1이 COMPLETED된 뒤 n2, n2 뒤 n4. 시험 후에는 그 폴더의 `checkpoint_*.pth`, `.lunatp_ready`를 제외한
   산출물을 치우거나(체크포인트가 남으면 본 학습이 그것에서 이어 감) 폴더를 원본에서 다시 복사한다.
3. 본 학습(MPtrj 전체): 고른 폴더에서 `sbatch job.sh`. 24시간을 넘으면 leg를 이어 제출한다(요청당 최대 5개):
   `sbatch --dependency=afterok:<앞 job id> job.sh`

## 로그에서 볼 것
- `slurm.<id>.out`: `[train_test] mptrj ... train ..., valid ...`, `resume from ...`, `leg end ... rc=`
- 다중 노드: `slurm.<id>.err`/`.out`에 `Using network AWS Libfabric`(Socket이면 실패), 노드마다 `NCCL_PROTO=^LL128`
- `precompile.log`: LunaTP 커널 빌드(캐시 `/scratch/e1448a25/.lunaeq-cache`, 처음 한 번)
- `log.sevenn`, `lc.csv`: loss·MAE, step 속도 / `gpu.log`: GPU 사용률(30초 간격)
- 실패하면 `sacct -j <id> -o State,ExitCode,Elapsed,MaxRSS,NodeList`부터 본다(재제출 전에).
