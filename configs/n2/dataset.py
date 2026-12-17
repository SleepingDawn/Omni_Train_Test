# type: ignore
"""train_test: SevenNet-l3i5 fine-tune on MPtrj (uncorrected, PBE52 = l3i5's own training data).
Same lmdb as the mpa modal of train/omni/dataset.py (chg_uncorr/lmdb). Single modal (l3i5 has no modality).

Split (fixed, not the official MPtrj split):
  valid = the last SUBSET_N_VALID structures of the lmdb (default 5000)
  train = SUBSET_N_TRAIN structures from the start (0 = all the rest, default)
Valid key 'validset' (sevenn's best_metric default loader: checkpoint_best.pth is written).
Set the env vars at submission, e.g. sbatch --export=ALL,SUBSET_N_TRAIN=25600 job.sh (scaling tests)."""
import os

from torch.utils.data import Subset

import sevenn._keys as KEY
from sevenn.train.aselmdb_dataset import SevenNetASElmdbDataset

DATA_ROOT = os.environ.get('DATA_ROOT', '/appsdata/e1448a04/DATA')
MPTRJ = f'{DATA_ROOT}/Dataset/chg_uncorr/lmdb/'
N_TRAIN = int(os.environ.get('SUBSET_N_TRAIN', 0))
N_VALID = int(os.environ.get('SUBSET_N_VALID', 5000))


def dataset(config):
    rank = config.get('rank', 0)
    db = SevenNetASElmdbDataset(cutoff=config[KEY.CUTOFF], files=[MPTRJ])
    n = len(db)
    n_pool = n - N_VALID
    n_train = n_pool if N_TRAIN <= 0 else N_TRAIN
    assert 0 < n_train <= n_pool, (n, N_TRAIN, N_VALID)
    train = Subset(db, range(n_train))
    valid = Subset(db, range(n_pool, n))
    if rank == 0:
        print(f'[train_test] mptrj {n} structures; train {len(train)} (first), valid {len(valid)} (last)',
              flush=True)
    return {'trainset': train, 'validset': valid}
