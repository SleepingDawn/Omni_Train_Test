# type: ignore
"""train_test: SevenNet-l3i5 fine-tune test on MPtrj (uncorrected, PBE52 = l3i5's own training data).
Same lmdb as the mpa modal of train/omni/dataset.py (chg_uncorr/lmdb). Single modal (l3i5 has no modality).
First N_TRAIN structures train, the next N_VALID valid (a test split only, not the official one)."""
import os

from torch.utils.data import Subset

from sevenn.train.aselmdb_dataset import SevenNetASElmdbDataset

import sevenn._keys as KEY

DATA_ROOT = os.environ.get('DATA_ROOT', '/appsdata/e1448a04/DATA')
MPTRJ = f'{DATA_ROOT}/Dataset/chg_uncorr/lmdb/'
N_TRAIN = int(os.environ.get('SUBSET_N_TRAIN', 2000))
N_VALID = int(os.environ.get('SUBSET_N_VALID', 256))


def dataset(config):
    rank = config.get('rank', 0)
    db = SevenNetASElmdbDataset(cutoff=config[KEY.CUTOFF], files=[MPTRJ])
    n = len(db)
    assert n >= N_TRAIN + N_VALID, n
    train = Subset(db, range(N_TRAIN))
    valid = Subset(db, range(N_TRAIN, N_TRAIN + N_VALID))
    if rank == 0:
        print(f'[train_test] mptrj {n} structures; train {len(train)}, valid {len(valid)}', flush=True)
        print(f'[train_test] shift/scale/conv_denominator from checkpoint: {config[KEY.SCALE]} '
              f'{config[KEY.CONV_DENOMINATOR]}', flush=True)
    return {'trainset': train, 'mptrj_validset': valid}
