import numpy as np
import pandas as pd

def train_test_split_per_user(df, test_ratio=0.2, user_col='user_id', ts_col='timestamp'):
    # Sort by timestamp to simulate realistic splits
    df = df.sort_values([user_col, ts_col]).reset_index(drop=True)
    train_idx = []
    test_idx = []
    for u, grp in df.groupby(user_col):
        n = len(grp)
        if n < 5:
            # tiny histories -> keep all in train
            train_idx.extend(grp.index.tolist())
        else:
            split = int(np.floor((1 - test_ratio) * n))
            train_idx.extend(grp.index[:split].tolist())
            test_idx.extend(grp.index[split:].tolist())
    train = df.loc[train_idx].reset_index(drop=True)
    test = df.loc[test_idx].reset_index(drop=True)
    return train, test