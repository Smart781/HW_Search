#!/usr/bin/env python

import argparse, os
import pandas as pd
import numpy as np
from catboost import CatBoostRanker, Pool
from sklearn.metrics import ndcg_score
from sklearn.model_selection import GroupShuffleSplit

FEATURE_COLS = ['bm25f_score', 'cosine_sim', 'len_title', 'len_body']

def normalize_by_query(df, cols):
    res = df.copy()
    for col in cols:
        res[col] = df.groupby('QueryId')[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', default='train_features.csv')
    parser.add_argument('--model_file', default='ranker.cbm')
    args = parser.parse_args()

    print("1. Loading data")
    df = pd.read_csv(args.features)
    
    print("2. Normalizing features per query")
    df = normalize_by_query(df, FEATURE_COLS)

    print("3. Splitting into train/valid")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, valid_idx = next(splitter.split(df, groups=df['QueryId']))
    
    train_df = df.iloc[train_idx].copy()
    valid_df = df.iloc[valid_idx].copy()

    train_df = train_df.sort_values('QueryId').reset_index(drop=True)
    valid_df = valid_df.sort_values('QueryId').reset_index(drop=True)

    train_groups = train_df['QueryId'].values
    valid_groups = valid_df['QueryId'].values

    X_train = train_df[FEATURE_COLS]
    y_train = train_df['Label']
    X_valid = valid_df[FEATURE_COLS]
    y_valid = valid_df['Label']

    print(f"Train rows: {len(X_train)}, valid rows: {len(X_valid)}")

    train_pool = Pool(X_train, y_train, group_id=train_groups)
    valid_pool = Pool(X_valid, y_valid, group_id=valid_groups)

    print("4. Training CatBoostRanker")
    model = CatBoostRanker(
        loss_function='YetiRank',
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=100,
        early_stopping_rounds=50,
    )
    
    model.fit(train_pool, eval_set=valid_pool)
    model.save_model(args.model_file)
    print(f"Model saved to {args.model_file}")

    print("5. Evaluating nDCG@10 on validation")
    preds = model.predict(X_valid)
    valid_df['pred'] = preds
    
    ndcgs = []
    for qid, grp in valid_df.groupby('QueryId'):
        if len(grp) < 2:
            continue
        true = grp['Label'].values.reshape(1, -1)
        pred = grp['pred'].values.reshape(1, -1)
        ndcgs.append(ndcg_score(true, pred, k=10))
        
    print(f"Validation nDCG@10: {np.mean(ndcgs):.4f}")

if __name__ == '__main__':
    main()