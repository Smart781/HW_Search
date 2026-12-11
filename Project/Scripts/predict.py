#!/usr/bin/env python

import argparse, os, csv, gc
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from catboost import CatBoostRanker
from tqdm import tqdm
import nltk
from nltk.stem import SnowballStemmer
import re, unicodedata

from solution_bm25f import BM25FIndex, read_queries, read_docs

nltk.download('punkt', quiet=True)
stemmer = SnowballStemmer("russian")
WORD_RE = re.compile(r"\w+")
ACCENTS = {"\u0301", "\u0300"}

FEATURE_COLS = ['bm25f_score', 'cosine_sim', 'len_title', 'len_body']

def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if ch not in ACCENTS)
    return unicodedata.normalize("NFC", text).replace("ё", "е")

def preprocess(text):
    return [stemmer.stem(w) for w in WORD_RE.findall(normalize(text))]

def normalize_by_query(df, cols):
    res = df.copy()
    for col in cols:
        res[col] = df.groupby('QueryId')[col].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--model_file', default='/kaggle/working/ranker.cbm')
    parser.add_argument('--submission', default='submission.csv')
    args = parser.parse_args()

    print("1. Loading test queries and objects")
    test_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doceval-queries.tsv'))
    with open(os.path.join(args.data_dir, 'objects.csv'), encoding='utf-8') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]

    test_doc_ids = set(doc_id for _, _, doc_id in objects)
    
    print(f"Test objects: {len(objects)}, unique docs: {len(test_doc_ids)}")

    print("2. Reading docs from file")
    docs = read_docs(os.path.join(args.data_dir, 'vkmarco-docs.tsv'), doc_ids=test_doc_ids)

    print("3. Building BM25F index")
    doc_ids = sorted(test_doc_ids)
    title_toks, body_toks = [], []
    for d in tqdm(doc_ids, desc="Stemming"):
        _, title, body = docs.get(d, ('', '', ''))
        title_toks.append(preprocess(title))
        body_toks.append(preprocess(body[:1000]))

    index = BM25FIndex(doc_ids, title_toks, body_toks)
    W = index.weights(k1=1.2, b_title=0.3, b_body=0.75, w_title=3.0, delta=0.0)

    q_toks_test = {qid: preprocess(text) for qid, text in test_queries.items()}
    
    print("4. Scoring BM25F")
    bm25_scores = index.score_run(q_toks_test, W)
    
    del title_toks, body_toks, index
    gc.collect()

    print("5. Loading USER2-base model to GPU")
    model_nn = SentenceTransformer("deepvk/USER2-base", device="cuda")

    print("6. Encoding queries")
    qids = list(test_queries.keys())
    q_texts = [test_queries[qid] for qid in qids]
    q_embs = model_nn.encode(q_texts, prompt_name="search_query", batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    q_emb_map = {qid: q_embs[i] for i, qid in enumerate(qids)}

    print("7. Encoding documents")
    doc_list = list(doc_ids)
    doc_texts = [f"{docs[d][1]}\n{docs[d][2]}"[:1500] for d in doc_list]
    
    doc_embs = model_nn.encode(doc_texts, prompt_name="search_document", batch_size=16, normalize_embeddings=True, show_progress_bar=True)
    doc_emb_map = {d: doc_embs[i] for i, d in enumerate(doc_list)}

    print("8. Collecting features")
    rows = []
    for obj_id, qid, doc_id in tqdm(objects, desc="Building features"):
        q_emb = q_emb_map.get(qid)
        d_emb = doc_emb_map.get(doc_id)
        cos_sim = float(np.dot(q_emb, d_emb)) if (q_emb is not None and d_emb is not None) else 0.0
        bm25 = bm25_scores.get(qid, {}).get(doc_id, 0.0)
        
        _, title, body = docs.get(doc_id, ('', '', ''))
        rows.append({
            'ObjectId': obj_id,
            'QueryId': qid,
            'DocumentId': doc_id,
            'bm25f_score': bm25,
            'cosine_sim': cos_sim,
            'len_title': len(title.split()),
            'len_body': len(body.split()),
        })

    test_df = pd.DataFrame(rows)

    print("9. Normalizing features per query")
    test_df = normalize_by_query(test_df, FEATURE_COLS)

    print("10. Predicting with CatBoost")
    model = CatBoostRanker()
    model.load_model(args.model_file)

    X_test = test_df[FEATURE_COLS]
    scores = model.predict(X_test)

    test_df['Score'] = scores
    submission = test_df[['ObjectId', 'Score']].sort_values('ObjectId')
    submission.to_csv(args.submission, index=False)
    print(f"Done! Saved {len(submission)} rows to {args.submission}")

if __name__ == '__main__':
    main()