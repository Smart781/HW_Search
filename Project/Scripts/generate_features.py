#!/usr/bin/env python

import argparse, os, csv, gc, sys
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import re, unicodedata
from tqdm import tqdm
import scipy.sparse as sp
import nltk
from nltk.stem import SnowballStemmer
import pickle

from solution_bm25f import BM25FIndex, read_queries, read_qrels

nltk.download('punkt', quiet=True)
stemmer = SnowballStemmer("russian")
WORD_RE = re.compile(r"\w+")
ACCENTS = {"\u0301", "\u0300"}

def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if ch not in ACCENTS)
    return unicodedata.normalize("NFC", text).replace("ё", "е")

def preprocess(text):
    return [stemmer.stem(w) for w in WORD_RE.findall(normalize(text))]

def read_docs_optimized(path, needed_doc_ids):
    docs = {}
    print(f"Reading {path} (looking for {len(needed_doc_ids)} docs)")
    with open(path, encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading docs.tsv"):
            fields = line.rstrip('\n').split('\t')
            if not fields: continue
            doc_id = fields[0]
            if doc_id in needed_doc_ids:
                fields += [''] * (4 - len(fields))
                _, url, title, body = fields[:4]
                docs[doc_id] = (url, title, body[:1000])
    print(f"Loaded {len(docs)} docs.")
    return docs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--output', default='train_features.csv')
    parser.add_argument('--max_queries', type=int, default=3000)
    args = parser.parse_args()

    bm25_cache = '/kaggle/working/bm25_scores.pkl'
    docs_cache = '/kaggle/working/docs_cache.pkl'
    q_embs_file = '/kaggle/working/q_embs_train.npy'
    doc_embs_file = '/kaggle/working/doc_embs_train.npy'

    print("1. Loading queries and qrels")
    train_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doctrain-queries.tsv'))
    qrels_raw = read_qrels(os.path.join(args.data_dir, 'vkmarco-doctrain-qrels.tsv'))

    qids_all = list(train_queries.keys())
    np.random.seed(42)
    np.random.shuffle(qids_all)
    selected_qids = qids_all[:args.max_queries]
    
    train_queries = {qid: train_queries[qid] for qid in selected_qids}
    
    print(f"2. Filtering qrels for {len(train_queries)} queries")
    train_qrels = {qid: qrels_raw[qid] for qid in selected_qids if qid in qrels_raw}
    
    needed_docs = set()
    for rel in train_qrels.values():
        needed_docs.update(rel.keys())
    print(f"Unique docs to process: {len(needed_docs)}")

    if os.path.exists(docs_cache):
        print("3. Loading docs from cache")
        with open(docs_cache, 'rb') as f:
            docs = pickle.load(f)
    else:
        print("3. Reading docs from file")
        docs = read_docs_optimized(os.path.join(args.data_dir, 'vkmarco-docs.tsv'), needed_docs)
        with open(docs_cache, 'wb') as f:
            pickle.dump(docs, f)
        print("Docs cached.")

    if os.path.exists(bm25_cache):
        print("4. Loading BM25 scores from cache")
        with open(bm25_cache, 'rb') as f:
            bm25_scores = pickle.load(f)
    else:
        print("4. Preprocessing texts for BM25F")
        doc_ids = sorted(needed_docs)
        title_toks, body_toks = [], []
        for d in tqdm(doc_ids, desc="Stemming"):
            _, title, body = docs.get(d, ('', '', ''))
            title_toks.append(preprocess(title))
            body_toks.append(preprocess(body))

        print("5. Building BM25F index and scoring")
        index = BM25FIndex(doc_ids, title_toks, body_toks)
        W = index.weights(k1=1.2, b_title=0.3, b_body=0.75, w_title=3.0, delta=0.0)
        q_toks_train = {qid: preprocess(text) for qid, text in train_queries.items()}
        bm25_scores = index.score_run(q_toks_train, W)
        
        del title_toks, body_toks, index
        gc.collect()
        
        with open(bm25_cache, 'wb') as f:
            pickle.dump(bm25_scores, f)
        print("BM25 scores cached.")

    print("6. Loading USER2-base model to GPU")
    model = SentenceTransformer("deepvk/USER2-base", device="cuda")

    if os.path.exists(q_embs_file):
        print("7. Loading query embeddings from cache")
        q_embs = np.load(q_embs_file)
    else:
        print("7. Encoding queries")
        qids = list(train_queries.keys())
        q_texts = [train_queries[qid] for qid in qids]
        q_embs = model.encode(q_texts, prompt_name="search_query", batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        np.save(q_embs_file, q_embs)
        
    q_emb_map = {qid: q_embs[i] for i, qid in enumerate(train_queries.keys())}

    if os.path.exists(doc_embs_file):
        print("8. Loading doc embeddings from cache")
        doc_embs = np.load(doc_embs_file)
    else:
        print("8. Encoding documents")
        doc_list = sorted(needed_docs)
        doc_texts = [f"{docs[d][1]}\n{docs[d][2]}"[:1500] for d in doc_list]
        doc_embs = model.encode(doc_texts, prompt_name="search_document", batch_size=16, normalize_embeddings=True, show_progress_bar=True)
        np.save(doc_embs_file, doc_embs)
        
    doc_list = sorted(needed_docs)
    doc_emb_map = {d: doc_embs[i] for i, d in enumerate(doc_list)}

    print("9. Collecting features into CSV")
    rows = []
    for qid, rels in tqdm(train_qrels.items(), desc="Building CSV"):
        q_emb = q_emb_map.get(qid)
        for doc_id, label in rels.items():
            bm25 = bm25_scores.get(qid, {}).get(doc_id, 0.0)
            d_emb = doc_emb_map.get(doc_id)
            cos_sim = float(np.dot(q_emb, d_emb)) if (q_emb is not None and d_emb is not None) else 0.0
            
            _, title, body = docs.get(doc_id, ('', '', ''))
            rows.append({
                'QueryId': qid,
                'DocumentId': doc_id,
                'Label': label,
                'bm25f_score': bm25,
                'cosine_sim': cos_sim,
                'len_title': len(title.split()),
                'len_body': len(body.split()),
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(f"Done! Saved {len(df)} rows to {args.output}")

if __name__ == '__main__':
    main()