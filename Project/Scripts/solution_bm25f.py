#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ДЗ 2. Текстовое ранжирование — шаблон решения.

Запуск:
    ./solution.py --submission_file=submission.csv PATH-TO-DATA
"""

import argparse
import csv
import math
import os
import re
import unicodedata
from functools import lru_cache
from timeit import default_timer as timer

import numpy as np
import scipy.sparse as sp
from pymorphy3 import MorphAnalyzer


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, text = line.rstrip('\n').split('\t', 1)
            queries[int(query_id)] = text
    return queries


def read_qrels(path):
    """QueryId -> {DocumentId -> Label}. Формат строки: QueryId 0 DocumentId Label."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, _, doc_id, label = line.split()
            qrels.setdefault(int(query_id), {})[doc_id] = int(label)
    return qrels


def read_docs(path, doc_ids=None):
    """DocumentId -> (URL, Title, Body). Если передан doc_ids, читает только эти документы."""
    docs = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t')
            fields += [''] * (4 - len(fields))
            doc_id, url, title, body = fields[:4]
            if doc_ids is None or doc_id in doc_ids:
                docs[doc_id] = (url, title, body)
    return docs


morph = MorphAnalyzer()
WORD_RE = re.compile(r"\w+")
ACCENTS = {"\u0301", "\u0300"}


@lru_cache(maxsize=1_000_000)
def lemma(word):
    return morph.parse(word)[0].normal_form


def normalize(text):
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if ch not in ACCENTS)
    return unicodedata.normalize("NFC", text).replace("ё", "е")


def preprocess(text):
    return [lemma(w) for w in WORD_RE.findall(normalize(text))]


class BM25FIndex:
    def __init__(self, doc_ids, title_toks, body_toks):
        self.doc_ids = doc_ids
        self.n = len(doc_ids)

        vocab = {}
        for toks in title_toks:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        for toks in body_toks:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab

        self.TF_title = self._field_matrix(title_toks, vocab)
        self.TF_body = self._field_matrix(body_toks, vocab)
        self.len_title = np.asarray(self.TF_title.sum(axis=1)).ravel().astype(np.float64)
        self.len_body = np.asarray(self.TF_body.sum(axis=1)).ravel().astype(np.float64)
        self.avg_title = max(self.len_title.mean(), 1e-9)
        self.avg_body = max(self.len_body.mean(), 1e-9)

        union_tf = (self.TF_title + self.TF_body).tocsc()
        df = np.asarray((union_tf > 0).sum(axis=0)).ravel().astype(np.float64)
        self.idf = np.log(1 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.postings = union_tf

    def _field_matrix(self, token_lists, vocab):
        rows, cols, vals = [], [], []
        for i, toks in enumerate(token_lists):
            if not toks:
                continue
            counts = {}
            for t in toks:
                j = vocab[t]
                counts[j] = counts.get(j, 0) + 1
            for j, tf in counts.items():
                rows.append(i)
                cols.append(j)
                vals.append(tf)
        return sp.coo_matrix(
            (vals, (rows, cols)), shape=(self.n, len(vocab)), dtype=np.float32
        ).tocsr()

    def weights(self, k1=1.2, b_title=0.5, b_body=0.75, w_title=3.0, delta=0.0):
        def field_normed(tf, lens, avg, b):
            m = tf.tocoo(copy=True)
            m.data = m.data / (1.0 - b + b * lens[m.row] / avg)
            return m.tocsr()

        pseudo = (w_title * field_normed(self.TF_title, self.len_title, self.avg_title, b_title)
                  + field_normed(self.TF_body, self.len_body, self.avg_body, b_body)).tocoo(copy=True)
        pseudo.data = (pseudo.data * (k1 + 1.0)) / (pseudo.data + k1)
        if delta:
            pseudo.data = pseudo.data + delta
        pseudo.data = pseudo.data * self.idf[pseudo.col]
        return pseudo.tocsc()

    def score_run(self, queries_toks, weights, doc_ids_to_score=None):
        result = {}
        for qid, toks in queries_toks.items():
            cols = list(set([self.vocab[t] for t in toks if t in self.vocab]))
            if not cols:
                result[qid] = {}
                continue
            
            s = np.asarray(weights[:, cols].sum(axis=1)).ravel()
            nz = np.nonzero(s)[0]
            
            if doc_ids_to_score is not None:
                result[qid] = {
                    self.doc_ids[i]: float(s[i])
                    for i in nz
                    if self.doc_ids[i] in doc_ids_to_score
                }
            else:
                result[qid] = {self.doc_ids[i]: float(s[i]) for i in nz}
        return result


def ndcg_at_10(scores_by_doc, rels, k=10):
    ranked = sorted(scores_by_doc.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    gains = [rels.get(d, 0) for d, _ in ranked]
    all_gains = sorted(rels.values(), reverse=True)
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(all_gains[:k]))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_on_train(scores, train_qrels, train_queries):
    vals = []
    for qid in train_queries:
        if qid not in train_qrels:
            continue
        sd = dict(scores.get(qid, {}))
        for d in train_qrels[qid]:
            sd.setdefault(d, 0.0)
        vals.append(ndcg_at_10(sd, train_qrels[qid], 10))
    return float(np.mean(vals)) if vals else 0.0


def grid_search(index, q_toks_train, train_qrels, train_queries):
    grid_k1 = [0.6, 0.9, 1.2, 1.5]
    grid_b_title = [0.0, 0.3, 0.6]
    grid_b_body = [0.3, 0.5, 0.75]
    grid_w = [2.0, 3.0, 5.0]

    best = None
    best_ndcg = -1.0
    for k1 in grid_k1:
        for bt in grid_b_title:
            for bb in grid_b_body:
                for w in grid_w:
                    W = index.weights(k1=k1, b_title=bt, b_body=bb, w_title=w, delta=0.0)
                    scores = index.score_run(q_toks_train, W)
                    val = evaluate_on_train(scores, train_qrels, train_queries)
                    if val > best_ndcg:
                        best_ndcg = val
                        best = dict(k1=k1, b_title=bt, b_body=bb, w_title=w)
    return best, best_ndcg

def main():
    parser = argparse.ArgumentParser(description='Text ranking homework solution')
    parser.add_argument('--submission_file', required=True, help='куда записать сабмишн для Kaggle')
    parser.add_argument('data_dir', help='папка с данными соревнования')
    args = parser.parse_args()

    start = timer()

    # Если в решении есть случайность, зафиксируйте seed:
    # random.seed(42)
    # np.random.seed(42)

    train_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doctrain-queries.tsv'))
    train_qrels = read_qrels(os.path.join(args.data_dir, 'vkmarco-doctrain-qrels.tsv'))
    test_queries = read_queries(os.path.join(args.data_dir, 'vkmarco-doceval-queries.tsv'))
    with open(os.path.join(args.data_dir, 'objects.csv'), encoding='utf-8') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]

    train_doc_ids = set()
    for qid, rel in train_qrels.items():
        train_doc_ids.update(rel.keys())
    test_doc_ids = {doc_id for _, _, doc_id in objects}
    all_needed = train_doc_ids | test_doc_ids

    docs = read_docs(os.path.join(args.data_dir, 'vkmarco-docs.tsv'), doc_ids=all_needed)

    doc_ids = sorted(all_needed)
    title_toks, body_toks = [], []
    for d in doc_ids:
        _url, title, body = docs.get(d, ('', '', ''))
        title_toks.append(preprocess(title))
        body_toks.append(preprocess(body))

    index = BM25FIndex(doc_ids, title_toks, body_toks)
    q_toks_train = {qid: preprocess(text) for qid, text in train_queries.items()}
    q_toks_test = {qid: preprocess(text) for qid, text in test_queries.items()}

    best, best_ndcg = grid_search(index, q_toks_train, train_qrels, train_queries)

    W = index.weights(**best, delta=0.0)
    test_scores_by_qid = index.score_run(q_toks_test, W, doc_ids_to_score=test_doc_ids)

    scores = {object_id: 0.0 for object_id, _, _ in objects}
    for object_id, qid, doc_id in objects:
        scores[object_id] = test_scores_by_qid.get(qid, {}).get(doc_id, 0.0)

    with open(args.submission_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ObjectId', 'Score'])
        for object_id, _, _ in objects:
            writer.writerow([object_id, scores[object_id]])

    print(f'finished, elapsed = {timer() - start:.3f}')


if __name__ == '__main__':
    main()