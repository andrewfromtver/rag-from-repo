#!/usr/bin/env python3

import os
import glob
import argparse
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm

def load_text_files(path):
    files = []
    if os.path.isfile(path):
        files = [path]
    else:
        patterns = ["**/*.txt", "**/*.md"]
        for pat in patterns:
            files.extend(glob.glob(os.path.join(path, pat), recursive=True))
    docs = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8") as fh:
                text = fh.read().strip()
            if text:
                docs.append({"source": f, "text": text})
        except Exception:
            continue
    return docs

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def build_index(chunks, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    embeddings = embeddings / norms
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, embeddings

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True, help="File or folder to ingest")
    parser.add_argument("--index-path", default="index.faiss", help="Where to save FAISS index")
    parser.add_argument("--meta-path", default="docs.pkl", help="Where to save metadata (pickle)")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()
    docs = load_text_files(args.path)
    if not docs:
        print("No .txt or .md files found to ingest.")
        return
    chunks = []
    meta = []
    for d in docs:
        c = chunk_text(d["text"], chunk_size=args.chunk_size, overlap=args.overlap)
        for chunk in c:
            chunks.append(chunk)
            meta.append({"source": d["source"]})
    print(f"Building embeddings for {len(chunks)} chunks using model {args.model}...")
    index, _ = build_index(chunks, model_name=args.model)
    faiss.write_index(index, args.index_path)
    with open(args.meta_path, "wb") as fh:
        pickle.dump({"meta": meta, "chunks": chunks}, fh)
    print(f"Saved FAISS index to {args.index_path} and metadata to {args.meta_path}")

if __name__ == "__main__":
    main()
