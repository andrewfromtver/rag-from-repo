#!/usr/bin/env python3

import os
import argparse
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import subprocess
import requests
import json

def load_index(index_path, meta_path):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        raise FileNotFoundError("Index or metadata file not found. Run ingest.py first.")
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as fh:
        data = pickle.load(fh)
    return index, data

def embed_query(query, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    v = model.encode([query], convert_to_numpy=True)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return v.astype("float32")

def synthesize_answer(question, contexts, ollama_model="qwen3:4b", ollama_url=None, timeout=60, stream=False):
    if not ollama_url:
        ollama_url = os.environ.get("OLLAMA_API_URL", "http://localhost:11434")
    joined = "\n\n---\n\n".join(contexts)
    prompt = (
        "Use the context below to answer the question. If the answer is not contained in the "
        "context, reply 'I don't know based on the provided context.'\n\n"
        f"Context:\n{joined}\n\nQuestion: {question}"
    )
    url = ollama_url.rstrip("/") + "/api/generate"
    payload = {"model": ollama_model, "prompt": prompt}
    headers = {"Content-Type": "application/json"}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=timeout, stream=True)
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Failed to call Ollama API at {url}: {e}")
    if resp.status_code != 200:
        body = resp.text.strip()
        raise RuntimeError(f"Ollama API returned status {resp.status_code}: {body}")
    output_parts = []
    try:
        for raw in resp.iter_lines(decode_unicode=True):
            if raw is None:
                continue
            line = raw.strip()
            if isinstance(line, bytes):
                try:
                    line = line.decode("utf-8")
                except Exception:
                    line = line.decode("utf-8", errors="replace")
            if not line:
                continue
            if line.startswith("data:"):
                data = line[len("data:"):].strip()
            else:
                data = line
            if not data:
                continue
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
            except Exception:
                print(data, end="", flush=True)
                output_parts.append(data)
                continue
            def find_first_string(obj):
                if isinstance(obj, str):
                    return obj
                if isinstance(obj, list):
                    for it in obj:
                        s = find_first_string(it)
                        if s:
                            return s
                if isinstance(obj, dict):
                    for key in ("response", "thinking", "text", "output", "result", "message", "data"):
                        if key in obj and isinstance(obj[key], str):
                            return obj[key]
                    for v in obj.values():
                        s = find_first_string(v)
                        if s:
                            return s
                return None
            s = find_first_string(j)
            if s:
                print(s, end="", flush=True)
                output_parts.append(s)
    finally:
        try:
            resp.close()
        except Exception:
            pass
    print()
    return "".join(output_parts)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    parser.add_argument("--index-path", default="index.faiss")
    parser.add_argument("--meta-path", default="docs.pkl")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--ollama-model", default=os.environ.get("OLLAMA_MODEL", "qwen3:4b"), help="Ollama model name (default qwen3:4b)")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_API_URL", "http://localhost:11434"), help="Ollama HTTP API base URL (e.g. http://ollama:1134)")
    args = parser.parse_args()
    index, data = load_index(args.index_path, args.meta_path)
    qv = embed_query(args.question, model_name=args.model)
    D, I = index.search(qv, args.top_k)
    hits = []
    for idx in I[0]:
        if idx < 0:
            continue
        hits.append(data["chunks"][idx])
    try:
        synthesize_answer(args.question, hits, ollama_model=args.ollama_model, ollama_url=args.ollama_url)
    except Exception as e:
        print("Error while generating answer with Ollama API:", e)
        print("\n--- TOP CONTEXT SNIPPETS (fallback) ---\n")
        print("\n\n---\n\n".join(hits[:3]))

if __name__ == "__main__":
    main()
