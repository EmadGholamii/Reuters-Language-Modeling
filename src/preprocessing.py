"""Shared text normalization, split integrity, and manual n-gram generation."""
import csv
import html
import re
from collections import Counter
from pathlib import Path
import numpy as np

TOKEN = re.compile(r"[a-z]+(?:['-][a-z]+)*|\d+(?:[.,]\d+)*",re.I)
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n\s*\n")


def tokenize(text):
    """Split into sentence-level word tokens without an external NLP model."""
    text=html.unescape(str(text)).replace("\r\n","\n")
    text=re.sub(r"<[^>]*>"," ",text)
    sentences=[]
    for sentence in SENTENCE.split(text):
        words=["<NUM>" if word[0].isdigit() else word.lower() for word in TOKEN.findall(sentence)]
        if words:
            sentences.append(words)
    return sentences


def read_column(path,column="Text"):
    with Path(path).open(encoding="utf-8-sig",newline="") as file:
        reader=csv.DictReader(file)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{path} lacks the {column!r} column")
        return [r[column] for r in reader]


def document_key(text):
    """Normalized exact deduplication (case and whitespace); no fitted transform."""
    return " ".join(html.unescape(text).lower().split())


def load_splits(data_dir, deduplicate=True):
    """Deduplicate with train > validation > test priority; report dropped rows."""
    data_dir=Path(data_dir)
    seen=set()
    splits={};audit={}
    for name in ("train","val","test"):
        original=read_column(data_dir/f"{name}.csv")
        kept=[];duplicates=0;blanks=0
        for text in original:
            key=document_key(text)
            if not key:
                blanks+=1;continue
            if deduplicate and key in seen:
                duplicates+=1;continue
            seen.add(key);kept.append(text)
        if not kept:
            raise ValueError(f"No valid documents in {name}")
        splits[name]=[sentence for doc in kept for sentence in tokenize(doc)]
        audit[name]={"original_documents":len(original),"kept_documents":len(kept),
                     "duplicates_removed":duplicates,"blank_removed":blanks,
                     "sentences":len(splits[name]),"tokens":sum(map(len,splits[name]))}
    return splits,audit


def ngrams(tokens,n):
    if n < 1:
        raise ValueError("n must be positive")
    return (tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def target_examples(sentences,context_length=3,min_history=3,limit=None,seed=42):
    """Use identical target positions for all orders (at least three preceding words).
    If limited, choose a deterministic uniform subset without replacement.
    """
    if not 1<=context_length<=min_history:
        raise ValueError("Context length must be between 1 and minimum history.")
    total=sum(max(0,len(s)-min_history) for s in sentences)
    if total==0:
        raise ValueError("No target examples.")
    if limit is not None and limit<=0:
        raise ValueError("Example limit must be positive.")
    selected=None
    if limit is not None and limit<total:
        selected=np.sort(np.random.default_rng(seed).choice(total,size=limit,replace=False))
    count=total if selected is None else len(selected)
    X=np.empty((count,context_length),dtype=np.int32);y=np.empty(count,dtype=np.int32)
    pos=0;row=0
    for sentence in sentences:
        for i in range(min_history,len(sentence)):
            if selected is None or (row<count and selected[row]==pos):
                X[row]=sentence[i-context_length:i];y[row]=sentence[i];row+=1
                if row==count:return X,y
            pos+=1
    return X,y
