"""Deterministic train-only vocabulary and portable JSON serialization."""
from collections import Counter
from pathlib import Path
import json


class Vocabulary:
    def __init__(self,words):
        self.words=list(words)
        if len(set(self.words))!=len(self.words) or self.words[:2]!=["<UNK>","<NUM>"]:
            raise ValueError("Vocabulary must be unique and begin with <UNK>, <NUM>.")
        self.word2id={word:i for i,word in enumerate(self.words)}

    @classmethod
    def fit(cls,sentences,min_count=5):
        if min_count<1:raise ValueError("min_count must be >=1.")
        counts=Counter(word for sentence in sentences for word in sentence)
        words=sorted(word for word,count in counts.items() if count>=min_count and word not in {"<UNK>","<NUM>"})
        return cls(["<UNK>","<NUM>",*words])

    def __len__(self):return len(self.words)

    def encode(self,sentence):return [self.word2id.get(word,0) for word in sentence]

    def transform(self,sentences):return [self.encode(s) for s in sentences]

    def save(self,path):
        Path(path).write_text(json.dumps({"format":"ordered_vocabulary_v1","words":self.words},
                                         indent=2,ensure_ascii=False)+"\n",encoding="utf-8")

    @classmethod
    def load(cls,path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["words"])
