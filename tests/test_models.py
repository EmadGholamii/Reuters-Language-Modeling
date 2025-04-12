import csv
from pathlib import Path
import numpy as np
import pytest
from src.preprocessing import tokenize,ngrams,load_splits,target_examples
from src.vocabulary import Vocabulary
from src.ngram_models import NgramCounts,LanguageModel


def write_csv(path,column,values):
    with path.open("w",encoding="utf-8",newline="") as file:
        w=csv.writer(file);w.writerow([column]);w.writerows([[value] for value in values])


def test_tokenizer_and_windows():
    assert tokenize("Market rose 12.5 pct. Markets fell!") == [["market","rose","<NUM>","pct"],["markets","fell"]]
    assert list(ngrams([1,2,3,4],3))==[(1,2,3),(2,3,4)]


def test_split_deduplication(tmp_path):
    write_csv(tmp_path/"train.csv","Text",["One report has several words today.","  ONE report has several words today. "])
    write_csv(tmp_path/"val.csv","Text",["one report has several words today.","A separate validation story has details."])
    write_csv(tmp_path/"test.csv","Text",["A separate validation story has details.","This unseen article has notable details."])
    split,audit=load_splits(tmp_path)
    assert [audit[k]["kept_documents"] for k in ("train","val","test")]==[1,1,1]
    assert all(len(s)==1 for s in split.values())


def test_vocabulary_json(tmp_path):
    v=Vocabulary.fit([["apple","apple","berry"],["apple","rare"]],min_count=2)
    assert v.words==["<UNK>","<NUM>","apple"]
    assert v.encode(["apple","unknown","<NUM>"])==[2,0,1]
    target=tmp_path/"vocab.json";v.save(target)
    assert Vocabulary.load(target).words==v.words


@pytest.mark.parametrize("order,parameter",[(1,.3),(2,.75),(3,.75)])
def test_probability_normalized(order,parameter):
    sentences=[[2,3,4,0],[2,3,2,4],[4,2,3],[2,2,3,4]]
    counts=NgramCounts(sentences,5)
    model=LanguageModel(counts,order,parameter)
    for context in [(),(2,),(0,),(2,3),(1,1),(3,2),(4,0)]:
        probs=[model.probability(context,w) for w in range(5)]
        assert all(x>0 for x in probs)
        assert np.isclose(sum(probs),1.0,atol=1e-10)


def test_same_targets_and_subsampling():
    sentences=[[2,3,4,5,6],[1,3],[3,4,5,6,7,8]]
    fullX,fully=target_examples(sentences,3)
    assert len(fully)==5
    x,y=target_examples(sentences,1,limit=3,seed=52)
    x3,y3=target_examples(sentences,3,limit=3,seed=52)
    assert np.array_equal(y,y3) and np.array_equal(x.ravel(),x3[:,-1])
    assert np.array_equal(x3,target_examples(sentences,3,limit=3,seed=52)[0])


def test_perplexity_positive():
    corpus=[[2,3,4,5,2],[2,3,4,5,2]]
    c=NgramCounts(corpus,6)
    x,y=target_examples(corpus)
    for order,p in [(1,.1),(2,.75),(3,.75)]:
        assert np.isfinite(LanguageModel(c,order,p).perplexity(x,y))


def test_nn_training_and_completion(tmp_path):
    import json,torch
    from src.neural_models import train_candidate,evaluate
    from src.predict import load_model,next_tokens
    torch.set_num_threads(2)
    v=Vocabulary(["<UNK>","<NUM>","market","rose","today","fell"])
    matrix=np.random.default_rng(42).normal(size=(len(v),8)).astype(np.float32)
    X=np.array([[2,3],[3,4],[2,5],[5,4],[4,2]],np.int32)
    y=np.array([4,2,4,2,3],np.int32)
    m,trial=train_candidate(matrix,X,y,X,y,2,[12],.001,1,2,42,progress=None)
    assert np.isfinite(evaluate(m,X,y)["perplexity"])
    torch.save(m.state_dict(),tmp_path/"model.pt")
    v.save(tmp_path/"vocabulary.json")
    (tmp_path/"selection.json").write_text(json.dumps({"context_length":2,"hidden_widths":[12],
                "embedding_dimension":8,"model_file":"model.pt","vocabulary_file":"vocabulary.json"}))
    model,v2,s=load_model(tmp_path)
    words=next_tokens(model,v2,"Market",s["context_length"],4)
    assert len(words)==4 and all(w in v2.words[2:] for w in words)
