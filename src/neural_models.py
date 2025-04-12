"""Frozen Word2Vec feed-forward next-word models, with validation-only LR selection."""
import os
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse
import copy
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .preprocessing import load_splits,target_examples
from .vocabulary import Vocabulary
from .embeddings import embedding_matrix


class FeedForwardLM(nn.Module):
    """Fixed word embeddings, concatenated context, Dense/ReLU/BN/Dropout, logits."""
    def __init__(self,matrix,context_length,widths,dropout=.3):
        super().__init__()
        self.context_length=context_length
        self.embedding=nn.Embedding.from_pretrained(torch.as_tensor(matrix,dtype=torch.float32),freeze=True)
        layers=[]
        in_dim=context_length*matrix.shape[1]
        for width in widths:
            layers.extend([nn.Linear(in_dim,width),nn.ReLU(),nn.BatchNorm1d(width),nn.Dropout(dropout)])
            in_dim=width
        layers.append(nn.Linear(in_dim,matrix.shape[0]))
        self.net=nn.Sequential(*layers)

    def forward(self,ids):
        return self.net(self.embedding(ids).flatten(1))


def evaluate(model,X,y,batch_size=256):
    model.eval()
    total_loss=0.0;correct=0
    if len(y)==0:raise ValueError("No targets.")
    with torch.inference_mode():
        for i in range(0,len(y),batch_size):
            xb=torch.from_numpy(X[i:i+batch_size]).long()
            yb=torch.from_numpy(y[i:i+batch_size]).long()
            logits=model(xb)
            total_loss+=float(F.cross_entropy(logits,yb,reduction="sum"))
            correct+=int((logits.argmax(dim=1)==yb).sum())
    mean=total_loss/len(y)
    return {"loss":mean,"perplexity":math.exp(mean),"accuracy":correct/len(y),"targets":len(y)}


def train_candidate(matrix,Xtr,ytr,Xv,yv,context,widths,lr,epochs,batch_size,seed,progress=print):
    torch.manual_seed(seed)
    model=FeedForwardLM(matrix,context,widths)
    optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=lr)
    rng=np.random.default_rng(seed)
    best_val=float("inf");best_weights=None;best_epoch=None;history=[]
    for epoch in range(epochs):
        model.train()
        order=rng.permutation(len(ytr))
        # BatchNorm needs at least two examples; merge a one-item final batch with the previous one.
        batches=[order[i:i+batch_size] for i in range(0,len(order),batch_size)]
        if len(batches)>1 and len(batches[-1])==1:
            batches[-2]=np.concatenate((batches[-2],batches[-1]));batches.pop()
        if len(order)<2:raise ValueError("Training needs at least two targets.")
        for ids in batches:
            xb=torch.from_numpy(Xtr[ids]).long();yb=torch.from_numpy(ytr[ids]).long()
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(xb),yb)
            loss.backward();optimizer.step()
        validation=evaluate(model,Xv,yv,batch_size)
        train=evaluate(model,Xtr,ytr,batch_size)
        history.append({"epoch":epoch+1,"train":train,"validation":validation})
        if validation["perplexity"]<best_val:
            best_val=validation["perplexity"];best_weights=copy.deepcopy(model.state_dict());best_epoch=epoch+1
        if progress:progress(f"context={context}; lr={lr:g}; epoch={epoch+1}/{epochs}; val PPL={validation['perplexity']:.3f}")
    model.load_state_dict(best_weights)
    return model,{"learning_rate":lr,"best_epoch":best_epoch,"best_validation_perplexity":best_val,"history":history}


def run(data_dir,output,pilot=False,epochs=None,learning_rates=None,min_count=5,seed=42,
        vector_file=None,binary=True,progress=print):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    split,audit=load_splits(data_dir)
    vocab=Vocabulary.fit(split["train"],min_count)
    vocab.save(output/"vocabulary.json")
    encoded={key:vocab.transform(value) for key,value in split.items()}
    dim=32 if pilot else 300
    epochs=(2 if pilot else 15) if epochs is None else epochs
    lrs=([.001,.003] if pilot else [.0003,.001,.003]) if learning_rates is None else list(learning_rates)
    if epochs<1 or not lrs or any(lr<=0 for lr in lrs):raise ValueError("Invalid training settings.")
    matrix,emb_info=embedding_matrix(vocab,encoded["train"],dimension=dim,epochs=3 if pilot else 10,
                                     seed=seed,vector_file=vector_file,binary=binary)
    if progress:progress(f"Word2Vec coverage: {emb_info['covered_tokens']}/{len(vocab)}")
    limits={"train":6000,"val":1500,"test":1500} if pilot else {"train":None,"val":None,"test":None}
    fixed={name:target_examples(encoded[name],3,limit=limits[name],seed=seed) for name in limits}
    all_results=[]
    for context in (1,2,3):
        Xtr,ytr=fixed["train"];Xv,yv=fixed["val"];Xt,yt=fixed["test"]
        Xtr=Xtr[:,-context:];Xv=Xv[:,-context:];Xt=Xt[:,-context:]
        widths=[64,64] if pilot else {1:[200,200],2:[400,400],3:[750,750,750]}[context]
        best=None;best_weights=None;trials=[]
        for lr in lrs:
            model,trial=train_candidate(matrix,Xtr,ytr,Xv,yv,context,widths,lr,epochs,256,seed,progress)
            trials.append(trial)
            if best is None or trial["best_validation_perplexity"]<best["best_validation_perplexity"]:
                best=trial;best_weights=copy.deepcopy(model.state_dict())
        model=FeedForwardLM(matrix,context,widths)
        model.load_state_dict(best_weights)
        val=evaluate(model,Xv,yv);test=evaluate(model,Xt,yt)
        model_name=f"context_{context}.pt"
        torch.save(model.state_dict(),output/model_name)
        all_results.append({"context_length":context,"hidden_widths":widths,"trials":trials,
                            "selected_lr":best["learning_rate"],"best_epoch":best["best_epoch"],
                            "validation":val,"test":test,"model_file":model_name})
        if progress:progress(f"Selected context={context}; test PPL={test['perplexity']:.3f}")
    winner=min(all_results,key=lambda r:r["validation"]["perplexity"])
    metrics={"dataset":"original fabricated demonstration" if Path(data_dir).name=="demo" else "corrected provided corpus","run_scope":"limited pilot" if pilot else "full",
             "note":"Pilot metrics use a subset and new train-only embeddings, not the original Google News experiment.",
             "implementation":"PyTorch frozen Word2Vec feed-forward network",
             "torch_version":torch.__version__,"split_audit":audit,
             "vocabulary_size":len(vocab),"min_count":min_count,"seed":seed,
             "embedding":emb_info,"targets_per_split":{k:len(v[1]) for k,v in fixed.items()},
             "scored_positions":"targets with at least three preceding tokens in same sentence; shared subset for context lengths",
             "epochs_per_candidate":epochs,"models":all_results,
             "selected_context_length":winner["context_length"],"selected_model_file":winner["model_file"]}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"selection.json").write_text(json.dumps({"context_length":winner["context_length"],
          "hidden_widths":winner["hidden_widths"],"embedding_dimension":matrix.shape[1],
          "model_file":winner["model_file"],"vocabulary_file":"vocabulary.json","run_scope":metrics["run_scope"]},indent=2)+"\n",encoding="utf-8")
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("results/runs/neural"))
    parser.add_argument("--pilot",action="store_true",help="Small real-data CPU validation, not full training.")
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--learning-rates",type=float,nargs="+")
    parser.add_argument("--min-count",type=int,default=5)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--vectors",type=Path,help="Local Word2Vec-format file; no locations fetched.")
    parser.add_argument("--text-vectors",action="store_true",help="Supplied vectors use textual rather than binary format.")
    args=parser.parse_args()
    run(args.data_dir,args.output,args.pilot,args.epochs,args.learning_rates,args.min_count,args.seed,args.vectors,not args.text_vectors)


if __name__=="__main__":main()
