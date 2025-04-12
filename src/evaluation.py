"""Fit statistical models and evaluate on identical held-out target positions."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .preprocessing import load_splits,target_examples
from .vocabulary import Vocabulary
from .ngram_models import NgramCounts,LanguageModel

GRID={1:[.1,.3,.5,.7,.9,5.,10.],2:[.3,.5,.75,.9],3:[.3,.5,.75,.9]}


def run(data_dir,output,min_count=5,deduplicate=True,progress=print):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    split,audit=load_splits(data_dir,deduplicate=deduplicate)
    vocab=Vocabulary.fit(split["train"],min_count)
    vocab.save(output/"vocabulary.json")
    encoded={key:vocab.transform(value) for key,value in split.items()}
    counts=NgramCounts(encoded["train"],len(vocab))
    Xv,yv=target_examples(encoded["val"])
    Xt,yt=target_examples(encoded["test"])
    models=[]
    for order,grid in GRID.items():
        validation=[]
        for parameter in grid:
            model=LanguageModel(counts,order,parameter)
            validation.append({"parameter":parameter,"validation_perplexity":model.perplexity(Xv,yv)})
        best=min(validation,key=lambda r:r["validation_perplexity"])
        model=LanguageModel(counts,order,best["parameter"])
        record={"order":order,"parameter_name":"alpha" if order==1 else "discount",
                "grid":validation,"selected_parameter":best["parameter"],
                "validation_perplexity":best["validation_perplexity"],
                "test_perplexity":model.perplexity(Xt,yt)}
        models.append(record)
        if progress:progress(f"Order {order}: val={record['validation_perplexity']:.3f}; test={record['test_perplexity']:.3f}")
    metrics={"dataset":"original fabricated demonstration" if Path(data_dir).name=="demo" else "provided corpus, corrected statistical experiment",
             "deduplicate":deduplicate,"split_audit":audit,
             "vocabulary_size":len(vocab),"min_count":min_count,
             "scored_positions":"all tokens with at least three preceding tokens in same sentence",
             "validation_targets":len(yv),"test_targets":len(yt),"models":models,
             "best_order_by_validation":min(models,key=lambda m:m["validation_perplexity"])["order"]}
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained")
    labels=["Unigram","Bigram","Trigram"]
    bars=ax.bar(labels,[m["test_perplexity"] for m in models],color=["#7b9ac4","#507ca9","#265982"])
    ax.bar_label(bars,fmt="%.1f",padding=3)
    ax.set(title="Corrected statistical language models",ylabel="Test perplexity (lower is better)")
    ax.set_ylim(0,max(m["test_perplexity"] for m in models)*1.17)
    ax.grid(axis="y",alpha=.22)
    fig.savefig(output/"statistical_perplexity.png",dpi=150)
    plt.close(fig)
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("results/runs/statistical"))
    parser.add_argument("--min-count",type=int,default=5)
    parser.add_argument("--keep-duplicates",action="store_true",help="Reproduce original split membership only; not recommended.")
    args=parser.parse_args()
    run(args.data_dir,args.output,args.min_count,not args.keep_duplicates)


if __name__=="__main__":main()
