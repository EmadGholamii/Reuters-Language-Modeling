"""Greedy word completion from a saved and vocabulary-matched PyTorch model."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .preprocessing import tokenize,read_column
from .vocabulary import Vocabulary
from .neural_models import FeedForwardLM


def load_model(run_dir):
    run_dir=Path(run_dir)
    selection=json.loads((run_dir/"selection.json").read_text(encoding="utf-8"))
    vocab=Vocabulary.load(run_dir/selection["vocabulary_file"])
    model=FeedForwardLM(np.zeros((len(vocab),selection["embedding_dimension"]),np.float32),
                        selection["context_length"],selection["hidden_widths"])
    # Only load tensor weights, not arbitrary serialized Python objects.
    model.load_state_dict(torch.load(run_dir/selection["model_file"],map_location="cpu",weights_only=True))
    model.eval()
    return model,vocab,selection


def next_tokens(model,vocab,text,context_length,steps=4,exclude_special=True):
    if not 1<=steps<=20 or not 1<=context_length<=3:
        raise ValueError("Invalid steps or context length.")
    sentences=tokenize(text)
    history=vocab.encode(sentences[-1]) if sentences else []
    predicted=[]
    model.eval()
    with torch.inference_mode():
        for _ in range(steps):
            ids=([0]*context_length+history)[-context_length:]
            logits=model(torch.tensor([ids],dtype=torch.long))[0].numpy().copy()
            if logits.shape!=(len(vocab),):raise ValueError("Model-vocabulary mismatch.")
            if exclude_special and len(vocab)>2:logits[:2]=-np.inf
            idx=int(np.argmax(logits))
            predicted.append(vocab.words[idx]);history.append(idx)
    return predicted


def complete_file(run_dir,sample_path,output,steps=4,include_text=True):
    model,vocab,selection=load_model(run_dir)
    texts=read_column(sample_path,"Truncated Text")
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("w",encoding="utf-8",newline="") as file:
        fields=(["Truncated Text"] if include_text else ["row_id"])+["Predicted_Word","Predicted_Next_Words"]
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for i,text in enumerate(texts,1):
            words=next_tokens(model,vocab,text,selection["context_length"],steps=steps)
            writer.writerow({fields[0]:text if include_text else i,"Predicted_Word":words[0],
                 "Predicted_Next_Words":" ".join(words)})
    return len(texts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--sample",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--omit-text",action="store_true",help="Export only row IDs and generated words.")
    args=p.parse_args()
    torch.set_num_threads(2)
    print(f"Completed {complete_file(args.run_dir,args.sample,args.output,args.steps,not args.omit_text)} rows.")


if __name__=="__main__":main()
