"""Manual normalized unigram additive smoothing and interpolated Kneser-Ney."""
from collections import Counter,defaultdict
import math
from .preprocessing import ngrams


class NgramCounts:
    """Collect all orders from actual sentences, not from already-windowed n-grams."""
    def __init__(self,sentences,vocab_size):
        self.vocab_size=vocab_size
        self.uni=Counter()
        self.bi=Counter()
        self.tri=Counter()
        for sentence in sentences:
            self.uni.update(sentence)
            self.bi.update(ngrams(sentence,2))
            self.tri.update(ngrams(sentence,3))
        if not self.uni:raise ValueError("Training corpus has no tokens.")
        self.total=sum(self.uni.values())
        self.bi_context=Counter()
        self.bi_types=Counter()
        self.predecessors=Counter()
        for (u,w),count in self.bi.items():
            self.bi_context[u]+=count
            self.bi_types[u]+=1
            self.predecessors[w]+=1
        self.tri_context=Counter()
        self.tri_types=Counter()
        self.lower=Counter()
        for (a,b,w),count in self.tri.items():
            self.tri_context[(a,b)]+=count
            self.tri_types[(a,b)]+=1
            self.lower[(b,w)]+=1  # distinct left-context count (a)
        self.lower_context=Counter()
        self.lower_types=Counter()
        for (b,w),count in self.lower.items():
            self.lower_context[b]+=count
            self.lower_types[b]+=1


class LanguageModel:
    def __init__(self,counts,order,parameter):
        if order not in (1,2,3) or parameter<=0 or (order>1 and parameter>=1):
            raise ValueError("Use positive alpha or 0 < Kneser-Ney discount < 1.")
        self.c=counts;self.order=order;self.parameter=float(parameter)

    def unigram(self,w):
        return (self.c.uni[w]+self.parameter)/(self.c.total+self.parameter*self.c.vocab_size)

    def continuation(self,w):
        # Tiny symmetric prior gives all fixed vocabulary items positive probability,
        # including a reserved symbol with no observed predecessor.
        a=1e-8
        return (self.c.predecessors[w]+a)/(len(self.c.bi)+a*self.c.vocab_size)

    def _interpolate(self,count,total,types,lower):
        if total==0:return lower
        D=self.parameter
        return max(count-D,0)/total+(D*types/total)*lower

    def bigram(self,u,w):
        c=self.c
        return self._interpolate(c.bi[u,w],c.bi_context[u],c.bi_types[u],self.continuation(w))

    def lower_bigram(self,u,w):
        c=self.c
        return self._interpolate(c.lower[u,w],c.lower_context[u],c.lower_types[u],self.continuation(w))

    def probability(self,history,w):
        if not 0<=w<self.c.vocab_size:raise ValueError("Token outside fixed vocabulary.")
        if self.order==1:return self.unigram(w)
        if self.order==2:return self.bigram(history[-1],w) if len(history) else self.continuation(w)
        if len(history)==0:return self.continuation(w)
        if len(history)==1:return self.lower_bigram(history[-1],w)
        a,b=history[-2:]
        c=self.c
        return self._interpolate(c.tri[a,b,w],c.tri_context[a,b],c.tri_types[a,b],self.lower_bigram(b,w))

    def perplexity(self,contexts,targets):
        if len(targets)==0 or len(contexts)!=len(targets):raise ValueError("Empty or misaligned samples.")
        nll=math.fsum(-math.log(self.probability(tuple(map(int,h)),int(w))) for h,w in zip(contexts,targets))
        return math.exp(nll/len(targets))

    def next_id(self,history,excluded=(0,1)):
        return max((w for w in range(self.c.vocab_size) if w not in excluded),
                   key=lambda w:self.probability(history,w))
