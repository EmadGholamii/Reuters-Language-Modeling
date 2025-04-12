"""Word2Vec features: train on training text or read explicitly supplied vectors."""
import zlib
import numpy as np


def stable_hash(word):
    return zlib.crc32(word.encode("utf-8"))


def embedding_matrix(vocab,encoded_training,dimension=300,epochs=5,seed=42,vector_file=None,binary=True):
    """Return one frozen embedding row per token ID; no held-out text used."""
    from gensim.models import Word2Vec,KeyedVectors
    if vector_file:
        vectors=KeyedVectors.load_word2vec_format(str(vector_file),binary=binary)
        source="user-supplied word2vec-format vectors"
    else:
        sentences=[[vocab.words[idx] for idx in sentence] for sentence in encoded_training]
        model=Word2Vec(sentences=sentences,vector_size=dimension,window=5,min_count=1,
                       workers=1,sg=1,seed=seed,epochs=epochs,hashfxn=stable_hash)
        vectors=model.wv
        source="Word2Vec skip-gram trained only on corrected training split"
    dim=vectors.vector_size
    matrix=np.zeros((len(vocab),dim),dtype=np.float32)
    found=0
    for i,word in enumerate(vocab.words):
        if word in vectors:
            matrix[i]=vectors[word]
            found+=1
    return matrix,{"source":source,"dimension":dim,"covered_tokens":found,
                   "vocabulary_size":len(vocab),"zero_vector_oov":len(vocab)-found,
                   "word2vec_epochs":epochs if vector_file is None else None,"seed":seed}
