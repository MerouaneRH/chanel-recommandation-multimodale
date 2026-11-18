"""Text encoders for Part 3 (S p.3-4, D p.8-10).

Every encoder has the same interface:
    enc = build_encoder(name)
    enc.fit(unique_texts)          # no-op for pretrained models
    X = enc.encode(texts)          # rows L2-normalised; scipy CSR for sparse methods
    enc.save(dir) / load_encoder(name, dir)

Classic, sparse (fitted on the de-duplicated corpus, see dedup_corpus):
- bow         : word counts
- tfidf_word  : TF-IDF on words and word bigrams
- tfidf_char  : TF-IDF on character 3-5-grams inside word boundaries; robust
                to German compounds ("kalbsleder" shares "leder" with "lammleder")

Advanced:
- fasttext            : FastText skip-gram trained on the corpus; a text is
                        the mean of its word vectors (subwords cover unseen words)
- sbert_multilingual  : paraphrase-multilingual-MiniLM-L12-v2, sentence-trained
- mbert_mean          : multilingual BERT, mean of the last hidden layer (no
                        sentence training: shows what that training brings)
- clip_text           : CLIP ViT-B/32 text encoder, same space as the CLIP image
                        encoder of Part 2 (trained on English captions)
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

from src.config import load_config
from src.vision.deep import get_device, l2_normalize

SPARSE = ("bow", "tfidf_word", "tfidf_char")
DENSE = ("fasttext", "sbert_multilingual", "mbert_mean", "clip_text")
ALL_TEXT_METHODS = SPARSE + DENSE
# Added after Part 3 (improvement wave): CLIP's text tower distilled into a
# multilingual model, in the same space as the CLIP ViT-B/32 image encoder.
EXTRA_TEXT_METHODS = ("mclip_text",)
SENTENCE_TRANSFORMERS = ("sbert_multilingual", "mclip_text")

# Frequent German / French function words in the titles and URL names
STOPWORDS = sorted({
    "und", "mit", "für", "fuer", "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen",
    "einem", "einer", "im", "in", "zu", "zum", "zur", "von", "vom", "auf", "aus", "bei", "an",
    "am", "gegen", "sich", "für", "le", "la", "les", "de", "du", "des", "et", "l", "d",
})
TOKEN = re.compile(r"(?u)\b\w\w+\b")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class SparseEncoder:
    def __init__(self, name: str):
        self.name = name
        p = dict(load_config()["nlp"]["sparse"][name])
        p["ngram_range"] = tuple(p["ngram_range"])
        if name == "bow":
            self.vec = CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, **p)
        elif name == "tfidf_word":
            self.vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False, **p)
        else:
            self.vec = TfidfVectorizer(analyzer="char_wb", lowercase=True, **p)

    def fit(self, corpus: list[str]) -> "SparseEncoder":
        self.vec.fit(corpus)
        return self

    def encode(self, texts: list[str]) -> sparse.csr_matrix:
        return sk_normalize(self.vec.transform(texts).astype(np.float32)).tocsr()

    @property
    def dim(self) -> int:
        return len(self.vec.vocabulary_)

    def save(self, d: Path) -> None:
        joblib.dump(self.vec, d / f"{self.name}.joblib")

    def load(self, d: Path) -> "SparseEncoder":
        self.vec = joblib.load(d / f"{self.name}.joblib")
        return self


class FastTextEncoder:
    name = "fasttext"

    def __init__(self):
        self.model = None

    def fit(self, corpus: list[str]) -> "FastTextEncoder":
        from gensim.models import FastText

        cfg = load_config()
        p = cfg["nlp"]["fasttext"]
        sentences = [tokenize(t) for t in corpus]
        # workers=1 makes training deterministic for a given seed
        self.model = FastText(sentences=sentences, seed=cfg["seed"], workers=1, **p)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        dim = self.model.wv.vector_size
        out = np.zeros((len(texts), dim), np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            if toks:
                out[i] = np.mean([self.model.wv[w] for w in toks], axis=0)
        return l2_normalize(out)

    @property
    def dim(self) -> int:
        return self.model.wv.vector_size

    def save(self, d: Path) -> None:
        self.model.save(str(d / "fasttext.model"))

    def load(self, d: Path) -> "FastTextEncoder":
        from gensim.models import FastText
        self.model = FastText.load(str(d / "fasttext.model"))
        return self


class TransformerEncoder:
    """Pretrained encoders; `fit` does nothing."""

    def __init__(self, name: str):
        self.name = name
        self.hf_id = load_config()["nlp"]["transformers"][name]["hf_id"]
        self.device = get_device()
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch  # noqa: F401
        if self.name in SENTENCE_TRANSFORMERS:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.hf_id, device=str(self.device))
        elif self.name == "mbert_mean":
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.hf_id)
            self._model = AutoModel.from_pretrained(self.hf_id).eval().to(self.device)
        else:
            from transformers import CLIPModel, CLIPTokenizer
            self._tok = CLIPTokenizer.from_pretrained(self.hf_id)
            self._model = CLIPModel.from_pretrained(self.hf_id).eval().to(self.device)

    def fit(self, corpus: list[str]) -> "TransformerEncoder":
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        self._load()
        bs = load_config()["nlp"]["batch_size"]
        texts = [t if t.strip() else " " for t in texts]  # empty strings break some tokenizers
        if self.name in SENTENCE_TRANSFORMERS:
            return l2_normalize(self._model.encode(texts, batch_size=bs, convert_to_numpy=True,
                                                   show_progress_bar=False))
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = self._tok(texts[i:i + bs], padding=True, truncation=True,
                                  max_length=77 if self.name == "clip_text" else 128,
                                  return_tensors="pt").to(self.device)
                if self.name == "mbert_mean":
                    h = self._model(**batch).last_hidden_state
                    m = batch["attention_mask"].unsqueeze(-1).float()
                    feats = (h * m).sum(1) / m.sum(1).clamp(min=1)
                else:
                    o = self._model.get_text_features(**batch)
                    feats = getattr(o, "pooler_output", o)  # transformers >= 5 returns an output object
                out.append(feats.float().cpu().numpy())
        return l2_normalize(np.concatenate(out))

    @property
    def dim(self) -> int:
        self._load()
        if self.name in SENTENCE_TRANSFORMERS:
            return self._model.get_sentence_embedding_dimension()
        if self.name == "mbert_mean":
            return self._model.config.hidden_size
        return self._model.config.projection_dim

    def save(self, d: Path) -> None:  # pretrained: nothing to save
        pass

    def load(self, d: Path) -> "TransformerEncoder":
        return self


def build_encoder(name: str):
    if name in SPARSE:
        return SparseEncoder(name)
    if name == "fasttext":
        return FastTextEncoder()
    if name in DENSE or name in EXTRA_TEXT_METHODS:
        return TransformerEncoder(name)
    raise ValueError(name)


def load_encoder(name: str, directory: Path):
    """A fitted encoder, ready to encode new queries (used by the platform)."""
    return build_encoder(name).load(directory)
