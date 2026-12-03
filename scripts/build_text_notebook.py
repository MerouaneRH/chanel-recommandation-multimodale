"""Generate and execute notebooks/03_text_descriptors.ipynb (Part 3).

Prerequisites:
    python -m src.nlp.extract
    python -m src.evaluation.text_benchmark
"""
from __future__ import annotations

from pathlib import Path

from notebook_utils import SETUP, write_and_execute
from cv_cells import text_cells
from text_readings import READ_CV, READ_RARE, READ_INDUCTIVE, SYNTHESIS, cv_claims_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03_text_descriptors.ipynb"

CELLS: list[tuple[str, str]] = [
("md", """# Partie 3 — Descripteurs textuels : extraction et comparaison

Sujet : S p.3–4, D p.8–10. Au moins une méthode classique (représentation sparse) et au moins deux
méthodes avancées (word embeddings ou Transformers) ; tester davantage est valorisé. Sept méthodes :

| Famille | Méthode | Principe | Entraînement |
|---|---|---|---|
| classique, sparse | `bow` | comptage des mots (hors mots-outils) | vocabulaire du corpus |
| classique, sparse | `tfidf_word` | TF-IDF sur mots et bigrammes de mots | IDF du corpus |
| classique, sparse | `tfidf_char` | TF-IDF sur n-grammes de caractères (3 à 5) | IDF du corpus |
| avancée, word embedding | `fasttext` | FastText skip-gram, moyenne des vecteurs de mots | entraîné sur le corpus |
| avancée, Transformer | `sbert_multilingual` | paraphrase-multilingual-MiniLM-L12-v2 (phrases) | pré-entraîné |
| avancée, Transformer | `mbert_mean` | BERT multilingue, moyenne de la dernière couche | pré-entraîné |
| avancée, Transformer | `clip_text` | encodeur texte de CLIP ViT-B/32 | pré-entraîné |

Les méthodes « corpus » sont entraînées sur les textes uniques (les titres répétés comptent une
fois, voir la partie 1), ceux de tous les produits, requêtes de test comprises. Cet apprentissage
n'utilise aucune étiquette (vocabulaire, IDF, vecteurs de mots) : c'est le fonctionnement normal
d'un catalogue, dont tous les textes sont connus à l'avance. Les n-grammes de caractères et les sous-mots de FastText visent les mots
composés allemands (« kalbsleder », « lammleder » partagent « leder »).

**Deux variantes de texte (décision D2).** `title_clean` : le titre seul, en allemand, comme le
demande le sujet. `text_enriched` : le nom du produit tiré de l'URL suivi du titre.

**Protocole.** Requêtes : les 415 produits du split `test` dont le titre n'est pas vide (les mêmes
pour les deux variantes). Galerie : les 1 428 produits. Une requête ne retrouve ni elle-même ni un
produit au texte strictement identique : des textes identiques ont des vecteurs identiques, ce qui
avantagerait toutes les méthodes de la même façon et masquerait les différences. La colonne
« P@10 avec doublons » remet ces textes identiques dans la galerie (seule la requête est exclue),
pour vérifier que les conclusions ne dépendent pas de ce choix. Pertinent = même étiquette
(`category1_code` ou `category2_code`, décision D1). C'est une approximation.

**Robustesse (S p.4).** Mêmes mesures sur les titres courts (3 mots ou moins), sur les titres
ambigus (un même titre utilisé dans plusieurs `category2_code`), et avec des requêtes tronquées à
leurs deux premiers mots. **Requêtes libres :** 28 requêtes écrites à la main en allemand,
français et anglais (`data/queries/text_queries.csv`), avec la catégorie attendue ; c'est ce que
taperait un utilisateur de la plateforme. Elles sont rédigées pour ce projet et ne constituent pas
un jeu de test indépendant."""),
("code", SETUP + """
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                   "TOKENIZERS_PARALLELISM": "false"})
import logging, warnings
warnings.filterwarnings("ignore")
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
import transformers; transformers.utils.logging.disable_progress_bar()
for name in ("huggingface_hub", "sentence_transformers", "transformers"):
    logging.getLogger(name).setLevel(logging.ERROR)
import json
import numpy as np
import pandas as pd
from IPython.display import display
from src.config import load_config
from src.data import eda_plots as ep
from src.evaluation import plots as pl
from src.evaluation.retrieval import cosine_matrix, masked_similarities, per_class_intra, top_k
from src.evaluation.text_benchmark import same_text_groups, text_meta, to_frame
from src.nlp.encoders import ALL_TEXT_METHODS, load_encoder
from src.nlp.extract import load_text_embeddings, variant_dir

ep.apply_style()
pd.set_option("display.width", 200, "display.precision", 3, "display.max_colwidth", 70)
cfg = load_config()
report = json.loads(Path("artifacts/metrics/text.json").read_text())
meta = text_meta()
handmade = pd.read_csv(cfg["nlp"]["queries_file"])
print("commit des métriques :", report["git_sha"][:10], "| modifié :", report["git_dirty"])
print(report["protocol"])"""),
("md", """## Titre seul ou texte enrichi ?"""),
("code", """f1t, f1e = to_frame(report, "category1_code", "title_clean"), to_frame(report, "category1_code", "text_enriched")
f2t, f2e = to_frame(report, "category2_code", "title_clean"), to_frame(report, "category2_code", "text_enriched")
pl.paired_dots(f1t["P@10"], f1e["P@10"], "titre seul", "texte enrichi",
               "P@10 par méthode, pertinence = même category1_code", "txt_variant_cat1", xlim=(0.5, 1.08));
pl.paired_dots(f2t["P@10"], f2e["P@10"], "titre seul", "texte enrichi",
               "P@10 par méthode, pertinence = même category2_code", "txt_variant_cat2", xlim=(0.3, 0.85));"""),
("code", """cols = ["P@10", "P@10 avec doublons", "mAP@10", "hasard P@10", "P@10 requêtes libres", "écart", "silhouette"]
print("category1_code")
display(pd.concat({"titre seul": f1t[cols], "texte enrichi": f1e[cols]}, axis=1).round(3))
print("category2_code")
display(pd.concat({"titre seul": f2t[cols], "texte enrichi": f2e[cols]}, axis=1).round(3))"""),
("md", """La suite porte sur la variante enrichie, meilleure pour toutes les méthodes ; les tableaux de la
variante « titre seul » sont dans `artifacts/metrics/text.json`."""),
("md", """## Similarité produits proches vs différents (S p.4, D p.10)

Similarité cosinus moyenne entre produits de la même catégorie (intra) et de catégories différentes
(inter), sur les produits `test`. Comme pour les images, les valeurs absolues ne se comparent pas
d'une méthode à l'autre ; l'écart et la silhouette, si."""),
("code", """pl.intra_inter(f1e, "Cosinus intra- vs inter-classe (category1_code, texte enrichi)", "txt_intra_inter_cat1");
display(f1e[["cos intra", "cos inter", "écart", "silhouette"]].sort_values("silhouette", ascending=False).round(3))"""),
("code", """test = (meta.split.eq("test") & ~meta.title_missing).to_numpy()
emb = {m: load_text_embeddings(m, "text_enriched") for m in ALL_TEXT_METHODS}
per_cat = pd.DataFrame({m: per_class_intra(emb[m][test], meta.category1_code.to_numpy()[test]) for m in ALL_TEXT_METHODS}).T
per_cat = per_cat[[c for c in pl.CAT1_ORDER if c in per_cat.columns]]
centered = per_cat.sub(per_cat.mean(axis=1), axis=0)
pl.heatmap(centered, "Cohérence intra-classe par catégorie, texte enrichi (écart à la moyenne de la méthode)",
           "txt_intra_by_cat", fmt="{:+.2f}");"""),
("md", """## Qualité sémantique : voisins d'un produit

Trois produits de test ; pour chaque méthode, les 5 textes les plus proches (texte enrichi)."""),
("code", """texts = meta.text_enriched.fillna("")
groups = same_text_groups(texts)
sims = {m: masked_similarities(emb[m], groups) for m in ALL_TEXT_METHODS}
def pick(cat2):
    return int(np.flatnonzero(meta.is_query & meta.category2_code.eq(cat2))[0])
for cat2 in ["HANDBAGS", "EARRINGS", "MOISTURIZERS"]:
    q = pick(cat2)
    print(f"\\nRequête [{meta.category2_code[q]}] : {texts[q]}")
    rows = {m: [f"[{meta.category2_code[j]}] {texts[j][:55]}" for j in top_k(sims[m][[q]], 5)[0]]
            for m in ALL_TEXT_METHODS}
    display(pd.DataFrame(rows, index=range(1, 6)).T)"""),
("md", """## Robustesse aux descriptions courtes, ambiguës ou tronquées (S p.4, D p.10)"""),
("code", """rob = f2e[["P@10", "P@10 courts", "P@10 longs", "P@10 ambigus", "P@10 tronqués"]]
print("Pertinence = même category2_code, texte enrichi")
print(f"{report['protocol']['n_short_queries']} requêtes courtes, {report['protocol']['n_ambiguous_queries']} ambiguës")
display(rob.round(3))
rob_t = f2t[["P@10", "P@10 courts", "P@10 longs", "P@10 ambigus", "P@10 tronqués"]]
print("Même chose, titre seul")
display(rob_t.round(3))
pl.paired_dots(f2e["P@10"], f2e["P@10 tronqués"], "requête complète", "deux premiers mots",
               "Requêtes tronquées à deux mots (category2_code, texte enrichi)", "txt_truncated", xlim=(0.3, 0.85));"""),
("md", """## Requêtes libres (allemand, français, anglais)"""),
("code", """rows = []
for key, r in report["methods"].items():
    for lab in ["category1_code", "category2_code"]:
        for lang, x in r[lab]["handmade_by_lang"].items():
            rows.append({"méthode": r["method"], "variante": r["variant"], "étiquette": lab, "langue": lang,
                         "P@10": x["precision@k"]})
hm = pd.DataFrame(rows)
tab = hm[hm.variante.eq("text_enriched")].pivot_table(index="méthode", columns=["étiquette", "langue"], values="P@10")
display(tab.round(2))
pl.metric_bars(f1e, "P@10 requêtes libres", None, "Requêtes libres : P@10, pertinence = category1_code attendue",
               "txt_handmade_cat1");"""),
("code", """examples = ["sac à main noir en cuir", "red lipstick", "herrenduft eau de toilette"]
shown = ["tfidf_char", "fasttext", "sbert_multilingual", "clip_text"]
encoders = {m: load_encoder(m, variant_dir("text_enriched")) for m in shown}
for qtext in examples:
    print(f"\\nRequête libre : « {qtext} »")
    rows = {}
    for m in shown:
        s = cosine_matrix(encoders[m].encode([qtext]), emb[m])
        rows[m] = [f"[{meta.category2_code[j]}] {texts[j][:50]}" for j in top_k(s, 5)[0]]
    display(pd.DataFrame(rows, index=range(1, 6)).T)"""),
("md", """## Visualisation des embeddings (t-SNE, produits test, texte enrichi)"""),
("code", """seed = cfg["seed"]
sub = np.flatnonzero(test)
dense = lambda x: x.toarray() if hasattr(x, "toarray") else x
pts = {m: pl.tsne_2d(dense(emb[m][sub]), seed, cfg["evaluation"]["tsne_perplexity"]) for m in ALL_TEXT_METHODS}
pl.tsne_grid(pts, meta.category1_code.to_numpy()[sub], "t-SNE de chaque descripteur texte, couleur = category1_code",
             "txt_tsne_all", ncols=4);"""),
("md", """## Coût"""),
("code", """cost = f1e[["famille", "dim", "ms/texte", "ms/requête"]].copy()
cost["entraînement (s)"] = [report["methods"][f"{m}|text_enriched"]["fit_seconds"] for m in cost.index]
display(cost.sort_values("ms/texte"))
print("ms/texte : encodage en lot des textes uniques, hors chargement du modèle (MPS pour les Transformers)."
      " ms/requête : une requête libre à la fois (encodage + score contre la galerie + top 10), comme dans la plateforme.")"""),
("md", """## Synthèse de la première analyse (split unique)

Chiffres tirés de `artifacts/metrics/text.json` ; la cellule suivante les vérifie un par un.
« Pertinent » = même catégorie (approximation, pas de jugement humain).

**Le texte enrichi l'emporte partout (décision D2).** Ajouter le nom du produit tiré de l'URL au
titre améliore les 7 méthodes : +0,045 à +0,080 de P@10 en `category1_code`, +0,092 à +0,150 en
`category2_code`. Le gain se réduit sans tout effacer quand les textes identiques restent dans la
galerie (+0,023 à +0,062 et +0,066 à +0,121) : le titre seul profite alors de ses nombreux
doublons, souvent de la même catégorie. Le titre seul décrit la matière et la couleur ; le nom dit
ce qu'est le produit.

**Recherche produit → produit : les méthodes entraînées sur le corpus suffisent.**
- Titre seul : TF-IDF sur n-grammes de caractères est la meilleure méthode sur les deux étiquettes
  (0,916 et 0,612) ; les n-grammes captent les mots composés allemands.
- Texte enrichi : FastText est en tête en `category1_code` (0,978, et la meilleure silhouette,
  0,418) ; en `category2_code`, CLIP texte (0,725) devance de peu FastText et TF-IDF mots (0,716).
  Sur ce vocabulaire étroit et répétitif, un modèle appris sur 1 331 textes vaut un Transformer.

**Requêtes libres : les Transformers multilingues prennent l'avantage.** Sur les 28 requêtes écrites
à la main, CLIP texte (0,729) et SBERT multilingue (0,718) dépassent nettement les méthodes corpus
(0,557 au mieux, TF-IDF caractères). L'écart vient des langues. En anglais, BoW et FastText tombent
à 0,25 et 0,16 (mots absents du vocabulaire allemand), alors que CLIP (0,79) et SBERT (0,75)
tiennent. En français, SBERT (0,63) devance CLIP (0,60). En allemand, la langue du catalogue, les
méthodes corpus reprennent l'avantage : FastText 0,82 et TF-IDF caractères 0,80 contre 0,76 pour
CLIP. BERT multilingue moyenné, sans entraînement sur des phrases, est le plus faible (0,457).
Ces requêtes sont peu nombreuses (7 à 13 par langue) et écrites pour ce projet : ordre de grandeur,
pas mesure fine.

**Robustesse.**
- Titres courts (3 mots ou moins, titre seul) : toutes les méthodes perdent de 0,10 à 0,17 de P@10
  en `category2_code` par rapport aux titres longs.
- Requêtes tronquées à deux mots : les méthodes corpus résistent (FastText −0,035), les
  Transformers s'effondrent (CLIP −0,305, BERT multilingue −0,282, SBERT −0,195) : ils s'appuient
  sur le contexte de la phrase entière.
- Titres ambigus (même titre dans plusieurs `category2_code`) : P@10 `category2_code` autour de
  0,5 pour toutes les méthodes ; CLIP texte est le meilleur (0,561) grâce au nom du produit.

**Choix pour la plateforme (partie 4).** Galerie indexée sur le texte enrichi, requêtes encodées par
CLIP texte : meilleur sur l'ensemble des requêtes libres et en `category2_code`, jamais loin du
meilleur dans chaque langue, et dans le même espace que CLIP image, ce qui permettra de combiner
les deux scores. Faiblesses connues : les requêtes très courtes (un ou deux mots) et l'allemand,
où FastText fait mieux. Combiner les scores CLIP et FastText est une piste à tester dans la
partie 4. Coût : environ 10 ms par requête pour CLIP sur MPS, contre 0,1 ms pour FastText."""),
("code", """# Vérification : chaque chiffre cité dans la synthèse doit correspondre à text.json
F = {(lab, v): to_frame(report, lab, v) for lab in ["category1_code", "category2_code"] for v in ["title_clean", "text_enriched"]}
r3 = lambda x: round(float(x), 3)
gain1 = (F["category1_code", "text_enriched"]["P@10"] - F["category1_code", "title_clean"]["P@10"])
gain2 = (F["category2_code", "text_enriched"]["P@10"] - F["category2_code", "title_clean"]["P@10"])
e1, e2, t2 = F["category1_code", "text_enriched"], F["category2_code", "text_enriched"], F["category2_code", "title_clean"]
by_lang = lambda m, lang: round(report["methods"][f"{m}|text_enriched"]["category1_code"]["handmade_by_lang"][lang]["precision@k"], 2)
drop = (e2["P@10"] - e2["P@10 tronqués"])
short_gap = (t2["P@10 longs"] - t2["P@10 courts"])
claims = {
    "gain cat1 min": (r3(gain1.min()), 0.045), "gain cat1 max": (r3(gain1.max()), 0.080),
    "gain cat2 min": (r3(gain2.min()), 0.092), "gain cat2 max": (r3(gain2.max()), 0.150),
    "toutes améliorées": (bool((gain1 > 0).all() and (gain2 > 0).all()), True),
    "titre seul meilleur cat1": (F["category1_code", "title_clean"]["P@10"].idxmax(), "tfidf_char"),
    "titre seul meilleur cat2": (t2["P@10"].idxmax(), "tfidf_char"),
    "tfidf_char titre cat1": (r3(F["category1_code", "title_clean"].loc["tfidf_char", "P@10"]), 0.916),
    "tfidf_char titre cat2": (r3(t2.loc["tfidf_char", "P@10"]), 0.612),
    "enrichi meilleur cat1": (e1["P@10"].idxmax(), "fasttext"), "fasttext cat1": (r3(e1.loc["fasttext", "P@10"]), 0.978),
    "fasttext meilleure silhouette cat1": (e1["silhouette"].idxmax(), "fasttext"), "fasttext sil": (r3(e1.loc["fasttext", "silhouette"]), 0.418),
    "enrichi meilleur cat2": (e2["P@10"].idxmax(), "clip_text"), "clip cat2": (r3(e2.loc["clip_text", "P@10"]), 0.725),
    "fasttext cat2": (r3(e2.loc["fasttext", "P@10"]), 0.716), "tfidf_word cat2": (r3(e2.loc["tfidf_word", "P@10"]), 0.716),
    "textes uniques": (report["methods"]["fasttext|text_enriched"]["fit_seconds"] >= 0 and json.loads((variant_dir("text_enriched") / "fasttext.json").read_text())["n_unique_texts"], 1331),
    "requêtes libres": (report["protocol"]["n_handmade_queries"], 28),
    "clip libre": (r3(e1.loc["clip_text", "P@10 requêtes libres"]), 0.729), "sbert libre": (r3(e1.loc["sbert_multilingual", "P@10 requêtes libres"]), 0.718),
    "meilleure corpus libre": (r3(e1.loc[["bow", "tfidf_word", "tfidf_char", "fasttext"], "P@10 requêtes libres"].max()), 0.557),
    "bow en": (by_lang("bow", "en"), 0.25), "fasttext en": (by_lang("fasttext", "en"), 0.16),
    "clip en": (by_lang("clip_text", "en"), 0.79), "sbert en": (by_lang("sbert_multilingual", "en"), 0.75),
    "mbert libre": (r3(e1.loc["mbert_mean", "P@10 requêtes libres"]), 0.457),
    "mbert le plus faible libre": (e1["P@10 requêtes libres"].idxmin(), "mbert_mean"),
    "requêtes par langue": (sorted(handmade.lang.value_counts().tolist()), [7, 8, 13]),
    "titres courts écart min": (round(short_gap.min(), 2), 0.10), "titres courts écart max": (round(short_gap.max(), 2), 0.17),
    "tronqué fasttext": (r3(drop["fasttext"]), 0.035), "tronqué clip": (r3(drop["clip_text"]), 0.305),
    "tronqué mbert": (r3(drop["mbert_mean"]), 0.282), "tronqué sbert": (r3(drop["sbert_multilingual"]), 0.195),
    "ambigus meilleur": (e2["P@10 ambigus"].idxmax(), "clip_text"), "ambigus clip": (r3(e2.loc["clip_text", "P@10 ambigus"]), 0.561),
    "ambigus ~0.5": (bool(e2["P@10 ambigus"].between(0.45, 0.57).all()), True),
    "gain doublons cat1 min": (r3((e1["P@10 avec doublons"] - F["category1_code", "title_clean"]["P@10 avec doublons"]).min()), 0.023),
    "gain doublons cat1 max": (r3((e1["P@10 avec doublons"] - F["category1_code", "title_clean"]["P@10 avec doublons"]).max()), 0.062),
    "gain doublons cat2 min": (r3((e2["P@10 avec doublons"] - t2["P@10 avec doublons"]).min()), 0.066),
    "gain doublons cat2 max": (r3((e2["P@10 avec doublons"] - t2["P@10 avec doublons"]).max()), 0.121),
    "sbert fr": (by_lang("sbert_multilingual", "fr"), 0.63), "clip fr": (by_lang("clip_text", "fr"), 0.60),
    "fasttext de": (by_lang("fasttext", "de"), 0.82), "tfidf_char de": (by_lang("tfidf_char", "de"), 0.80),
    "clip de": (by_lang("clip_text", "de"), 0.76),
    "clip ms/requête ~10": (round(e1.loc["clip_text", "ms/requête"]), 10),
    "fasttext ms/requête ~0.1": (round(e1.loc["fasttext", "ms/requête"], 1), 0.1),
}
bad = {k: (got, want) for k, (got, want) in claims.items() if got != want}
print(f"{len(claims) - len(bad)} / {len(claims)} chiffres vérifiés")
assert not bad, bad"""),
*text_cells(READ_CV, READ_RARE, READ_INDUCTIVE),
("md", SYNTHESIS),
("code", cv_claims_cell()),
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
