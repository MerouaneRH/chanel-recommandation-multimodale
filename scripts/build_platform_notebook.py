"""Generate and execute notebooks/04_platform_validation.ipynb (Part 4).

Prerequisites: Parts 2 and 3 artifacts, then
    python -m src.evaluation.fusion_benchmark
"""
from __future__ import annotations

from pathlib import Path

from notebook_utils import SETUP, write_and_execute
from platform_new_cells import CELLS as NEW_CELLS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "04_platform_validation.ipynb"

QUIET = """
os.environ.update({"TRANSFORMERS_VERBOSITY": "error", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_VERBOSITY": "error",
                   "TOKENIZERS_PARALLELISM": "false"})
import logging, warnings
warnings.filterwarnings("ignore")
for name in ("huggingface_hub", "sentence_transformers", "transformers",
             "torch.distributed.elastic.multiprocessing.redirects"):
    logging.getLogger(name).setLevel(logging.ERROR)
import transformers; transformers.utils.logging.disable_progress_bar()"""

CELLS: list[tuple[str, str]] = [
("md", """# Partie 4 — Plateforme de recommandation : pondération et validation

Sujet : S p.4–5, D p.11–12. La plateforme (`app/app.py`, Streamlit) propose trois modes :

| Mode | Entrée | Galerie | Descripteurs par défaut |
|---|---|---|---|
| Recherche par image | une image chargée ou un produit du catalogue | 904 produits avec image | CLIP ViT-B/32 |
| Recherche par texte | une description libre (de, fr, en) | 1 428 produits, texte enrichi | CLIP texte |
| Recherche combinée | une image et un texte | 904 produits avec image | CLIP ViT-B/32 + (CLIP texte + FastText) |

Les choix par défaut viennent des parties 2 et 3 ; les autres descripteurs restent sélectionnables.
La similarité est le cosinus entre descripteurs normalisés (D p.12). Ce notebook :
1. choisit la pondération image/texte de la recherche combinée (D p.12, « pondération ») ;
2. valide la plateforme sur des cas pratiques concrets (D p.12, « validation »), en appelant le
   même moteur que l'application (`src/recommendation/engine.py`).

**Pondération.** `score = α · image + (1 − α) · texte`, chaque score étant standardisé (z-score)
sur la galerie pour la requête courante : les cosinus image et texte n'ont pas la même échelle.
Les requêtes combinées sont simulées à partir de produits du catalogue : l'image du produit plus
soit son titre (matière et couleur, en allemand), soit les deux premiers mots de son nom. α est
choisi sur les requêtes du split `train`, puis mesuré sur les requêtes `test`."""),
("code", SETUP + QUIET + """
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from src.config import load_config
from src.data import eda_plots as ep
from src.data.images import load_rgb
from src.evaluation import plots as pl
from src.recommendation.engine import InvalidQuery, Recommender, image_from_bytes

ep.apply_style()
pd.set_option("display.width", 200, "display.precision", 3, "display.max_colwidth", 60)
cfg = load_config()
fusion = json.loads(Path("artifacts/metrics/fusion.json").read_text())
print("commit des métriques :", fusion["git_sha"][:10], "| modifié :", fusion["git_dirty"])
# Sections 1 to 3 reproduce the first version of the platform (CLIP image, CLIP texte + FastText, no
# attribute re-ranking): the defaults have changed since (README), so they are pinned here.
# Section 4 names its methods explicitly.
rec = Recommender(image_method="clip_vit_b32", text_method="clip_text+fasttext")
rec.attr_weight = 0.0"""),
("md", """## 1. Choix de α pour la recherche combinée"""),
("code", """rows = []
for key, r in fusion["combined"].items():
    rows.append({"image": r["image_method"], "texte": r["text_method"], "texte requête": r["query_text"],
                 "normalisation": r["norm"], "α choisi (train)": r["alpha_chosen_on_train"],
                 "P@10 univers": r["test_at_chosen"]["category1_code"],
                 "image seule": r["test_image_only"]["category1_code"],
                 "texte seul": r["test_text_only"]["category1_code"],
                 "P@10 sous-cat.": r["test_at_chosen"]["category2_code"],
                 "image seule ": r["test_image_only"]["category2_code"],
                 "texte seul ": r["test_text_only"]["category2_code"]})
tab = pd.DataFrame(rows)
print(f"Requêtes test : {next(iter(fusion['combined'].values()))['n_test_queries']}, "
      f"requêtes train : {next(iter(fusion['combined'].values()))['n_train_queries']}")
display(tab.round(3))"""),
("md", """**Contrôle plus strict.** 455 des 904 produits partagent leur titre exact avec un autre produit.
Quand la requête texte est le titre, le côté texte retrouve ces jumeaux sans effort. Le tableau
suivant reprend le même α en excluant aussi les produits au titre identique."""),
("code", """rows = []
for key, r in fusion["combined"].items():
    s = r.get("test_strict_title_twins")
    if s:
        rows.append({"image": r["image_method"], "texte": r["text_method"], "α": r["alpha_chosen_on_train"],
                     **{f"{name} {lab[:9]}": s[name][lab] for name in ["at_chosen", "image_only", "text_only"]
                        for lab in ["category1_code", "category2_code"]}})
strict_tab = pd.DataFrame(rows).rename(columns=lambda c: c.replace("at_chosen", "fusion").replace("image_only", "image seule")
                                       .replace("text_only", "texte seul").replace("category1", "univers").replace("category2", "sous-cat."))
display(strict_tab.round(3))"""),
("code", """def alpha_curves(keys, title, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    for ax, lab, lt in zip(axes, ["category1_code", "category2_code"], ["univers", "sous-catégorie"]):
        for i, key in enumerate(keys):
            r = fusion["combined"][key]
            a = r["alpha_grid"]
            y = r["curves"]["test"][lab]
            lbl = f"{r['image_method']} + {r['text_method']} ({r['query_text']})"
            ax.plot(a, y, color=pl.CATEGORICAL[i], linewidth=2, label=lbl)
            best = r["alpha_chosen_on_train"]
            ax.scatter([best], [y[a.index(best)]], color=pl.CATEGORICAL[i], s=40, zorder=3,
                       edgecolors=ep.SURFACE, linewidths=1.5)
        ax.set_title(f"P@10 test, pertinence = {lt}")
        ax.set_xlabel("α (poids de l'image)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    ep.save(fig, name)

keys_title = [k for k in fusion["combined"] if k.endswith("|title|zscore")]
alpha_curves(keys_title, "Recherche combinée selon α (requête texte = titre) ; point = α choisi sur train",
             "plat_alpha_title")
keys_name = [k for k in fusion["combined"] if k.endswith("|name2|zscore")]
alpha_curves(keys_name, "Recherche combinée selon α (requête texte = 2 premiers mots du nom)", "plat_alpha_name2")"""),
("md", """## 2. Fusion de deux encodeurs texte : CLIP texte + FastText

La partie 3 a montré que CLIP texte est meilleur sur les requêtes libres multilingues et FastText
sur les textes du catalogue et les requêtes courtes. Leur moyenne standardisée (poids 0,5, fixé
avant la mesure) est comparée à chacun."""),
("code", """rows = []
for m, d in fusion["text_fusion"].items():
    for lab in ["category1_code", "category2_code"]:
        rows.append({"méthode": m, "étiquette": lab, "produit → produit": d[lab]["products"],
                     "tronquées (2 mots)": d[lab]["truncated"], "requêtes libres": d[lab]["handmade"],
                     **{f"libres {k}": v for k, v in d[lab]["handmade_by_lang"].items()}})
tf = pd.DataFrame(rows).set_index(["étiquette", "méthode"]).sort_index()
display(tf.round(3))"""),
("md", """## 3. Validation sur des cas pratiques

Les requêtes images viennent du split `test` ; le produit requête est exclu de ses propres
résultats, comme si l'utilisateur chargeait une photo du produit."""),
("code", """def grid(out, title, name, query_img=None):
    res = out.results
    files = ([] if query_img is None else [None]) + list(res.image_path)
    caps = ([] if query_img is None else ["requête"]) + [
        f"{r.category2_code[:16]}\\n{(r.url_name or '')[:22]}" for r in res.itertuples()]
    n = len(files)
    fig, axes = plt.subplots(1 if n <= 6 else 2, min(n, 6) if n <= 6 else (n + 1) // 2, figsize=(2.1 * min(6, n) if n <= 6 else 2.1 * ((n + 1) // 2), 2.6 if n <= 6 else 5.0))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, f, c in zip(np.atleast_1d(axes).ravel(), files, caps):
        im = query_img if f is None else (load_rgb(f) if isinstance(f, str) else None)
        if im is not None:
            ax.imshow(ep.pad_to_square(im).resize((150, 150)))
        else:
            ax.text(0.5, 0.5, "pas d'image", ha="center", va="center", color=ep.MUTED, fontsize=8)
        ax.set_title(c, fontsize=7, loc="center", fontweight="normal")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9 if n > 6 else 0.84))
    ep.save(fig, name)
    plt.show()

ex = rec.products.loc[rec.image_rows].copy()
from src.evaluation.split import load_split
ex["split"] = ex.product_code.map(load_split())
def test_example(cat2, word=None):
    sel = ex.split.eq("test") & ex.category2_code.eq(cat2) & ~ex.img_shared_photo
    if word:
        sel &= ex.title_clean.str.contains(word, na=False)
    return ex[sel].index[0]"""),
("md", """### Cas 1 — Recherche par image : un sac noir, des lunettes, une montre"""),
("code", """img_cases = {}
for cat2 in ["HANDBAGS", "SUNGLASSES", "WATCHES"]:
    row = test_example(cat2)
    img = load_rgb(rec.products.image_path[row])
    out = rec.search_image(img, exclude_rows=[row])
    img_cases[cat2] = out.results.category2_code.eq(cat2).mean()
    if cat2 == "HANDBAGS":
        bag_img_out = out
    grid(out, f"Image → {cat2} : {img_cases[cat2]:.0%} des 10 résultats dans la même sous-catégorie",
         f"plat_case_image_{cat2.lower()}", img)
display(pd.Series(img_cases, name="part de la même sous-catégorie (top 10)").to_frame())"""),
("md", """### Cas 2 — Recherche par texte : requêtes libres en trois langues"""),
("code", """cases = [("sac à main noir en cuir", "HANDBAGS"), ("red lipstick", "LIPS"),
         ("ohrringe aus weißgold mit diamanten", "EARRINGS"), ("herrenduft eau de toilette", "MEN")]
rows = []
for text, cat2 in cases:
    for m in ["clip_text", "sbert_multilingual", "clip_text+fasttext", "fasttext"]:
        out = rec.search_text(text, method=m)
        rows.append({"requête": text, "méthode": m, "attendu": cat2,
                     "part attendue (top 10)": out.results.category2_code.eq(cat2).mean(),
                     "1er résultat": f"[{out.results.category2_code[0]}] {out.results.url_name[0][:45]}"})
text_cases = pd.DataFrame(rows).set_index(["requête", "méthode"])
display(text_cases)
out = rec.search_text("red lipstick")
grid(out, "Texte « red lipstick » → CLIP texte", "plat_case_text_lipstick")"""),
("md", """### Cas 3 — Recherche combinée : un sac noir + « rosa »

Le texte doit orienter les résultats vers la couleur demandée sans perdre le type de produit.
On fait varier α et on compte, parmi les 10 résultats, les sacs (`HANDBAGS` ou
`SMALL LEATHER GOODS`) et les produits dont le titre contient « rosa »."""),
("code", """row = test_example("HANDBAGS", "schwarz")
bag = load_rgb(rec.products.image_path[row])
bags = {"HANDBAGS", "SMALL LEATHER GOODS"}
rows = []
for a in [1.0, 0.85, 0.7, 0.55, 0.4, 0.2, 0.0]:
    out = rec.search_combined(bag, "rosa", alpha=a, exclude_rows=[row])
    r = out.results
    rows.append({"α": a, "sacs / 10": int(r.category2_code.isin(bags).sum()),
                 "« rosa » / 10": int(r.title_clean.str.contains("rosa", na=False).sum()),
                 "sacs « rosa » / 10": int((r.category2_code.isin(bags) & r.title_clean.str.contains("rosa", na=False)).sum())})
alpha_case = pd.DataFrame(rows).set_index("α")
display(alpha_case)
print("Sacs dont le titre contient « rosa » dans la galerie :",
      int((ex.category2_code.isin(bags) & ex.title_clean.str.contains("rosa", na=False)).sum()))
rows = []
for tm in ["clip_text+fasttext", "clip_text", "fasttext", "sbert_multilingual", "tfidf_char"]:
    for a in [0.7, 0.55, 0.4]:
        r = rec.search_combined(bag, "rosa", alpha=a, text_method=tm, exclude_rows=[row]).results
        rows.append({"descripteur texte": tm, "α": a, "sacs / 10": int(r.category2_code.isin(bags).sum()),
                     "sacs « rosa » / 10": int((r.category2_code.isin(bags) & r.title_clean.str.contains("rosa", na=False)).sum())})
by_text = pd.DataFrame(rows).pivot(index="descripteur texte", columns="α")
display(by_text)
grid(rec.search_combined(bag, "rosa", alpha=0.7, text_method="tfidf_char", exclude_rows=[row]),
     "Sac noir + « rosa », α = 0.7, texte TF-IDF caractères", "plat_case_combined_rosa", bag)"""),
("md", """### Cas 4 — Entrées invalides et temps de réponse"""),
("code", """for label, call in [("image corrompue", lambda: image_from_bytes(b"not an image")),
                    ("texte vide", lambda: rec.search_text("   ")),
                    ("combinée sans texte", lambda: rec.search_combined(bag, "", alpha=0.5))]:
    try:
        call()
        print(f"{label} : accepté (inattendu)")
    except InvalidQuery as exc:
        print(f"{label} : refusé proprement -> {exc}")

import time
def timeit(fn, n=10):
    fn()  # échauffement
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return 1000 * (time.perf_counter() - t0) / n
lat = pd.Series({
    "image (CLIP)": timeit(lambda: rec.search_image(bag)),
    "texte (CLIP)": timeit(lambda: rec.search_text("sac noir")),
    "texte (FastText)": timeit(lambda: rec.search_text("sac noir", method="fasttext")),
    "combinée (CLIP + CLIP/FastText)": timeit(lambda: rec.search_combined(bag, "rosa", alpha=0.7)),
}, name="ms par requête (modèles chargés, MPS)")
display(lat.round(1).to_frame())"""),
("md", """## Synthèse

Chiffres tirés de `artifacts/metrics/fusion.json` et des cas ci-dessus ; la cellule suivante les
vérifie.

**Pondération (recherche combinée).**
- Avec CLIP image + CLIP texte, α choisi sur train vaut 0,8 et la fusion n'apporte presque rien
  (P@10 test 0,920 contre 0,915 pour l'image seule, en univers) : CLIP texte est faible sur les
  titres allemands courts.
- Avec CLIP image + (CLIP texte + FastText), α = 0,7 et la fusion dépasse chacune de ses deux
  parties : P@10 0,951 en univers (image seule 0,915, texte seul 0,937) et 0,724 en
  sous-catégorie (0,686 et 0,554). C'est le réglage par défaut de la recherche combinée.
- Le gain résiste au contrôle strict (produits au titre identique exclus) : 0,946 contre 0,908 pour
  l'image et 0,925 pour le texte en univers, 0,705 contre 0,677 et 0,522 en sous-catégorie. Pour
  CLIP image + CLIP texte, en revanche, il disparaît (0,675 contre 0,677 en sous-catégorie).
- ResNet50 fine-tuné + FastText donne les meilleurs chiffres (0,960 et 0,775, α = 0,5), mais le
  modèle a vu les images `train` : le choix de α y est seulement indicatif. L'option reste
  disponible dans l'application.
- Standardiser les scores (z-score) ou non change P@10 de 0,0025 au plus ici ; la standardisation
  est gardée parce qu'elle rend α comparable d'un couple de descripteurs à l'autre.

**Fusion CLIP texte + FastText pour la recherche par texte : non retenue par défaut.** Elle gagne
sur les requêtes du type catalogue (P@10 sous-catégorie 0,758 contre 0,725 et 0,716) et sur les
requêtes libres en allemand (0,854), mais perd en français (0,343) et en anglais (0,600) face à
CLIP seul (0,600 et 0,79). La recherche par texte garde CLIP texte par défaut.

**Cas pratiques.**
- Image : pour le sac, 7 sacs et 3 articles de petite maroquinerie ; 10 lunettes de soleil sur 10
  pour les lunettes ; 10 montres sur 10 pour la montre.
- Texte : « red lipstick » donne 9 rouges à lèvres sur 10 avec CLIP ; « ohrringe aus weißgold mit
  diamanten » 7 boucles d'oreilles sur 10 (8 avec la fusion). Échec net sur « sac à main noir en
  cuir » : aucun sac avec CLIP, la fusion ou FastText, 3 sur 10 avec SBERT. Le français est le
  point faible de CLIP texte, et le catalogue ne contient aucun mot français pour les sacs.
- Combinée, sac noir + « rosa » : avec le réglage par défaut, les 10 résultats restent des sacs
  mais un seul est rose (sur 9 sacs roses dans la galerie). Avec TF-IDF caractères comme
  descripteur texte, 5 sacs roses sur 10 à α = 0,7. Pour modifier un attribut précis (couleur,
  matière), la correspondance exacte des mots fonctionne mieux. Ce n'est qu'un cas : le réglage
  par défaut n'est pas changé, mais l'option est proposée dans l'application.
- Entrées invalides (image corrompue, texte vide) : refusées avec un message, sans erreur.
- Temps de réponse, modèles chargés : environ 19 ms par image, 10 ms par texte (CLIP), 29 ms en
  combiné. Le premier appel charge les modèles (quelques secondes)."""),
("code", """# Vérification des chiffres de la synthèse
C = fusion["combined"]
r3 = lambda x: round(float(x), 3)
cc = C["clip_vit_b32|clip_text|title|zscore"]; cf = C["clip_vit_b32|clip_text+fasttext|title|zscore"]
rf = C["resnet50_ft|fasttext|title|zscore"]; raw = C["clip_vit_b32|clip_text|title|raw"]
T = fusion["text_fusion"]
claims = {
    "clip+clip alpha": (cc["alpha_chosen_on_train"], 0.8),
    "clip+clip cat1": (r3(cc["test_at_chosen"]["category1_code"]), 0.920), "image seule cat1": (r3(cc["test_image_only"]["category1_code"]), 0.915),
    "clip+ft alpha": (cf["alpha_chosen_on_train"], 0.7),
    "clip+ft cat1": (r3(cf["test_at_chosen"]["category1_code"]), 0.951), "texte seul cat1": (r3(cf["test_text_only"]["category1_code"]), 0.937),
    "clip+ft cat2": (r3(cf["test_at_chosen"]["category2_code"]), 0.724), "image seule cat2": (r3(cf["test_image_only"]["category2_code"]), 0.686),
    "texte seul cat2": (r3(cf["test_text_only"]["category2_code"]), 0.554),
    "fusion > parties": (cf["test_at_chosen"]["category1_code"] > max(cf["test_image_only"]["category1_code"], cf["test_text_only"]["category1_code"])
                         and cf["test_at_chosen"]["category2_code"] > max(cf["test_image_only"]["category2_code"], cf["test_text_only"]["category2_code"]), True),
    "strict fusion cat1": (r3(cf["test_strict_title_twins"]["at_chosen"]["category1_code"]), 0.946),
    "strict image cat1": (r3(cf["test_strict_title_twins"]["image_only"]["category1_code"]), 0.908),
    "strict texte cat1": (r3(cf["test_strict_title_twins"]["text_only"]["category1_code"]), 0.925),
    "strict fusion cat2": (r3(cf["test_strict_title_twins"]["at_chosen"]["category2_code"]), 0.705),
    "strict image cat2": (r3(cf["test_strict_title_twins"]["image_only"]["category2_code"]), 0.677),
    "strict texte cat2": (r3(cf["test_strict_title_twins"]["text_only"]["category2_code"]), 0.522),
    "strict clip+clip cat2": (r3(cc["test_strict_title_twins"]["at_chosen"]["category2_code"]), 0.675),
    "strict clip+clip <= image": (cc["test_strict_title_twins"]["at_chosen"]["category2_code"] <= cc["test_strict_title_twins"]["image_only"]["category2_code"], True),
    "rft cat1": (r3(rf["test_at_chosen"]["category1_code"]), 0.960), "rft cat2": (r3(rf["test_at_chosen"]["category2_code"]), 0.775), "rft alpha": (rf["alpha_chosen_on_train"], 0.5),
    "zscore vs raw <= 0.002": (max(abs(C[k.replace("|zscore", "|raw")]["test_at_chosen"][lab] - C[k]["test_at_chosen"][lab])
                                   for k in C if k.endswith("|zscore") and k.replace("|zscore", "|raw") in C
                                   for lab in ["category1_code", "category2_code"]) <= 0.0025 + 1e-9, True),
    "tf produits cat2": (r3(T["clip_text+fasttext"]["category2_code"]["products"]), 0.758),
    "clip produits cat2": (r3(T["clip_text"]["category2_code"]["products"]), 0.725), "ft produits cat2": (r3(T["fasttext"]["category2_code"]["products"]), 0.716),
    "tf de": (r3(T["clip_text+fasttext"]["category1_code"]["handmade_by_lang"]["de"]), 0.854),
    "tf fr": (r3(T["clip_text+fasttext"]["category1_code"]["handmade_by_lang"]["fr"]), 0.343),
    "tf en": (r3(T["clip_text+fasttext"]["category1_code"]["handmade_by_lang"]["en"]), 0.600),
    "clip fr": (r3(T["clip_text"]["category1_code"]["handmade_by_lang"]["fr"]), 0.600),
    "clip en": (round(T["clip_text"]["category1_code"]["handmade_by_lang"]["en"], 2), 0.79),
    "cas image": ({k: float(v) for k, v in img_cases.items()}, {"HANDBAGS": 0.7, "SUNGLASSES": 1.0, "WATCHES": 1.0}),
    "sac : 3 petite maroquinerie": (int(bag_img_out.results.category2_code.eq("SMALL LEATHER GOODS").sum()), 3),
    "lipstick clip": (float(text_cases.loc[("red lipstick", "clip_text"), "part attendue (top 10)"]), 0.9),
    "ohrringe clip": (float(text_cases.loc[("ohrringe aus weißgold mit diamanten", "clip_text"), "part attendue (top 10)"]), 0.7),
    "ohrringe fusion": (float(text_cases.loc[("ohrringe aus weißgold mit diamanten", "clip_text+fasttext"), "part attendue (top 10)"]), 0.8),
    "sac fr échec": ([float(text_cases.loc[("sac à main noir en cuir", m), "part attendue (top 10)"]) for m in ["clip_text", "clip_text+fasttext", "fasttext", "sbert_multilingual"]], [0.0, 0.0, 0.0, 0.3]),
    "rosa défaut sacs": (int(by_text.loc["clip_text+fasttext", ("sacs / 10", 0.7)]), 10),
    "rosa défaut roses": (int(by_text.loc["clip_text+fasttext", ("sacs « rosa » / 10", 0.7)]), 1),
    "rosa tfidf_char": (int(by_text.loc["tfidf_char", ("sacs « rosa » / 10", 0.7)]), 5),
    "sacs roses galerie": (int((ex.category2_code.isin(bags) & ex.title_clean.str.contains("rosa", na=False)).sum()), 9),
    "latence image ~19": (round(lat["image (CLIP)"] / 10) * 10 in (10, 20), True),
    "latence texte ~10": (round(lat["texte (CLIP)"]) <= 15, True),
    "latence combinée ~29": (20 <= lat["combinée (CLIP + CLIP/FastText)"] <= 40, True),
}
bad = {k: (got, want) for k, (got, want) in claims.items() if got != want}
print(f"{len(claims) - len(bad)} / {len(claims)} chiffres vérifiés")
assert not bad, bad"""),
*NEW_CELLS,
]


def main() -> None:
    write_and_execute(CELLS, OUT)


if __name__ == "__main__":
    main()
