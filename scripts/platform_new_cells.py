"""Notebook 4, section 4: the platform features added after notebook 3c
(SigLIP 2 photo substitutes, predicted category). Appended by build_platform_notebook.py."""

CELLS: list[tuple[str, str]] = [
("md", """## 4. Fonctions ajoutées : produits sans photo et catégorie prédite

Deux fonctions de la plateforme viennent du notebook 3c (`src/recommendation/cross_modal.py`) :

- **« Inclure les produits sans photo »** avec SigLIP 2 : chacun des 524 produits sans photo est
  représenté par son texte placé dans l'espace des images (écart de modalité corrigé, scores recalés) ;
- **« Afficher la catégorie prédite »** : les 3 classes (univers / sous-catégorie) les plus probables,
  classifieur pondéré + description des classes en mots. Pour un produit du catalogue, la prédiction
  vient du modèle entraîné sans son pli de validation croisée.

On vérifie ici que la plateforme reproduit bien les méthodes mesurées, puis on regarde des cas."""),
("code", """import json, time
from src.evaluation.prompts import class_labels
shots = json.loads(Path("artifacts/metrics/shots.json").read_text())
# 1) la catégorie prédite reproduit exactement la méthode mesurée (mêmes plis, même classifieur)
cp = rec.category_predictor
meta_img = rec.products.loc[rec.image_rows].reset_index(drop=True)
queries = ~meta_img.img_shared_photo.to_numpy()
pred = np.array(class_labels())[np.argmax(cp.out_of_fold, axis=1)]
acc_platform = float((pred[queries] == cp.y[queries]).mean())
acc_measured = shots["image"]["SigLIP 2"]["linear + zero-shot"]["accuracy"]
print(f"exactitude de la plateforme (hors pli) : {acc_platform:.3f} · mesurée dans le notebook 3c : {acc_measured:.3f}")"""),
("code", """# 2) produits sans photo : 5 requêtes du catalogue par univers, avec et sans l'option
rows_by_cat = {c: g.index[:5].tolist() for c, g in rec.examples.groupby("category1_code")}
stats = []
for cat, rows in rows_by_cat.items():
    for r in rows:
        img = load_rgb(rec.products.image_path[r])
        for opt in (False, True):
            res = rec.search_image(img, k=10, method="siglip2_image", exclude_rows=[r], include_no_image=opt).results
            stats.append({"univers": cat, "option": opt, "sans photo dans le top 10": res.image_path.isna().mean(),
                          "même univers": res.category1_code.eq(cat).mean(),
                          "même sous-catégorie": res.category2_code.eq(rec.products.category2_code[r]).mean()})
stats = pd.DataFrame(stats)
cover = stats.groupby(["univers", "option"]).mean(numeric_only=True).unstack("option").round(2)
display(cover)
display(stats.groupby("option").mean(numeric_only=True).round(3))"""),
("md", """### Cas — une montre J12 en céramique blanche"""),
("code", """watch = int(rec.examples[rec.examples.category1_code.eq("WATCHES")].index[0])
img = load_rgb(rec.products.image_path[watch])
print("requête :", rec.products.url_name[watch], "·", rec.products.title_clean[watch])
print("catégorie prédite (hors pli) :", rec.predict_category(img, row=watch))
res_watch = rec.search_image(img, k=10, method="siglip2_image", exclude_rows=[watch], include_no_image=True).results
display(res_watch.assign(photo=res_watch.image_path.notna())[["rank", "category2_code", "url_name", "photo", "score"]])"""),
("code", """# 3) temps de réponse des nouvelles fonctions (moyenne sur 10 appels, modèles déjà chargés)
img = load_rgb(rec.products.image_path[int(rec.examples.index[0])])
def timed(fn, n=10):
    fn()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return 1000 * (time.perf_counter() - t0) / n
lat_new = {"image SigLIP 2": timed(lambda: rec.search_image(img, method="siglip2_image")),
           "image SigLIP 2 + sans photo": timed(lambda: rec.search_image(img, method="siglip2_image", include_no_image=True)),
           "catégorie prédite (photo chargée)": timed(lambda: rec.predict_category(img))}
display(pd.Series(lat_new, name="ms").round(0).to_frame())"""),
("md", """**Lecture** (35 requêtes, 5 par univers : un ordre de grandeur, pas une mesure fine ; la mesure
sans fuite est celle du notebook 3c).

- **La plateforme applique exactement la méthode mesurée** : l'exactitude de la catégorie prédite,
  calculée ici hors pli sur les produits du catalogue, est identique à celle du notebook 3c.
- **Avec l'option, les produits sans photo occupent environ la moitié des top 10** (51 %), un peu plus
  que leur part du catalogue (37 %) : le recalage les favorise légèrement.
- **La pertinence progresse en moyenne** (même sous-catégorie 0,606 → 0,654 ; même univers 0,900 →
  0,923), surtout pour les parfums et le maquillage, dont beaucoup de produits n'ont pas de photo.
- **Mais elle baisse pour les lunettes et les soins** : le substitut repose sur le texte, et les soins
  partagent leurs sous-catégories avec le maquillage (FACE, LIPS). C'est pourquoi l'option reste
  décochée par défaut : elle sert quand on cherche dans tout le catalogue, au prix d'un peu de précision
  dans les univers bien photographiés.
- **Le coût est négligeable** : environ 1 ms de plus par requête une fois les modèles chargés."""),
("code", """# Vérification : la plateforme reproduit la mesure du notebook 3c
new_claims = {
    "exactitude plateforme = mesure 3c": (round(acc_platform, 3), round(acc_measured, 3)),
    "bijoux : produits sans photo dans le top 10 avec l'option": (cover.loc["JEWELRY", ("sans photo dans le top 10", True)] > 0, True),
    "sans l'option : aucun produit sans photo": (float(stats[~stats.option]["sans photo dans le top 10"].max()), 0.0),
    "montre : bonne catégorie en tête, produits sans photo dans le top 10": (
        (rec.predict_category(load_rgb(rec.products.image_path[watch]), row=watch)[0][0], bool(res_watch.image_path.isna().any())),
        ("WATCHES/WATCHES", True)),
    "part sans photo avec l'option / catalogue": ((round(float(stats[stats.option]["sans photo dans le top 10"].mean()), 2),
                                                   round(float((~rec.products.has_image).mean()), 2)), (0.51, 0.37)),
    "même sous-cat. sans / avec": (tuple(round(float(stats[stats.option == o]["même sous-catégorie"].mean()), 3) for o in (False, True)),
                                   (0.606, 0.654)),
    "même univers sans / avec": (tuple(round(float(stats[stats.option == o]["même univers"].mean()), 3) for o in (False, True)),
                                 (0.900, 0.923)),
    "baisse lunettes (sous-cat.) et soins (univers)": ((cover.loc["EYEWEAR", ("même sous-catégorie", True)] < cover.loc["EYEWEAR", ("même sous-catégorie", False)],
                                                       cover.loc["SKINCARE", ("même univers", True)] < cover.loc["SKINCARE", ("même univers", False)]), (True, True)),
    "hausse parfums et maquillage (sous-cat.)": ((cover.loc["FRAGRANCE", ("même sous-catégorie", True)] > cover.loc["FRAGRANCE", ("même sous-catégorie", False)],
                                                 cover.loc["MAKEUP", ("même sous-catégorie", True)] > cover.loc["MAKEUP", ("même sous-catégorie", False)]), (True, True)),
    "surcoût de l'option < 5 ms": (lat_new["image SigLIP 2 + sans photo"] - lat_new["image SigLIP 2"] < 5, True),
}
bad = {k: (got, want) for k, (got, want) in new_claims.items() if got != want}
print(f"{len(new_claims) - len(bad)} / {len(new_claims)} vérifications")
assert not bad, bad"""),
]
