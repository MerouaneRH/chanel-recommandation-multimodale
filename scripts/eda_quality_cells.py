"""Notebook 1, section 1.4: dataset limits (imbalance, missing data) and the
evaluation scheme they call for. Inserted by build_eda_notebook.py."""

CELLS: list[tuple[str, str]] = [
("md", """## 1.4 Limites du dataset : déséquilibre et données manquantes

Les sections précédentes décrivent les données ; celle-ci mesure deux limites qui conditionnent
toute l'évaluation des parties 2 et 3 : des classes de tailles très inégales, et des images
manquantes qui ne sont pas réparties au hasard."""),
("code", """from src.data import quality as qa
imb = qa.imbalance_table(df)
display(imb.round(3))"""),
("md", """### Déséquilibre des classes

- **Univers (`category1_code`).** Sur le catalogue, le plus grand univers (FASHION, 550) est 5,6 fois
  plus grand que le plus petit (WATCHES, 98) ; l'entropie normalisée (0,90) reste proche de 1, la
  répartition est donc raisonnable. Sur les seuls produits avec photo, le rapport passe à **19** et
  l'indice de Gini de 0,32 à 0,51 : **les images manquantes aggravent le déséquilibre.**
- **Sous-catégories (`category2_code`).** 51 classes, de 243 produits à 1 ; Gini 0,63 ; 14 classes
  de moins de 5 produits, 26 de 10 ou moins. Ces 26 classes ne regroupent que 8 % des produits :
  une moyenne sur toutes les requêtes (moyenne *micro*) les rend presque invisibles.

**Conséquence pour la mesure.** P@10 a un plafond : une requête dont la classe ne compte que 4
autres produits ne peut pas dépasser 0,4, quelle que soit la méthode (Manning et al., 2008, § 8.4).
Pour ne pas confondre « méthode faible » et « classe trop petite », les parties 2 et 3 ajoutent
(décision **D4**) :
- la **précision normalisée** : part des produits pertinents atteignables placés dans le top 10,
  soit `hits@10 / min(10, n_pertinents)` ; elle vaut P@10 quand la classe est assez grande ;
- la **R-précision** : précision dans les R premiers résultats, R = nombre de pertinents ;
- la moyenne **macro** (chaque classe pèse autant), à côté de la moyenne micro ;
- les résultats par **taille de classe** : rare (≤ 10 produits), moyenne (11 à 50), fréquente (> 50)."""),
("code", """qa.plot_class_sizes(df);"""),
("code", """mi = qa.missing_images(df)
print(f"Produits sans photo : {mi['n_missing']} ({mi['share_missing']:.1%})")
print(f"Indépendance photo / univers : chi2 = {mi['chi2']:.0f}, ddl = {mi['dof']}, p = {mi['p_value']:.1e}, "
      f"V de Cramér = {mi['cramers_v']:.2f}")
print(f"Prix médian : {mi['price_median_with']:.0f} € avec photo, {mi['price_median_without']:.0f} € sans "
      f"(Mann-Whitney p = {mi['price_mannwhitney_p']:.4f})")
print(f"Titres manquants : {mi['title_missing']}, dont sans photo : {mi['title_missing_and_no_image']}")
display(mi["by_category1"])
qa.plot_missing(df);"""),
("md", """### Données manquantes : pas « au hasard »

Rubin (1976) distingue trois mécanismes : MCAR (manquant complètement au hasard), MAR (dépend de
variables observées) et MNAR (dépend de la valeur manquante elle-même). Seul le premier permet
d'étendre sans précaution au catalogue entier un résultat mesuré sur les produits avec photo.

- **Le manque dépend de l'univers.** Le test du χ² rejette l'indépendance entre « a une photo » et
  l'univers (p < 10⁻⁹⁰) et le V de Cramér (0,55) indique une dépendance forte : 89 % des lunettes
  ont une photo, 22 % des bijoux. Le mécanisme n'est donc **pas MCAR**.
- **Le manque dépend aussi du prix** : prix médian 2 265 € sans photo contre 1 300 € avec
  (Mann-Whitney, p = 0,0025). Les produits chers (bijoux, montres) sont les moins illustrés.
- **MAR ou MNAR ?** Si le site a retiré les photos de produits retirés de la vente, le manque
  dépend d'une information absente du dataset (MNAR) ; aucun test ne peut le trancher ici. On
  retient l'hypothèse prudente : les résultats visuels valent pour la galerie avec photo, pas pour
  le catalogue.
- **Le texte manque peu, et jamais seul.** 46 titres valent `n.a.` ; ces 46 produits n'ont pas de
  photo non plus. Le texte enrichi (nom tiré de l'URL) existe pour les 1 428 produits.

**Conséquences.** (1) La galerie image n'est pas un échantillon représentatif : FASHION y pèse 53 %
contre 39 % dans le catalogue, les bijoux 5 % contre 14 %. Les scores visuels sont donc rapportés par
univers, et pas seulement en moyenne. (2) Le texte est la seule modalité qui couvre tout le
catalogue : c'est l'argument principal pour la fusion image + texte, testée dans la partie 3
(fusion avec image manquante remplacée par le texte)."""),
("md", """### Stratégie d'évaluation : validation croisée groupée (décision D5)

Un seul découpage 70 / 30 fait dépendre les chiffres d'un tirage : avec 202 requêtes image, deux
découpages différents peuvent donner des P@10 qui diffèrent de plusieurs points. Les parties 2 et 3
utilisent donc une **validation croisée en 5 plis** (Kohavi, 1995) : chaque produit sert de requête
une fois, dans son pli, et les étapes apprises (ResNet50 fine-tuné, poids de fusion) sont refaites
sur les quatre autres plis.

Pour éviter toute fuite (Kapoor et Narayanan, 2023), des produits presque identiques ne doivent
jamais se retrouver de part et d'autre : ils forment un **groupe**, qui reste dans un seul pli
(`StratifiedGroupKFold` de scikit-learn). Un groupe réunit les produits qui partagent une photo, les
quasi-doublons d'image (même forme, autre coloris) et les produits au texte enrichi identique. La
stratification se fait sur l'univers ; les sous-catégories de moins de 5 produits ne peuvent pas
être réparties sur 5 plis."""),
("code", """from src.evaluation.cv import check_folds, load_folds
info = check_folds(df, load_folds())
print({k: v for k, v in info.items() if k != "category1_share"})
display(pd.DataFrame(info["category1_share"]).style.format("{:.1%}"))"""),
("md", """1 126 groupes pour 1 428 produits : 457 produits appartiennent à un groupe de plusieurs produits
(le plus grand, 39 vêtements liés par des photos de défilé partagées). Aucun groupe ne traverse
deux plis, les plis ont la même taille (± 3 produits) et la même composition par univers à moins
d'un point près."""),
]
