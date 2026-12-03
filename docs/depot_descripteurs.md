# Exploration, descripteurs visuels et textuels, fusion multimodale : produits Chanel

Projet M2 Big Data (Y. Ouzar, Université Paris 8), parties 1 à 3 : analyse exploratoire, puis
extraction et comparaison de descripteurs visuels et textuels, et mesure de ce qu'apporte leur
fusion. Jeu de données :
[`DBQ/Chanel.Product.prices.Germany`](https://huggingface.co/datasets/DBQ/Chanel.Product.prices.Germany),
1 428 produits du site Chanel Allemagne (relevé du 2023-11-17), dont 904 ont encore une image.

Ce dépôt contient le code, les quatre notebooks exécutés, les métriques et les figures. Les images,
les embeddings et les modèles ne sont pas inclus : les commandes de la section « Reproduire » les
reconstruisent. Chaque chiffre cité dans une synthèse de notebook est vérifié automatiquement contre
les fichiers de métriques par la dernière cellule du notebook.

## Ce qui change dans cette version

Réponse point par point aux retours sur la première version :

| Retour | Ce qui a été fait | Où |
|---|---|---|
| Validation croisée K-Fold plutôt qu'un split fixe, sans fuite | Validation croisée en 5 plis, stratifiée sur l'univers et **groupée** : les produits qui partagent une photo, les quasi-doublons d'image et les textes identiques restent dans le même pli (1 126 groupes, aucun coupé). Le ResNet50 est ré-entraîné 5 fois ; les poids de fusion sont choisis hors du pli évalué. | `src/evaluation/cv.py`, notebooks 1 (§ 1.4), 2, 3, 3 bis |
| Limites du dataset : déséquilibre, données manquantes | Indicateurs de déséquilibre (rapport, entropie, Gini, classes plafonnées) ; test du χ² et V de Cramér entre image manquante et univers, test de Mann-Whitney sur le prix ; lecture MCAR / MAR / MNAR (Rubin, 1976). | `src/data/quality.py`, notebook 1 § 1.4 |
| Performances sur les produits sous-représentés | Précision normalisée et R-précision (sans plafond pour les petites classes), moyennes macro, résultats par taille de classe et par univers. | notebooks 2 et 3, sections « Classes sous-représentées » |
| Fusion multimodale à mieux démontrer | Ablation en validation croisée : image seule, texte seul, fusion précoce, tardive (z-score), par rang (RRF), vecteur unique appris ; 5 paires de descripteurs ; intervalles de confiance appariés ; complémentarité ; gain par taille de classe ; fusion avec image manquante. | `src/evaluation/cv_fusion.py`, notebook 3 bis |
| Interprétation et justification des choix | Chaque notebook se termine par une synthèse : justification des choix, lecture des résultats, limites, choix pour la suite. | fin des notebooks 1 à 3 bis |

Deux corrections au passage : la part des bijoux avec photo est de 22 % (et non 20 %), et le split
unique surestimait le gain du fine-tuning (voir plus bas).

## Contenu

```
notebooks/01_eda.ipynb                 partie 1 : exploration, limites du dataset, schéma d'évaluation
notebooks/02_visual_descriptors.ipynb  partie 2 : 12 descripteurs visuels, validation croisée
notebooks/03_text_descriptors.ipynb    partie 3 : 10 méthodes texte, validation croisée
notebooks/03b_fusion_multimodale.ipynb partie 3 bis : ce qu'apporte la fusion image + texte
src/data/                     téléchargement, nettoyage, images, graphiques, qualité (quality.py)
src/vision/                   descripteurs classiques, deep, fine-tuning (par pli : --cv), extraction
src/nlp/                      encodeurs texte et extraction
src/modern/                   modèles récents (2025-2026) : SigLIP 2, DINOv2, Qwen3-Embedding, Qwen3-VL
src/evaluation/               plis (cv.py), métriques (retrieval.py), benchmarks, fusion (cv_fusion.py)
scripts/                      génération et exécution des notebooks
artifacts/metrics/            résultats (cv.json, cv_fusion.json ; visual.json, text.json, models.json
                              pour la première analyse sur split unique)
data/queries/text_queries.csv 28 requêtes libres écrites à la main (allemand, français, anglais)
reports/figures/              figures des notebooks
docs/references.md            références vérifiées
tests/                        tests pytest
```

## Démarche

### Partie 1 : exploration et limites du dataset

Inventaire des colonnes, prix, catégories, titres, disponibilité et qualité des images, photos
partagées et quasi-doublons, cohérence image / titre / URL / catégorie, puis mesure des deux limites
qui conditionnent l'évaluation : le déséquilibre des classes et les images manquantes. Cinq
décisions en découlent :

- **D1** : évaluer avec les deux niveaux de catégorie, univers (7 classes) et sous-catégorie (51) ;
- **D2** : comparer le titre seul et un texte enrichi du nom du produit tiré de l'URL ;
- **D3** : calculer les descripteurs visuels sur les 904 produits qui ont une image ;
- **D4** : mesures adaptées au déséquilibre (précision normalisée, R-précision, macro, taille de classe) ;
- **D5** : validation croisée groupée en 5 plis.

### Protocole d'évaluation (parties 2, 3 et 3 bis)

- **Tâche.** Recommandation produit → produit : un produit du catalogue sert de requête, les 10
  produits les plus proches (cosinus entre vecteurs normalisés L2) sont comparés à la requête.
- **Pertinence.** Aucune annotation humaine n'existe. Un résultat est pertinent s'il a le même
  univers, la même sous-catégorie ou, plus finement, la même ligne de produit (deux premiers mots du
  nom, par exemple « coco crush »). C'est une approximation.
- **Validation croisée groupée.** Chaque produit sert de requête une fois, dans son pli ; la galerie
  reste le catalogue. Les étapes apprises (fine-tuning, poids de fusion) sont refaites sur les autres
  plis. Les groupes empêchent un quasi-doublon d'être d'un côté et de l'autre (Kapoor et Narayanan,
  2023), et la stratification garde la même composition par univers dans chaque pli (Kohavi, 1995).
- **Exclusions.** Une requête ne retrouve ni elle-même, ni un produit qui partage sa photo, ni un
  produit au texte identique : sinon toutes les méthodes gagneraient de la même façon.
- **Mesures.** P@10 (la plateforme montre 10 résultats) et mAP@10 ; précision normalisée
  `hits@10 / min(10, n_pertinents)` et R-précision, qui retirent le plafond de P@10 pour les classes
  de moins de 11 produits (Manning et al., 2008, § 8.4) ; moyennes micro (par requête) et macro (par
  classe, He et Garcia, 2009) ; résultats par taille de classe (rare ≤ 10, moyenne 11 à 50,
  fréquente > 50) ; écart-type entre plis ; intervalles de confiance à 95 % par bootstrap apparié
  qui ré-échantillonne des groupes entiers de quasi-doublons (Sakai, 2006 ; Smucker et al., 2007).

### Partie 2 : descripteurs visuels

| Famille | Méthode | Ce qu'elle capte |
|---|---|---|
| classique, couleur | histogramme HSV 8×4×4 des pixels du produit, fond blanc exclu | palette |
| classique, texture | LBP uniformes sur l'image entière ou sur le produit seul ; banc de Gabor | micro-textures, textures orientées |
| classique, forme | HOG | silhouette, contours |
| deep, supervisé ImageNet | ResNet50, EfficientNet-B0 | objets, formes, matières |
| deep, contrastif image-texte | CLIP ViT-B/32 (2021), SigLIP 2 (2025) | concepts visuels alignés sur le texte |
| deep, auto-supervisé | DINOv2 | similarité visuelle fine, sans texte |
| deep, multimodal | Qwen3-VL-Embedding (2026), vecteur image | espace commun texte, image, image + texte |
| deep, fine-tuning | ResNet50 ré-entraîné (layer4 + tête) sur les sous-catégories, un modèle par pli | catégories Chanel |

### Partie 3 : descripteurs textuels

| Famille | Méthode |
|---|---|
| classique, sparse | sac de mots, TF-IDF mots + bigrammes, TF-IDF n-grammes de caractères 3 à 5 |
| avancée, word embedding | FastText skip-gram entraîné sur le corpus |
| avancée, Transformer | SBERT multilingue, BERT multilingue moyenné, CLIP texte |
| avancée, récents | Qwen3-Embedding-0.6B, SigLIP 2 texte, Qwen3-VL-Embedding texte |

Chaque méthode sur le titre seul et sur le texte enrichi ; requêtes produit → produit, requêtes
libres en trois langues, requêtes tronquées à deux mots ; variante inductive des modèles ajustés sur
le corpus (ré-ajustés sans le pli interrogé).

### Partie 3 bis : fusion image + texte

Pour 5 paires (image, texte) : image seule, texte seul, somme brute pondérée des cosinus (identique à
la fusion précoce par concaténation de vecteurs normalisés), somme pondérée de scores standardisés
(fusion tardive, CombSUM ; Fox et Shaw, 1994), fusion par rang RRF (Cormack et al., 2009), et le
vecteur unique photo + nom de Qwen3-VL. Le poids α est choisi sur les autres plis.

## Résultats et analyse

### Limites du dataset (partie 1)

- **Déséquilibre.** Sous-catégories : de 243 produits à 1, indice de Gini 0,63, 26 classes de 10
  produits ou moins (8 % des produits). Univers : rapport plus grand / plus petit de 5,6 sur le
  catalogue, mais de **19** sur les produits avec photo : les images manquantes aggravent le
  déséquilibre.
- **Images manquantes, pas au hasard.** 524 produits (37 %) n'ont pas de photo. Le manque dépend de
  l'univers (χ², p < 10⁻⁹⁰ ; V de Cramér 0,55) : 89 % des lunettes ont une photo, 22 % des bijoux. Il
  dépend aussi du prix (médiane 2 265 € sans photo contre 1 300 € avec ; Mann-Whitney p = 0,0025).
  Le mécanisme n'est donc pas MCAR : un score mesuré sur la galerie image, où FASHION pèse 53 %
  contre 39 % dans le catalogue, ne vaut pas pour tout le catalogue.
- **Texte presque complet.** 46 titres manquent, pour des produits qui n'ont pas de photo non plus ;
  le texte enrichi existe pour les 1 428 produits. C'est l'argument principal pour la fusion.
- **Doublons.** 174 vêtements partagent une photo de défilé, 100 images sont des quasi-doublons
  (même forme, autre coloris), 562 titres en répètent un autre : d'où les groupes de la validation
  croisée et les exclusions.

### Descripteurs visuels (validation croisée, 706 requêtes, galerie de 904 images)

| Méthode | P@10 univers | P@10 sous-cat. (± écart-type plis) | Précision normalisée | P@10 macro | Classes rares, normalisée |
|---|---|---|---|---|---|
| SigLIP 2 | 0,952 | 0,708 ± 0,035 | 0,740 | 0,397 | 0,463 |
| Qwen3-VL (image) | 0,924 | 0,702 ± 0,033 | 0,735 | 0,395 | 0,485 |
| ResNet50 fine-tuné (5 modèles) | 0,906 | 0,694 ± 0,030 | 0,721 | 0,366 | 0,379 |
| CLIP ViT-B/32 | 0,914 | 0,667 ± 0,028 | 0,694 | 0,352 | 0,403 |
| DINOv2 | 0,882 | 0,650 ± 0,038 | 0,681 | 0,363 | 0,469 |
| ResNet50 | 0,874 | 0,637 ± 0,028 | 0,661 | 0,330 | 0,344 |
| EfficientNet-B0 | 0,887 | 0,629 ± 0,031 | 0,654 | 0,327 | 0,348 |
| LBP | 0,762 | 0,466 ± 0,036 | 0,483 | 0,223 | 0,222 |
| HOG | 0,845 | 0,461 ± 0,036 | 0,481 | 0,237 | 0,255 |
| Histogramme HSV | 0,618 | 0,424 ± 0,042 | 0,433 | 0,171 | 0,109 |
| Gabor | 0,671 | 0,395 ± 0,032 | 0,409 | 0,188 | 0,178 |
| LBP produit seul | 0,688 | 0,386 ± 0,034 | 0,396 | 0,185 | 0,127 |

- **Deep ≫ classique, et l'écart grandit avec la finesse de la tâche** : en univers, HOG n'est qu'à
  0,11 du meilleur modèle (la silhouette suffit à reconnaître lunettes, montres, flacons) ; en
  sous-catégorie l'écart passe à 0,25 : couleur, texture et contours ne distinguent pas deux sacs
  noirs de lignes différentes.
- **Le meilleur descripteur n'est pas le plus spécialisé** : SigLIP 2, jamais adapté à Chanel, bat le
  ResNet50 fine-tuné partout, y compris sur les classes rares.
- **Le fine-tuning profite surtout aux classes fréquentes** : par rapport au même réseau non
  entraîné, +0,053 de P@10 sur les classes fréquentes, mais +0,034 seulement de précision normalisée
  sur les rares, car les classes de moins de 8 images d'entraînement sont fusionnées en
  `OTHER_<univers>`.
- **SKINCARE et JEWELRY sont les univers les plus difficiles** (P@10 sous-catégorie de 0,22 et 0,57
  au mieux) : flacons de soin semblables, FACE et LIPS présents aussi en MAKEUP, bijoux petits dans
  l'image et rarement photographiés.

### Descripteurs textuels (validation croisée, texte enrichi, 1 382 requêtes, galerie de 1 428)

| Méthode | P@10 univers | P@10 sous-cat. (± écart-type plis) | Précision normalisée | P@10 macro | Classes rares, normalisée |
|---|---|---|---|---|---|
| Qwen3-VL (texte) | 0,980 | 0,767 ± 0,014 | 0,785 | 0,415 | 0,381 |
| SigLIP 2 (texte) | 0,978 | 0,751 ± 0,024 | 0,768 | 0,392 | 0,338 |
| Qwen3-Embedding | 0,963 | 0,709 ± 0,017 | 0,726 | 0,367 | 0,330 |
| CLIP texte | 0,931 | 0,702 ± 0,023 | 0,714 | 0,348 | 0,257 |
| TF-IDF caractères | 0,959 | 0,696 ± 0,009 | 0,713 | 0,363 | 0,331 |
| TF-IDF mots | 0,957 | 0,694 ± 0,006 | 0,711 | 0,358 | 0,333 |
| FastText | 0,973 | 0,690 ± 0,020 | 0,706 | 0,349 | 0,287 |
| Sac de mots | 0,955 | 0,684 ± 0,009 | 0,701 | 0,347 | 0,310 |
| BERT multilingue | 0,938 | 0,679 ± 0,008 | 0,696 | 0,341 | 0,306 |
| SBERT multilingue | 0,923 | 0,662 ± 0,004 | 0,676 | 0,329 | 0,255 |

- **L'information compte plus que la méthode** : sur le titre seul, la P@10 macro en sous-catégorie
  va de 0,21 à 0,25 ; avec le nom du produit, de 0,33 à 0,41.
- **Entre CLIP texte, TF-IDF et FastText, pas de vainqueur** : écarts de 0,012 au plus, sous la
  variation d'un pli à l'autre. Les encodeurs récents se détachent (Qwen3-VL texte 0,767).
- **FastText structure le mieux l'univers entier** (R-précision 0,814, contre 0,52 à 0,70).
- **Sur les classes rares, les mots exacts comptent** : TF-IDF caractères (0,331) y dépasse FastText
  (0,287) et CLIP texte (0,257).
- **Requêtes libres (28, première analyse et vague 3)** : Qwen3-VL texte 0,932 en univers contre 0,729
  pour CLIP texte, et 0,93 contre 0,60 en français.
- **Ajustement sur le catalogue entier** : sans effet pour BoW et TF-IDF (0,004 au plus), léger
  avantage pour FastText (0,014 en sous-catégorie).

### Fusion image + texte (validation croisée, P@10 sous-catégorie)

| Paire | Image seule | Texte seul | Fusion z-score | Gain sur la meilleure seule [IC 95 %, bootstrap par groupes] | α par pli |
|---|---|---|---|---|---|
| HOG + TF-IDF caractères | 0,457 | 0,703 | 0,716 | +0,013 [0,004 ; 0,022] | 0,5 |
| CLIP image + CLIP texte | 0,663 | 0,677 | 0,754 | +0,077 [0,062 ; 0,093] | 0,5 à 0,6 |
| ResNet50 fine-tuné + FastText | 0,690 | 0,687 | 0,755 | +0,065 [0,044 ; 0,088] | 0,2 |
| SigLIP 2 + FastText | 0,704 | 0,687 | 0,737 | +0,033 [0,018 ; 0,049] | 0,4 |
| SigLIP 2 + Qwen3-VL texte | 0,704 | 0,770 | 0,789 | +0,019 [0,012 ; 0,026] | 0,3 à 0,5 |

- **Gain significatif pour toutes les paires.** Le meilleur système fusionne SigLIP 2 et Qwen3-VL
  texte (0,789).
- **Le gain dépend de la complémentarité.** Pour CLIP, l'image gagne sur 29 % des requêtes et le
  texte sur 36 % : la fusion comble 93 % de l'écart à l'oracle (qui choisirait la meilleure modalité
  requête par requête). Quand le texte domine (HOG + TF-IDF), il reste peu à gagner.
- **La fusion aide d'abord les classes sous-représentées** : pour CLIP, +0,114 sur les classes
  moyennes et +0,066 sur les rares, contre +0,033 sur les fréquentes.
- **Le poids compte plus que la manière de combiner** : fusion précoce et tardive sont à 0,003 près
  une fois α réglé ; RRF, sans poids, perd 0,049 quand une modalité est faible (HOG).
- **Le vecteur unique de Qwen3-VL fait moins bien que son propre texte** (0,747 contre 0,770) : il
  dilue le nom du produit, l'information la plus précise.
- **Données manquantes** : sur le catalogue entier, la fusion qui remplace le score image manquant par
  le score texte (recalé sur la même échelle) atteint une R-précision de 0,657, contre 0,504 pour
  l'image seule (qui ne peut pas recommander les 524 produits sans photo) et 0,631 pour le texte
  seul ; bijoux 0,33 → 0,53 et montres 0,25 → 0,77. Sur la seule galerie avec photo, elle classe aussi
  mieux que chaque modalité (0,691 contre 0,657 et 0,593) : le gain n'est pas qu'une question de
  couverture.
- **En ligne de produit, la fusion n'aide pas toujours** : réglée sur la catégorie, elle fait moins
  bien que le texte seul pour la meilleure paire (−0,016).

### Ce que la validation croisée a changé

- **Les écarts fins ne tiennent pas sur un seul découpage** : d'un pli à l'autre, la P@10
  sous-catégorie d'une même méthode varie de 0,07 à 0,12. Le split unique classait CLIP texte, FastText
  et TF-IDF sur des écarts qui disparaissent en validation croisée.
- **Le split unique surestimait le fine-tuning** : 0,738 annoncé, 0,694 en validation croisée
  groupée ; exactitude de classification 0,88 sur le split, 0,81 à 0,85 par pli. Une partie de
  l'ancien gain venait de quasi-doublons placés des deux côtés d'un découpage aléatoire.
- **Le classement des familles, lui, est stable** : deep ≫ classique, texte enrichi ≫ titre seul.

## Justification des principaux choix

- **Descripteurs** : les trois familles classiques demandées, puis une famille deep par manière
  d'apprendre (supervisé, contrastif image-texte, auto-supervisé, fine-tuning), pour savoir quel
  type d'apprentissage convient à des photos de catalogue.
- **Prétraitement** : image centrée sur un carré blanc (pas de déformation, fond cohérent avec les
  photos produit) ; histogramme HSV sur les seuls pixels du produit (46 % de l'image est du fond en
  moyenne) ; HSV pour séparer teinte et luminosité.
- **Cosinus sur vecteurs normalisés** : indépendant de la norme, identique pour tous les
  descripteurs, et rapide.
- **Fine-tuning partiel** (layer4 + tête, BatchNorm figée) : environ 720 images d'entraînement par
  pli ne suffisent pas pour ré-entraîner 25 millions de paramètres.
- **Texte enrichi** : le titre décrit la matière, le nom dit ce qu'est le produit.
- **n-grammes de caractères et FastText** : les mots composés allemands (« kalbsleder »).
- **Corpus dédoublonné** pour l'ajustement, **textes identiques exclus** des résultats.
- **Mesures** : P@10 pour l'usage, précision normalisée et macro pour le déséquilibre, validation
  croisée groupée pour la robustesse et l'absence de fuite, intervalles de confiance pour décider si
  un écart est réel.

## Limites

- **Pertinence approchée** par la catégorie ou la ligne de produit, sans jugement humain ; 28
  requêtes libres seulement.
- **Galerie image non représentative** du catalogue (manque non aléatoire) ; les scores image valent
  pour les 904 produits avec photo.
- **Classes rares** : 90 requêtes image et 114 requêtes texte pour 21 et 26 classes ; les moyennes
  par classe y restent bruitées.
- **Taxonomie bruitée** : FACE et LIPS existent en MAKEUP et en SKINCARE.
- **Fusion** : α réglé sur la catégorie ; le remplacement d'un score image manquant par le score
  texte recalé est volontairement simple ; l'oracle est une borne haute optimiste (choisie après coup).
- Les chiffres de la vague 3 sur split unique (`models.json`, requêtes libres) viennent du benchmark
  complet du projet (`models_benchmark.py`), qui évalue aussi la plateforme et n'est pas inclus ici.

## Reproduire

Python 3.12 ; testé sur macOS (Apple M1 Pro, accélération MPS). Sans GPU, tout fonctionne sur CPU,
plus lentement.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data.download          # dataset + images (data/raw/)
python -m src.data.preprocess        # data/processed/products.parquet
python -m src.evaluation.split       # split train/test (première analyse)
python -m src.evaluation.cv          # 5 plis groupés (data/processed/folds.csv)
python -m src.vision.extract         # descripteurs visuels
python -m src.vision.finetune        # ResNet50 fine-tuné, split unique (≈ 2 min sur MPS)
python -m src.vision.finetune --cv   # un ResNet50 par pli (≈ 10 min sur MPS)
python -m src.nlp.extract            # descripteurs textuels
python -m src.modern.extract         # modèles récents (≈ 13 min sur MPS, hors téléchargement)
python -m src.evaluation.visual_benchmark    # première analyse : visual.json
python -m src.evaluation.text_benchmark      # première analyse : text.json
python -m src.evaluation.cv_benchmark        # validation croisée : cv.json
python -m src.evaluation.cv_fusion           # fusion : cv_fusion.json

python scripts/build_eda_notebook.py         # régénère et exécute chaque notebook
python scripts/build_visual_notebook.py
python scripts/build_text_notebook.py
python scripts/build_fusion_notebook.py
pytest
```

## Références

Les 20 références (méthodologie et modèles), vérifiées sur leur source, sont dans
[`docs/references.md`](docs/references.md). Principales : Kohavi (1995) et Kapoor et Narayanan
(2023) pour la validation croisée sans fuite ; Manning et al. (2008) et He et Garcia (2009) pour les
mesures sous déséquilibre ; Rubin (1976) pour les données manquantes ; Snoek et al. (2005), Fox et
Shaw (1994) et Cormack et al. (2009) pour la fusion ; Sakai (2006) et Smucker et al. (2007) pour les
tests appariés.
