# Système multimodal de recommandation de produits Chanel

Projet M2 Big Data (Y. Ouzar, Université Paris 8). Jeu de données :
[`DBQ/Chanel.Product.prices.Germany`](https://huggingface.co/datasets/DBQ/Chanel.Product.prices.Germany),
1 428 produits du site Chanel Allemagne (relevé du 2023-11-17).

Le projet explore les données, compare des descripteurs visuels et textuels, puis les assemble dans
une plateforme Streamlit qui recommande 10 produits à partir d'une image, d'un texte, ou des deux.
Chaque choix technique s'appuie sur une comparaison chiffrée.

## Démarrage rapide : lancer le prototype

Le prototype est l'application Streamlit `app/app.py`. Elle a besoin des images et des vecteurs
pré-calculés, trop lourds pour git : ils sont fournis à part avec le rendu, dans
`donnees_et_vecteurs.zip`.

```bash
git clone https://github.com/MerouaneRH/chanel-recommandation-multimodale.git
cd chanel-recommandation-multimodale
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
unzip /chemin/vers/donnees_et_vecteurs.zip      # crée data/ et artifacts/ à la racine du dépôt
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur. Au premier lancement, les modèles SigLIP 2 et Qwen3-VL
sont téléchargés depuis Hugging Face (quelques Go) ; la première requête prend ensuite 10 à 30 s,
les suivantes moins de 0,1 s.

Sans ce paquet, toutes les données se reconstruisent avec les commandes de la section
« Reproduire les résultats » (plusieurs heures).

## Résultats finaux

Validation croisée à 5 plis groupés (aucun quasi-doublon des deux côtés). Mesure : P@10
sous-catégorie, la part des 10 résultats qui appartiennent à la même sous-catégorie que la
requête. Chiffres tirés de `artifacts/metrics/cv.json`, `cv_fusion.json`, `shots.json` et
`proxies.json`.

| Question | Modèle retenu | Score | Pourquoi |
|---|---|---|---|
| Image | SigLIP 2 | 0,708 (univers 0,952) | le meilleur sans entraînement ; la version fine-tunée (0,713) reste dans la variation entre plis (± 0,036) |
| Texte | Qwen3-VL-Embedding | 0,767 (univers 0,980) | le meilleur, et multilingue : bon univers pour 93 % des requêtes en français, contre 60 % pour CLIP |
| Image + texte | fusion tardive SigLIP 2 + Qwen3-VL | 0,789 | au-dessus du texte seul (0,770), gain significatif (IC 95 % [+0,012 ; +0,026]) |
| Produits sans photo (37 %) | substitut texte dans l'espace image | 72 % de l'écart comblé | les 524 produits sans photo restent trouvables, sans image inventée |
| Classes rares (≤ 10 produits) | zero-shot (classe décrite en mots) | 0,61 contre 0,34 | catégorie prédite dans l'application : 85,7 % d'exactitude |

## Historique des vagues de travail

Les lignes ci-dessous retracent chaque étape dans l'ordre. Les premières utilisaient un split
train/test unique ; la validation croisée groupée (ligne 7) a ensuite corrigé certains chiffres,
par exemple le ResNet50 fine-tuné passe de 0,738 à 0,694 sans fuite. Les chiffres de référence sont
ceux de la section « Résultats finaux ».

| Partie | Résultat | Détail |
|---|---|---|
| 1. Exploration | 904 produits sur 1 428 (63 %) ont encore une image ; 174 vêtements partagent une photo de défilé | `notebooks/01_eda.ipynb` |
| 2. Image | 9 descripteurs ; ResNet50 fine-tuné en tête (P@10 0,922 univers, 0,738 sous-catégorie), CLIP juste derrière ; HOG meilleur classique | `notebooks/02_visual_descriptors.ipynb` |
| 3. Texte | 7 méthodes × 2 textes ; le nom tiré de l'URL améliore toutes les méthodes ; FastText meilleur produit → produit en univers, CLIP texte sur les requêtes libres multilingues | `notebooks/03_text_descriptors.ipynb` |
| 4. Plateforme | recherche combinée CLIP image + (CLIP texte + FastText), α = 0,7 choisi sur train : P@10 0,951 univers, au-dessus de l'image seule (0,915) et du texte seul (0,937) | `notebooks/04_platform_validation.ipynb` |
| 5. Améliorations | fusion par rang de 4 encodeurs texte + reclassement par couleur et matière : meilleure recherche par texte et recherche combinée nettement meilleure quand on demande une couleur ; produits sans photo accessibles en option | `artifacts/metrics/improvements.json`, rapport § 6 |
| 6. Modèles récents | SigLIP 2 en recherche par image (P@10 univers 0,945 contre 0,916 pour CLIP, gain significatif par bootstrap) ; Qwen3-VL-Embedding en texte (score 0,753 contre 0,670 ; requêtes libres en français 0,93) et en combiné, photo + texte dans un seul vecteur (couleur demandée en français 0,50 contre 0,39) | `artifacts/metrics/models.json`, rapport § 7 |
| 7. Validation croisée | 5 plis groupés (aucun quasi-doublon des deux côtés), mesures adaptées au déséquilibre (précision normalisée, macro, classes rares), analyse des images manquantes (non aléatoires : χ², V de Cramér 0,55) ; la fusion image + texte gagne en sous-catégorie pour les 5 paires testées (jusqu'à +0,077, IC 95 % hors de 0), surtout sur les classes rares, et rend accessibles les 524 produits sans photo | `artifacts/metrics/cv.json`, `cv_fusion.json`, notebook `03b_fusion_multimodale.ipynb` |
| 8. Zero / few-shot, CLIP fine-tuné | Décrire une classe en mots (zero-shot, aucun exemple) reconnaît mieux les classes rares qu'un classifieur entraîné sur toutes les photos (0,66 contre 0,34 avec SigLIP 2 fine-tuné) ; classifieur + zero-shot : meilleure exactitude (0,857). SigLIP 2 fine-tuné sur les paires photo-texte : meilleur zero-shot, pas de gain en recherche photo → photo. Substitut texte corrigé de l'écart de modalité : 72 % de la valeur d'une vraie photo, les produits sans photo entrent dans la recherche par image. Fusion à porte et autoencodeur (cours) : pas de gain sur la fusion tardive | `shots.json`, `proxies.json`, `learned_fusion.json`, notebooks `03b`, `03c` |

Le rapport de synthèse (PDF) est rendu séparément.

Le cahier des charges, avec la référence de page de chaque exigence, est dans
[`docs/cahier_des_charges.md`](docs/cahier_des_charges.md).

## Installation

Python 3.12 ; testé sur macOS (Apple M1 Pro, accélération MPS). Sans GPU, tout fonctionne sur CPU,
plus lentement.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name chanel-idm --display-name "Python (chanel-idm)"
```

Environ 2 Go de modèles pré-entraînés sont téléchargés depuis Hugging Face et torchvision au
premier lancement ; les modèles de la vague 3 (`src/modern/`) en ajoutent plusieurs Go.

## Reproduire les résultats

Les étapes s'enchaînent dans cet ordre ; chacune met ses sorties en cache et ne recalcule que si
ses entrées changent.

```bash
python -m src.data.download              # dataset + cache des images (data/raw/)
python -m src.data.preprocess            # data/processed/products.parquet
python -m src.evaluation.split           # split train/test stratifié
python -m src.vision.extract             # descripteurs visuels (artifacts/vision/)
python -m src.vision.finetune            # ResNet50 fine-tuné (≈ 2 min sur MPS)
python -m src.nlp.extract                # descripteurs textuels (artifacts/nlp/)
python -m src.evaluation.visual_benchmark
python -m src.evaluation.text_benchmark
python -m src.evaluation.fusion_benchmark
python -m src.nlp.extract --methods mclip_text   # vague d'amélioration
python -m src.evaluation.improvements_benchmark
python -m src.modern.extract             # vague 3 : SigLIP 2, DINOv2, Qwen3 (≈ 13 min sur MPS, hors téléchargement)
python -m src.evaluation.models_benchmark
python -m src.evaluation.cv              # 5 plis groupés, sans fuite entre quasi-doublons
python -m src.vision.finetune --cv       # un ResNet50 fine-tuné par pli (≈ 10 min sur MPS)
python -m src.evaluation.cv_benchmark    # validation croisée des descripteurs : cv.json
python -m src.evaluation.cv_fusion       # ablation de la fusion image + texte : cv_fusion.json
python -m src.modern.finetune_siglip     # SigLIP 2 fine-tuné sur les paires photo-texte, un modèle par pli (≈ 12 min)
python -m src.evaluation.shots           # zero-shot, one-shot, few-shot : shots.json
python -m src.evaluation.proxies         # substituts texte pour les produits sans photo : proxies.json
python -m src.evaluation.learned_fusion  # fusion à porte et autoencodeur multimodal : learned_fusion.json
```

Les notebooks sont générés et exécutés par des scripts, ce qui les rend relisibles dans git :

```bash
python scripts/build_eda_notebook.py
python scripts/build_visual_notebook.py
python scripts/build_text_notebook.py
python scripts/build_fusion_notebook.py
python scripts/build_shots_notebook.py
python scripts/build_platform_notebook.py
```

La dernière cellule des notebooks 2 à 4 vérifie chaque chiffre de la synthèse contre les fichiers
de métriques et échoue si l'un d'eux ne correspond plus.

## Lancer la plateforme

```bash
streamlit run app/app.py
```

Trois modes dans la barre latérale :
- **Recherche par image** : charger une photo (JPG, PNG, WEBP ; 10 Mo au plus, orientation EXIF des photos de téléphone respectée) ou choisir un produit du catalogue
  (il est alors exclu de ses propres résultats) ; 10 produits visuellement proches. Par défaut :
  SigLIP 2.
- **Recherche par texte** : une description en allemand, français ou anglais ; 10 produits avec
  image et description. Par défaut : Qwen3-VL-Embedding (texte). Option : reclassement des 30
  premiers par un cross-encodeur (Qwen3-Reranker), environ 1,5 s de plus.
- **Recherche combinée** : une image et un texte (par exemple une couleur). Par défaut : Qwen3-VL,
  photo + texte encodés ensemble en un seul vecteur, puis reclassement par couleur et matière. Avec
  les autres descripteurs texte, le curseur α règle le poids de l'image.

Options de la barre latérale :
- « Reclassement couleur / matière » (texte et combiné) ;
- « Inclure les produits sans photo » (image) : avec SigLIP 2, chacun des 524 produits sans photo est
  représenté par son texte placé dans l'espace des images (écart de modalité corrigé, scores recalés),
  72 % de la valeur d'une vraie photo en validation croisée (notebook 3c) ; avec les autres descripteurs
  deep, par les photos des produits au texte le plus proche ;
- « Afficher la catégorie prédite » (image) : les 3 classes univers / sous-catégorie les plus probables
  (SigLIP 2, classifieur + zero-shot, exactitude 0,857). Pour un produit du catalogue, la prédiction vient
  d'un modèle entraîné sans son pli, et la vraie catégorie est affichée à côté.

Les descripteurs sont modifiables dans la barre latérale ; la qualité mesurée du descripteur choisi
y est rappelée.

## Tests

```bash
pytest
```

Les tests couvrent le nettoyage des données, la validation des images, chaque descripteur
(dimensions, normalisation), les métriques, la fusion des scores, le moteur de recommandation
(entrées invalides comprises) et un passage de l'application Streamlit dans ses trois modes
(`streamlit.testing`). Les tests qui dépendent des artefacts calculés sont ignorés s'ils manquent.

## Organisation

```
app/app.py                    plateforme Streamlit
config.yaml                   tous les chemins et paramètres
src/data/                     téléchargement, nettoyage, prétraitement des images, graphiques EDA
src/vision/                   descripteurs classiques, deep, fine-tuning, extraction
src/nlp/                      encodeurs texte et extraction
src/evaluation/               split, métriques, benchmarks, graphiques de comparaison
src/modern/                   vague 3 : SigLIP 2, DINOv2, Qwen3-Embedding, Qwen3-VL, reranker
src/recommendation/           moteur de recherche et fusion des scores
scripts/                      génération des notebooks
notebooks/                    analyses exécutées (parties 1 à 4)
data/queries/                 requêtes libres écrites à la main (partie 3)
artifacts/metrics/            métriques versionnées (JSON)
docs/                         cahier des charges, audit de l'environnement
tests/                        tests pytest
```

Les données brutes, les images et les embeddings ne sont pas versionnés : ils sont fournis dans
`donnees_et_vecteurs.zip` (voir « Démarrage rapide »), ou reconstruits par les commandes de la
section « Reproduire les résultats ».

## Limites connues

- La pertinence est mesurée par la catégorie, pas par un jugement humain ; les 28 requêtes libres
  sont écrites pour ce projet.
- 37 % des images sont introuvables (bijoux et montres surtout). L'option « produits sans photo »
  les rend accessibles en recherche par image, par un détour textuel ; le mode combiné reste limité
  aux 904 produits avec photo.
- Le français reste le point faible de la recherche par texte : la fusion par rang l'améliore, mais
  le catalogue ne contient aucun mot français pour certains produits (« sac à main »). Sur les
  requêtes libres en anglais, la fusion fait moins bien que CLIP texte seul (0,72 contre 0,79) ;
  CLIP texte reste sélectionnable.
- Le poids du reclassement par attributs (4) est au bord de la grille testée ; une valeur plus forte
  n'a pas été essayée.
- Les modèles de la vague 3 sont plus lourds : Qwen3-VL-Embedding-2B occupe plusieurs Go de mémoire
  et le premier appel le charge (quelques secondes). La pertinence « même catégorie » sature ; les
  gains sont confirmés par un intervalle de confiance bootstrap et par une pertinence plus fine
  (même ligne de produit), elle aussi approchée.
