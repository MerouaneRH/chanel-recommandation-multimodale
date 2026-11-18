# Système multimodal de recommandation de produits Chanel

Projet M2 Big Data (Y. Ouzar, Université Paris 8). Jeu de données :
[`DBQ/Chanel.Product.prices.Germany`](https://huggingface.co/datasets/DBQ/Chanel.Product.prices.Germany),
1 428 produits du site Chanel Allemagne (relevé du 2023-11-17).

Le projet explore les données, compare des descripteurs visuels et textuels, puis les assemble dans
une plateforme Streamlit qui recommande 10 produits à partir d'une image, d'un texte, ou des deux.
Chaque choix technique s'appuie sur une comparaison chiffrée.

## Résultats principaux

Pertinence approchée par « même catégorie » (aucune annotation humaine n'existe) ; requêtes tirées
d'un split de test jamais utilisé pour entraîner ou régler. Les chiffres viennent des fichiers
`artifacts/metrics/*.json`, qui enregistrent le commit qui les a produits.

| Partie | Résultat | Détail |
|---|---|---|
| 1. Exploration | 904 produits sur 1 428 (63 %) ont encore une image ; 174 vêtements partagent une photo de défilé | `notebooks/01_eda.ipynb` |
| 2. Image | 9 descripteurs ; ResNet50 fine-tuné en tête (P@10 0,922 univers, 0,738 sous-catégorie), CLIP juste derrière ; HOG meilleur classique | `notebooks/02_visual_descriptors.ipynb` |
| 3. Texte | 7 méthodes × 2 textes ; le nom tiré de l'URL améliore toutes les méthodes ; FastText meilleur produit → produit en univers, CLIP texte sur les requêtes libres multilingues | `notebooks/03_text_descriptors.ipynb` |
| 4. Plateforme | recherche combinée CLIP image + (CLIP texte + FastText), α = 0,7 choisi sur train : P@10 0,951 univers, au-dessus de l'image seule (0,915) et du texte seul (0,937) | `notebooks/04_platform_validation.ipynb` |
| 5. Améliorations | fusion par rang de 4 encodeurs texte + reclassement par couleur et matière : meilleure recherche par texte et recherche combinée nettement meilleure quand on demande une couleur ; produits sans photo accessibles en option | `artifacts/metrics/improvements.json`, rapport § 6 |

Un rapport de synthèse de 11 pages, en PDF, reprend ces résultats :
[`reports/rapport_projet_chanel.pdf`](reports/rapport_projet_chanel.pdf). Il est généré par
`python scripts/build_report.py`, qui lit tous ses chiffres dans les fichiers de métriques.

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
premier lancement.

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
```

Les notebooks sont générés et exécutés par des scripts, ce qui les rend relisibles dans git :

```bash
python scripts/build_eda_notebook.py
python scripts/build_visual_notebook.py
python scripts/build_text_notebook.py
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
  (il est alors exclu de ses propres résultats) ; 10 produits visuellement proches.
- **Recherche par texte** : une description en allemand, français ou anglais ; 10 produits avec
  image et description. Par défaut : fusion par rang de TF-IDF caractères, FastText, CLIP texte et
  CLIP multilingue, puis reclassement par couleur et matière.
- **Recherche combinée** : une image et un texte (par exemple une couleur) ; le curseur α règle le
  poids de l'image. Par défaut : CLIP image + fusion par rang de trois encodeurs texte + reclassement
  par couleur et matière.

Options de la barre latérale : « Reclassement couleur / matière » (texte et combiné) et « Inclure les
produits sans photo » (image), qui classe aussi les 524 produits sans photo via les photos des produits
au texte le plus proche.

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
src/recommendation/           moteur de recherche et fusion des scores
scripts/                      génération des notebooks
notebooks/                    analyses exécutées (parties 1 à 4)
data/queries/                 requêtes libres écrites à la main (partie 3)
artifacts/metrics/            métriques versionnées (JSON)
docs/                         cahier des charges, audit de l'environnement
tests/                        tests pytest
```

Les données brutes, les images et les embeddings ne sont pas versionnés : les commandes ci-dessus
les reconstruisent.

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
