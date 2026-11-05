# Cahier des charges — Système multimodal de recommandation Chanel

Checklist de conformité extraite des deux documents de l'enseignant (Y. Ouzar, M2 Big Data, Paris 8).
Chaque ligne cite sa source :

- **S p.N** = `ProjetM2BD-1.pdf` (sujet rédigé, 5 pages)
- **D p.N** = `Projet-Chanel-Recommandation.pdf` (diaporama de présentation, 16 pages)
- **CI p.N** / **CT p.N** = `Cours_indexation_image.pdf` / `Cours_indexation_texte.pdf` (cours, pas des exigences, mais indiquent les méthodes vues en cours)

Légende : `[ ]` à faire · `[x]` fait · **(valorisé)** = non obligatoire mais explicitement récompensé.

---

## Partie 1 — Analyse exploratoire

Preuves : `notebooks/01_eda.ipynb` (généré par `scripts/build_eda_notebook.py`), `src/data/preprocess.py`, `src/data/images.py`, figures dans `reports/figures/`, tests `tests/test_data.py`.

### 1.1 Exploration initiale
- [x] Présenter les colonnes importantes : `category2_code`, `title`, `imageurl`, `price`, etc. — S p.1, D p.4
- [x] Distribution des catégories (`category2_code`) — S p.1, D p.4
- [x] Distribution des prix — S p.1, D p.4
- [x] Longueur **et qualité** des descriptions (`title`) — S p.1, D p.4
- [x] Qualité et diversité des images : dimensions, couleurs dominantes, format — S p.1, D p.4
- [x] Biais : catégories surreprésentées, produits similaires / doublons visuels, images manquantes — S p.1, D p.4

### 1.2 Préparation et nettoyage
- [x] Images : redimensionnement — S p.1, D p.4
- [x] Images : normalisation — S p.1, D p.4
- [x] Images : augmentations simples (rotation, flip, color jitter) — S p.1, D p.4
- [x] Texte : suppression des doublons — S p.1, D p.4. Aucun produit dupliqué (codes uniques) ; les textes répétés sont retirés du corpus d'entraînement des modèles textuels (`dedup_corpus`), pas du catalogue
- [x] Texte : uniformisation de la casse — S p.1, D p.4
- [x] Vérifier la correspondance image ↔ description ↔ catégorie — S p.1, D p.4

### 1.3 Visualisation
- [x] Graphiques de distribution des prix et des catégories — S p.1, D p.4
- [x] Exemples visuels représentatifs pour chaque catégorie principale — S p.1, D p.4

## Partie 2 — Descripteurs visuels

Preuves : `notebooks/02_visual_descriptors.ipynb` (généré par `scripts/build_visual_notebook.py`), `src/vision/`, métriques `artifacts/metrics/visual.json`, tests `tests/test_vision.py`. 9 descripteurs : 5 classiques (couleur HSV, LBP image entière, LBP produit seul, Gabor, HOG), 3 pré-entraînés (ResNet50, EfficientNet-B0, CLIP ViT-B/32), 1 fine-tuné (ResNet50 sur `category2_code`, avant/après). Non fait : entraînement from scratch (optionnel, S p.2).

### 2.1 Méthodes (minimum 3 distinctes)
- [x] ≥ 1 méthode classique (handcrafted) : couleur, texture ou forme — S p.2, D p.5
  - Exemples cités : LBP, Gabor (texture) ; HOG, SURF, ORB (forme) ; toute autre méthode classique acceptée — S p.2, D p.6
  - Cours : histogrammes/moments couleur, Haralick, Gabor, LBP, HOG, Fourier, SIFT — CI p.24–30
- [x] ≥ 2 méthodes deep learning — S p.2, D p.5. Stratégies possibles, combinables (D p.6) :
  - from scratch (CNN/ViT classifiant `category2_code`, embeddings d'une couche intermédiaire) — S p.2
  - extraction directe (CLIP, ResNet, EfficientNet…) — S p.2
  - fine-tuning + embeddings après fine-tuning + **comparaison avant/après** — S p.3
- [x] **(valorisé)** Tester davantage de méthodes — S p.2, D p.5

### 2.2 Analyse comparative
- [x] Cohérence intra-classe (produits semblables proches) — S p.3, D p.7
- [x] Séparation / distances inter-classe — S p.3, D p.7
- [x] Étude de cas : exemples représentatifs (un sac, un parfum, un cosmétique) et distances par méthode — S p.3, D p.7
- [x] Visualisation des embeddings (t-SNE ou UMAP) — S p.3, D p.7

## Partie 3 — Descripteurs textuels (sur `title`)

Preuves : `notebooks/03_text_descriptors.ipynb` (généré par `scripts/build_text_notebook.py`), `src/nlp/`, métriques `artifacts/metrics/text.json`, requêtes libres `data/queries/text_queries.csv`, tests `tests/test_text.py`. 7 méthodes × 2 variantes de texte (décision D2) : 3 sparse (BoW, TF-IDF mots, TF-IDF n-grammes de caractères), FastText entraîné sur le corpus, 3 Transformers (SBERT multilingue, BERT multilingue, CLIP texte).

### 3.1 Méthodes (minimum 3 distinctes)
- [x] ≥ 1 méthode classique sparse : BoW, TF-IDF, N-grams… — S p.3, D p.8–9 ; cours : CT p.27–28
- [x] ≥ 2 méthodes avancées — S p.3, D p.8 :
  - word embeddings statiques (word2vec, GloVe, FastText ; pré-entraînés ou ré-entraînés sur le corpus) — S p.4, D p.9 ; cours : CT p.29–30
  - Transformers (ELMo, BERT, DistilBERT, mBERT, RoBERTa, LaBSE, GPT, T5, CLIP text encoder) — S p.4, D p.9 ; cours : CT p.33–34
- [x] **(valorisé)** Tester davantage de méthodes — S p.3

### 3.2 Analyse comparative
- [x] Qualité sémantique des embeddings — S p.4, D p.10
- [x] Similarité produits similaires vs différents — S p.4, D p.10
- [x] Robustesse aux descriptions courtes ou ambiguës — S p.4, D p.10
- [x] Réduction de dimension + visualisation pour détecter des clusters — S p.4, D p.10

## Partie 4 — Plateforme de recommandation

Preuves : `app/app.py` (Streamlit), `src/recommendation/`, `notebooks/04_platform_validation.ipynb` (pondération et cas pratiques), métriques `artifacts/metrics/fusion.json`, tests `tests/test_platform.py` (dont un passage de l'application dans ses trois modes). Pondération : z-score par requête puis α · image + (1 − α) · texte, α choisi sur les requêtes `train`.
- [x] Interface Streamlit ou Dash — S p.4, D p.11
- [x] Option 1, recherche par image : upload → 10 articles visuellement les plus similaires, avec leurs images — S p.4, D p.11
- [x] Option 2, recherche par texte : saisie → 10 articles les plus proches, avec descriptions **et** images — S p.4, D p.11
- [x] Option 3, recherche combinée : image + texte → similarités visuelle et textuelle combinées → 10 articles — S p.5, D p.11
- [x] Similarité cosinus entre descripteurs — S p.5, D p.12
- [x] Pondération des similarités pour l'option combinée — S p.5, D p.12
- [x] Validation sur des cas pratiques concrets — S p.5, D p.12

## Livrables
- [x] Code source documenté : extraction des descripteurs, comparaisons, plateforme — S p.5, D p.13. `README.md` décrit l'installation, la reproduction et le lancement
- [x] Prototype fonctionnel, exécutable et démontrable — S p.5, D p.13

## Modalités de rendu
- [ ] Rendu avant le **21 décembre à minuit** — S p.5 (voir désaccord n°1)
- [ ] Envoi par mail à yassine.ouzar@univ-paris8.fr — S p.5, D p.14
- [ ] Objet du mail commençant par `[projetM2BD]` — S p.5

---

## Désaccords et ambiguïtés entre les documents

1. **Date limite.** S p.5 : « avant le 21 décembre à minuit ». D p.1 : « Rendu : à déterminer » ; D p.14 : « XX décembre, minuit ». → Retenir le 21 décembre (seule date explicite) et confirmer avec l'enseignant.
2. **Mode d'envoi.** S p.5 précise mail + objet `[projetM2BD]`. D p.14 laisse le champ « Envoi » vide (`,,,,,`). → Suivre S.
3. **Méthode visuelle classique.** D p.6 dit « texture ou forme » ; D p.5 et S p.2 disent « couleur, texture ou forme ». S p.2 ouvre aussi par « méthodes classiques basées sur la couleur, la texture **et** la forme ». → Couvrir les trois (coût faible) lève l'ambiguïté.
4. **Fine-tuning.** S p.2–3 le présente comme une option parmi trois. D p.2 fait de « avant vs après fine-tuning » un axe du « fil conducteur : comparer ». → Fortement conseillé, même si non strictement requis.
5. **Aucun rapport écrit n'est exigé.** Les livrables (S p.5, D p.13) sont le code documenté et le prototype. Les analyses comparatives doivent quand même être produites et présentées (notebooks ou README). Un rapport séparé reste un choix, pas une exigence.
6. **Aucune métrique chiffrée imposée.** Les critères sont qualitatifs (cohérence intra/inter-classe, études de cas, t-SNE/UMAP, robustesse). Des métriques type Precision@10 / NDCG@10 sont un plus, à justifier.
7. **Erreur dans le cours.** CI p.26 classe SIFT dans « indexation basée sur la couleur » ; SIFT est un descripteur de gradients locaux (CI p.27 le décrit comme tel). Sans impact sur le projet.

---

## Faits sur les données qui conditionnent les choix

Mesurés le 2026-11-05 sur `DBQ/Chanel.Product.prices.Germany` (split `train`). Détail dans `docs/env_audit.md`.

- 1 428 produits, 17 colonnes, aucune valeur manquante. Un seul relevé (2023-11-17), tout en EUR, `flg_discount` toujours 0, `category3_code` toujours `N.A.`.
- `category1_code` : 7 classes (FASHION 550, FRAGRANCE 199, JEWELRY 193, EYEWEAR 163, MAKEUP 121, SKINCARE 104, WATCHES 98).
- `category2_code` : 51 classes très déséquilibrées (READY-TO-WEAR 243 … 7 classes à 1 produit). Elle mélange types de produit (HANDBAGS, RINGS) et collections (COCO CRUSH, N°5, WOMEN/MEN).
- `title` est **en allemand**, très court (médiane 5 mots) et décrit surtout la matière et la couleur (« 18 Karat Weißgold Diamanten »), pas le nom du produit. 824 titres uniques sur 1 428 ; 604 doublons après mise en minuscules.
- Les URL contiennent le nom du produit : en allemand dans `itemurl` (« boy-friend-tweed-uhr », « coco-crush-ring »), en anglais dans le nom de fichier de `imageurl`.
- **Images : 900 lignes sur 1 428 (63,0 %) téléchargeables au premier test, 904 (63,3 %) au téléchargement effectif le même jour.** 426 URL renvoient 404 et 57 renvoient 400. Les images mortes le sont aussi à la source chanel.com. Couverture très inégale : EYEWEAR 89 %, FASHION 87 %, MAKEUP 70 %, SKINCARE 45 %, FRAGRANCE 41 %, WATCHES 26 %, JEWELRY 20 %.
- 1 383 URL d'image uniques pour 1 428 lignes ; les URL répétées sont toutes mortes ou `n.a.`.
- 198 produits avec image partagent une photo identique avec un autre produit, dont 174 en READY-TO-WEAR (photos de défilé). 100 autres images sont des quasi-doublons (dHash distance 1 à 4, souvent un autre coloris).
- 46 lignes n'ont ni titre ni image (`n.a.`) ; 5 lunettes pointent vers l'image d'un autre coloris du même modèle.

## Décisions à prendre avant la construction

- **D1 — Étiquette de pertinence pour l'évaluation — DÉCIDÉ (2026-11-05) : les deux.** Toutes les métriques et analyses intra/inter-classe sont calculées deux fois : avec `category1_code` (7 classes propres, lecture principale) et avec `category2_code` (51 classes, granularité fine, imposée par S p.2 pour le from scratch). Les classes de `category2_code` trop petites pour servir de requête (moins de 2 produits) sont signalées dans les résultats.
- **D2 — Texte d'entrée — DÉCIDÉ (2026-11-05) : comparer les deux variantes.** Chaque méthode textuelle est évaluée sur (a) `title` seul, conforme à S p.3 et D p.8, et (b) `title` enrichi du nom de produit extrait du slug de `itemurl`. La variante (b) est présentée comme un choix d'ingénierie, avec sa comparaison chiffrée face à (a). La recherche par texte de la plateforme utilise la meilleure des deux, justifiée par cette comparaison.
- **D3 — Images manquantes (37 %) — DÉCIDÉ (2026-11-05) : restreindre et documenter.** Les descripteurs visuels, la recherche par image et la recherche combinée portent sur les 900 produits dont l'image est téléchargeable. La recherche par texte porte sur les 1 428 produits ; les résultats sans image affichent un emplacement vide. Le biais de couverture par catégorie (JEWELRY 20 %, WATCHES 26 %…) est présenté dans l'analyse exploratoire et rappelé dans l'analyse visuelle.
