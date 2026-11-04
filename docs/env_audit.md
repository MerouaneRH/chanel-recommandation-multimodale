# Audit de l'environnement et des données

Date : 2026-11-05.

## Machine

| Élément | Valeur |
|---|---|
| CPU | Apple M1 Pro, 10 cœurs |
| RAM | 16 Go |
| Disque libre | 709 Go |
| OS | macOS 27.0 |
| Python | 3.12.15 (Homebrew, `/opt/homebrew/bin/python3.12`) |
| Git | 2.54.0 |
| GPU | Pas de CUDA. Accélération via `torch` backend MPS |
| `torch` | Non installé (Part 1 n'en a pas besoin) |

Conséquences : batch de 32 sur MPS, CLIP ViT-B/32 plutôt que L/14, t-SNE/UMAP sur un échantillon si nécessaire.

## Jeu de données

- Source : `https://huggingface.co/datasets/DBQ/Chanel.Product.prices.Germany` (S p.5)
- Fichier : `refs/convert/parquet/default/train/0000.parquet`, 199 720 octets
- 1 428 lignes, 17 colonnes, split unique `train`

Colonnes : `website_name`, `competence_date`, `country_code`, `currency_code`, `brand`, `category1_code`, `category2_code`, `category3_code`, `product_code`, `title`, `itemurl`, `imageurl`, `full_price`, `price`, `full_price_eur`, `price_eur`, `flg_discount`.

Colonnes constantes : `website_name` = Chanel, `country_code` = DEU, `currency_code` = EUR, `brand` = CHANEL, `competence_date` = 2023-11-17, `category3_code` = N.A., `flg_discount` = 0.

| Mesure | Valeur |
|---|---|
| `product_code` uniques | 1 428 |
| `title` uniques | 824 |
| Doublons de `title` (minuscules, espaces retirés) | 604 |
| Mots par `title` | min 1, médiane 5, moyenne 5,1, max 19 |
| Prix (EUR) | min 23, médiane 1 415, moyenne 6 076, max 142 000 |
| `category1_code` | 7 classes |
| `category2_code` | 51 classes, 7 à un seul produit |

## Disponibilité des images

Requête `HEAD` puis `GET` (octet 0 seulement) sur les 1 383 URL uniques, 16 requêtes en parallèle.

| Statut | URL uniques |
|---|---|
| 206 (OK) | 900 |
| 404 | 426 |
| 400 | 57 |

- Lignes avec image disponible : **900 / 1 428 (63,0 %)**.
- Formats servis : JPEG 625, PNG 275.
- Les images passent par un proxy Cloudinary (`h_400,w_400,c_fill_pad`), donc elles arrivent en 400×400.
- Six URL mortes testées directement sur chanel.com : toutes 404 ou malformées. Les images manquantes ne sont pas récupérables.

Taux de disponibilité par `category1_code` :

| Catégorie | Disponible |
|---|---|
| EYEWEAR | 89,0 % |
| FASHION | 86,7 % |
| MAKEUP | 70,2 % |
| SKINCARE | 45,2 % |
| FRAGRANCE | 41,2 % |
| WATCHES | 25,5 % |
| JEWELRY | 20,2 % |

Les URL peuvent mourir avec le temps : télécharger les images une fois et les mettre en cache local dès le début de la construction.

## Téléchargement effectif (`python -m src.data.download`, 2026-11-05)

| Statut | URL uniques |
|---|---|
| ok (image validée par PIL) | 904 |
| http_404 | 455 |
| http_400 | 24 |

904 produits sur 1 428 (63,3 %) ont une image en cache dans `data/raw/images/`.
Quatre URL de plus qu'au test HEAD ont répondu. Les images arrivent rognées (`e_trim`) :
largeur 20 à 389 px, hauteur 41 à 400 px. 278 PNG ont un fond transparent.

## Environnement Python du projet

- `.venv/` créé avec `/opt/homebrew/bin/python3.12`, dépendances dans `requirements.txt`.
- Noyau Jupyter `chanel-idm` installé dans `.venv` (`--sys-prefix`), utilisé par `scripts/build_eda_notebook.py`.
