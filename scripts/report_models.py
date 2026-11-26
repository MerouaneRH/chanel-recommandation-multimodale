"""Section 7 of the PDF report: wave 3, recent models (numbers from models.json)."""
from __future__ import annotations

import json

from report_common import C1, C2, CAP, H1, ROOT, bullets, fr, p, pct, table

M = json.loads((ROOT / "artifacts/metrics/models.json").read_text())

IMAGE_LABELS = {"clip_vit_b32": "CLIP ViT-B/32 (avant)", "resnet50_ft": "ResNet50 fine-tuné",
                "siglip2_image": "SigLIP 2 (2025)", "dinov2_image": "DINOv2",
                "qwen3vl_image": "Qwen3-VL-Embedding (2026)", "ensemble_rrf": "Ensemble RRF des quatre"}


def models_section() -> list:
    s = [p("7. Vague 3 : modèles récents", H1)]
    s.append(p("La troisième vague remplace ou complète les modèles de 2021 par des modèles publiés en "
               "2025 et 2026, tous sous licence Apache 2.0, chargés depuis des poids <i>safetensors</i> sans "
               "code distant. Le code a été relu avant toute mesure ; les "
               "remarques (clés de cache, protocole du reclassement, texte en minuscules pour SigLIP 2) ont été "
               "corrigées avant de lancer le benchmark."))
    s += bullets([
        "<b>SigLIP 2</b> (Google, 2025) : image et texte dans un même espace, tour texte multilingue.",
        "<b>DINOv2</b> (Meta) : caractéristiques visuelles auto-supervisées, sans texte.",
        "<b>Qwen3-Embedding-0.6B</b> (2025) : embeddings de texte multilingues, requêtes avec consigne.",
        "<b>Qwen3-VL-Embedding-2B</b> (2026) : un seul espace pour le texte, l'image et le couple "
        "image + texte. Un produit est représenté par sa photo ET son nom ensemble, et une requête combinée "
        "(photo + « rose ») devient un seul vecteur, sans pondération à régler.",
        "<b>Qwen3-Reranker-0.6B</b> (2025) : un cross-encodeur relit les 30 premiers résultats avec la "
        "requête et les reclasse.",
    ])
    img = M["image"]
    rows = [["Recherche par image", "P@10 univers", "P@10 sous-cat.", "Strict sous-cat.", "Score test", "Score train"]]
    order = sorted(img, key=lambda m: -img[m]["score"])
    for m in order:
        r = img[m]
        rows.append([IMAGE_LABELS.get(m, m), fr(r[C1]), fr(r[C2]), fr(r["strict_" + C2]), fr(r["score"]),
                     "—" if m == "resnet50_ft" else fr(r["train_score"])])
    s.append(table(rows, [5.0, 2.2, 2.4, 2.4, 1.9, 1.9], highlight_rows=(1 + order.index(M["best"]["image"]),)))
    s.append(p("Tableau 8 — Recherche par image, requêtes de test. Le gagnant (surligné) est choisi sur le score "
               "train ; le ResNet50 fine-tuné a vu les images train et n'est donc pas candidat.", CAP))
    sg = img["siglip2_image"]["vs_clip"]
    def ci(d):
        lo, hi = d["ci95"]
        return f"{fr(d['gain'])} [{fr(lo)} ; {fr(hi)}]" + ("" if d["significant"] else " (non significatif)")
    s.append(p("<b>Les écarts sont-ils réels ?</b> Avec « même catégorie » comme pertinence, la mesure sature : CLIP "
               f"place déjà {pct(img['clip_vit_b32'][C1])} de résultats dans le bon univers. Un bootstrap apparié sur les "
               "requêtes de test (intervalle à 95 %) montre pourtant que les gains de SigLIP 2 sur CLIP sont "
               f"significatifs : univers {ci(sg[C1])}, sous-catégorie {ci(sg[C2])}. Sur une pertinence plus fine, "
               "la même ligne de produit (deux premiers mots du nom, par exemple « coco crush »), qui ne sature pas, "
               f"CLIP fait {fr(img['clip_vit_b32']['line'])} et SigLIP 2 {fr(img['siglip2_image']['line'])} "
               f"({ci(sg['line'])}). Ce critère est une approximation construite pour ce test, pas un jugement humain."))
    txt = M["text"]
    rows = [["Recherche par texte", "Libres univers", "Libres sous-cat.", "Produits sous-cat.", "2 mots sous-cat.", "Score"]]
    torder = sorted(txt, key=lambda m: -txt[m]["score"])
    for m in torder:
        r = txt[m]
        rows.append([m.replace("+", " + "), fr(r[C1]["free"]), fr(r[C2]["free"]), fr(r[C2]["products"]),
                     fr(r[C2]["truncated"]), fr(r["score"])])
    s.append(table(rows, [5.4, 2.0, 2.2, 2.3, 2.2, 1.5], highlight_rows=(1 + torder.index(M["best"]["text"]),)))
    s.append(p("Tableau 9 — Recherche par texte (P@10). Les requêtes libres n'ont pas de split train : le "
               "gagnant est choisi sur le test, avec la règle fixée à l'avance.", CAP))
    comb = M["combined"]
    rows = [["Recherche combinée", "Réglage", "Univers", "Sous-cat.", "Couleur (de)", "Couleur (fr)", "Score"]]
    corder = sorted(comb, key=lambda m: -comb[m]["score"])
    for m in corder:
        r = comb[m]
        reg = "un vecteur" if r.get("alpha") is None else f"α = {fr(r['alpha'], 1)}"
        rows.append([m.replace("current: ", "avant : ").replace("clip_vit_b32", "CLIP"), reg,
                     fr(r["test"]["category"][C1]), fr(r["test"]["category"][C2]),
                     fr(r["test"]["attribute"]["de"]), fr(r["test"]["attribute"]["fr"]), fr(r["score"])])
    s.append(table(rows, [5.2, 1.8, 1.6, 1.7, 1.9, 1.9, 1.4], highlight_rows=(1 + corder.index(M["best"]["combined"]),)))
    s.append(p("Tableau 10 — Recherche combinée sur le test. Gagnant choisi sur le score train.", CAP))
    return s
