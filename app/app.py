"""Plateforme de recommandation multimodale Chanel (partie 4).

Lancement, depuis la racine du projet :
    streamlit run app/app.py

Trois modes (S p.4-5, D p.11) : recherche par image, par texte, combinée.
Les embeddings de la galerie viennent des parties 2 et 3 ; l'application
encode seulement la requête puis classe les produits par similarité cosinus.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.images import load_rgb, pad_to_square  # noqa: E402
from src.recommendation.engine import InvalidQuery, Recommender, image_from_bytes  # noqa: E402

MODES = {"image": "Recherche par image", "text": "Recherche par texte", "combined": "Recherche combinée"}
LABELS = {
    "clip_vit_b32": "CLIP ViT-B/32", "resnet50_ft": "ResNet50 fine-tuné",
    "siglip2_image": "SigLIP 2 (2025)", "dinov2_image": "DINOv2", "qwen3vl_image": "Qwen3-VL-Embedding (2026)",
    "ensemble_rrf": "Ensemble RRF : CLIP + SigLIP 2 + DINOv2 + Qwen3-VL",
    "qwen3vl_text": "Qwen3-VL-Embedding texte (2026)", "qwen3_text": "Qwen3-Embedding (2025)", "siglip2_text": "SigLIP 2 texte",
    "qwen3vl_product": "Qwen3-VL : texte → photo + texte des produits",
    "hybrid_v3": "Hybride RRF : TF-IDF + FastText + Qwen3 + Qwen3-VL",
    "qwen3vl_joint": "Qwen3-VL : photo + texte en un seul vecteur",
    "efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50 (ImageNet)",
    "hog": "HOG (forme, classique)", "color_hsv": "Histogramme HSV (couleur, classique)",
    "clip_text": "CLIP texte", "clip_text+fasttext": "CLIP texte + FastText",
    "hybrid_rrf4": "Hybride RRF : TF-IDF + FastText + CLIP + CLIP multilingue",
    "hybrid_rrf3": "Hybride RRF : TF-IDF + FastText + CLIP", "mclip_text": "CLIP texte multilingue",
    "fasttext": "FastText", "sbert_multilingual": "SBERT multilingue", "tfidf_char": "TF-IDF n-grammes de caractères",
}
EXAMPLE_TEXTS = ["sac à main noir en cuir", "red lipstick", "ohrringe aus weißgold mit diamanten",
                 "lunettes de soleil", "eau de parfum für damen"]


@st.cache_resource(show_spinner="Chargement des modèles et des embeddings…")
def get_recommender() -> Recommender:
    return Recommender()


@st.cache_data
def metrics() -> dict:
    out = {}
    for name in ("visual", "text", "fusion", "improvements", "models"):
        f = ROOT / "artifacts" / "metrics" / f"{name}.json"
        out[name] = json.loads(f.read_text()) if f.exists() else {}
    return out


def improved(kind: str, key: str):
    """Entry of improvements.json for a text method or a combined setting."""
    return metrics()["improvements"].get(kind, {}).get(key)


def default_alpha(image_method: str, text_method: str, attributes: bool) -> float:
    """Image weight chosen on train queries (improvements.json, then fusion.json), else 0.5."""
    r = improved("combined", f"{image_method} + {text_method}" + (" + attributs" if attributes else ""))
    if r:
        return float(r["alpha"])
    r = metrics()["fusion"].get("combined", {}).get(f"{image_method}|{text_method}|title|zscore")
    return float(r["alpha_chosen_on_train"]) if r else 0.5


def quality_note(mode: str, image_method: str, text_method: str, attributes: bool = False) -> str:
    m = metrics()
    parts = []
    if mode == "image" or (mode == "combined" and text_method != "qwen3vl_joint"):   # joint ignores it
        v = m["visual"].get("methods", {}).get(image_method)
        w = m["models"].get("image", {}).get(image_method)          # wave 3 (models.json)
        if v:
            parts.append(f"image : P@10 {v['category1_code']['precision@k']:.2f} (univers), "
                         f"{v['category2_code']['precision@k']:.2f} (sous-catégorie)")
        elif w:
            parts.append(f"image : P@10 {w['category1_code']:.2f} (univers), {w['category2_code']:.2f} (sous-catégorie)")
    if mode in ("text", "combined"):
        t = m["text"].get("methods", {}).get(f"{text_method}|text_enriched")
        fused = m["fusion"].get("text_fusion", {}).get(text_method)
        imp = improved("text", text_method + ("+attributs" if attributes else ""))
        w = m["models"].get("text", {}).get(text_method + ("+attributs" if attributes else ""))
        if w:
            parts.append(f"texte : P@10 requêtes libres {w['category1_code']['free']:.2f} (univers)")
        elif imp:
            parts.append(f"texte : P@10 requêtes libres {imp['category1_code']['free']:.2f} (univers)")
        elif t:
            parts.append(f"texte : P@10 requêtes libres {t['category1_code']['handmade']['precision@k']:.2f} (univers)")
        elif fused:
            parts.append(f"texte : P@10 requêtes libres {fused['category1_code']['handmade']:.2f} (univers)")
    if mode == "combined":
        c = m["fusion"].get("combined", {}).get(f"{image_method}|{text_method}|title|zscore")
        ci = improved("combined", f"{image_method} + {text_method}" + (" + attributs" if attributes else ""))
        j = m["models"].get("combined", {}).get(text_method + (" + attributs" if attributes else ""))
        if text_method == "qwen3vl_joint" and j:
            parts.append(f"combiné : P@10 {j['test']['category']['category1_code']:.2f} (univers), "
                         f"couleur demandée {j['test']['attribute']['fr']:.2f} (requête en français)")
        elif ci:
            parts.append(f"combiné : P@10 {ci['test']['category']['category1_code']:.2f} (univers), "
                         f"couleur demandée {ci['test']['attribute']['fr']:.2f} (requête en français)")
        elif c:
            parts.append(f"combiné : P@10 {c['test_at_chosen']['category1_code']:.2f} (univers) "
                         f"à α = {c['alpha_chosen_on_train']:.1f}")
    return " · ".join(parts)


@st.cache_data(max_entries=2000)
def thumbnail(image_path: str, side: int = 320):
    """Product image centred on a white square, so every card has the same height."""
    return pad_to_square(load_rgb(image_path)).resize((side, side))


def pick(label: str, keys: list[str], names: dict, widget=st.selectbox, **kwargs) -> str:
    """Show readable names, return the internal key (plain string options keep
    the widgets simple to test with streamlit.testing)."""
    shown = [names.get(k, k) for k in keys]
    return keys[shown.index(widget(label, shown, **kwargs))]


def rec_default_attributes() -> bool:
    return float(load_config()["platform"].get("attribute_weight", 0)) > 0


def css() -> None:
    st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.card-title {font-size: 0.86rem; font-weight: 600; line-height: 1.2; margin-top: 0.3rem;}
.card-meta {font-size: 0.76rem; color: #6b6a66; line-height: 1.3;}
.noimg {aspect-ratio: 1 / 1; display: flex; align-items: center; justify-content: center;
        background: #f3f2ee; color: #898781; font-size: 0.8rem; border-radius: 4px;}
.preview-note {font-size: 0.7rem; font-style: italic; color: #898781; margin-top: -0.4rem;}
</style>""", unsafe_allow_html=True)


def show_results(res: pd.DataFrame, mode: str, text_score: str = "cosinus") -> None:
    cols_per_row = 5
    for start in range(0, len(res), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, (_, r) in zip(cols, res.iloc[start:start + cols_per_row].iterrows()):
            with col:
                if isinstance(r.image_path, str):
                    st.image(thumbnail(r.image_path), use_container_width=True)
                elif isinstance(r.get("preview_path"), str):
                    st.image(thumbnail(r.preview_path), use_container_width=True)
                    st.markdown(f'<div class="preview-note">photo absente · aperçu : {r.preview_kind}</div>',
                                unsafe_allow_html=True)
                else:
                    label = ("sans photo<br>retrouvé par son texte" if mode == "image"
                             else "photo absente<br>du jeu de données")
                    st.markdown(f'<div class="noimg" style="text-align:center">{label}</div>', unsafe_allow_html=True)
                name = (r.url_name or r.title_clean or r.product_code)[:60]
                st.markdown(f'<div class="card-title">{r["rank"]}. {name}</div>', unsafe_allow_html=True)
                desc = (r.title_clean or "—")[:70]
                price = f"{r.price:,.0f} €".replace(",", " ")
                if mode == "combined" and text_score == "joint":
                    score = f"similarité photo + texte {r.score:.3f}"
                elif mode == "text" and text_score == "cross-encoder":
                    score = f"pertinence (cross-encodeur) {r.score:.2f}"
                elif mode == "combined":
                    txt = {"cosinus": f"texte {r.sim_text:.2f}", "rrf": f"texte RRF {r.sim_text:.3f}"}.get(
                        text_score, f"texte (z) {r.sim_text:+.2f}")
                    score = f"image {r.sim_image:.2f} · {txt}"
                elif mode == "text" and text_score == "reranked":
                    score = f"score reclassé {r.score:+.2f}"
                elif mode == "text" and text_score == "rrf":
                    score = f"score RRF {r.score:.2f}"
                elif mode == "text" and text_score != "cosinus":
                    score = f"score fusionné (z) {r.score:+.2f}"
                elif mode == "image" and not isinstance(r.image_path, str):
                    score = f"score recalé {r.score:.3f}"
                else:
                    score = f"cosinus {r.score:.3f}"
                st.markdown(f'<div class="card-meta">{r.category2_code} · {price}<br>{desc}<br>{score}</div>',
                            unsafe_allow_html=True)


def show_prediction(rec: Recommender, img, exclude) -> None:
    """Top-3 (univers / sous-catégorie) classes of the query photo."""
    row = exclude[0] if exclude else None
    preds = rec.predict_category(img, row=row)
    lines = [f"{i}. **{c.replace('/', ' / ')}** · score {s:+.2f}" for i, (c, s) in enumerate(preds, 1)]
    st.markdown("**Catégorie prédite**  \n" + "  \n".join(lines))
    note = "modèle qui n'a pas vu ce produit (validation croisée)" if row is not None else "photo chargée"
    st.caption(f"SigLIP 2, classifieur + zero-shot · {note} · score : somme de scores standardisés")
    if row is not None:
        truth = f"{rec.products.category1_code[row]} / {rec.products.category2_code[row]}"
        st.caption(f"Vraie catégorie : {truth}")


def image_input(rec: Recommender, key: str):
    """Uploaded image, or a catalogue example (excluded from its own results)."""
    source = st.radio("Image", ["Charger une image", "Exemple du catalogue"], horizontal=True, key=f"{key}_src")
    if source == "Charger une image":
        up = st.file_uploader("Image du produit (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"], key=f"{key}_up")
        if up is None:
            return None, None
        return image_from_bytes(up.getvalue()), None
    ex = rec.examples
    cat = st.selectbox("Univers", sorted(ex.category1_code.unique()), key=f"{key}_cat")
    sub = ex[ex.category1_code == cat]
    labels = (sub.category2_code + " — " + sub.url_name.str.slice(0, 50) + " (" + sub.product_code + ")").tolist()
    picked = st.selectbox("Produit", labels, key=f"{key}_prod")
    choice = sub.index[labels.index(picked)]
    return load_rgb(sub.loc[choice, "image_path"]), [choice]


def main() -> None:
    st.set_page_config(page_title="Recommandation Chanel", page_icon="◆", layout="wide")
    css()
    cfg = load_config()["platform"]
    st.title("Recommandation multimodale de produits Chanel")
    st.caption("Projet M2 Big Data — 1 428 produits Chanel Allemagne, dont 904 avec image. "
               "Similarité cosinus entre descripteurs ; 10 résultats par requête.")

    with st.sidebar:
        mode = pick("Mode", list(MODES), MODES, widget=st.radio)
        image_method = pick("Descripteur image", cfg["image_methods"], LABELS, disabled=mode == "text",
                            index=cfg["image_methods"].index(cfg["default_image_method"]))
        text_default = cfg["default_combined_text_method"] if mode == "combined" else cfg["default_text_method"]
        text_options = cfg["combined_text_methods"] if mode == "combined" else cfg["text_methods"]
        text_method = pick("Descripteur texte", text_options, LABELS,
                           index=text_options.index(text_default), disabled=mode == "image",
                           key=f"text_method_{mode}")
        attributes, include_no_image, cross, show_category, photos_only = False, False, False, False, False
        if mode in ("text", "combined"):
            default_attr = rec_default_attributes() and (mode == "combined" or bool(cfg.get("text_attributes", True)))
            attributes = st.checkbox("Reclassement couleur / matière", value=default_attr, key=f"attr_{mode}",
                                     help="Les mots de couleur ou de matière de la requête (allemand, français, "
                                          "anglais) favorisent les produits qui les portent.")
        if mode == "text":
            photos_only = st.checkbox("Seulement les produits avec photo", value=False,
                                      help="524 produits (37 %) n'ont pas de photo dans le jeu de données : leurs liens "
                                           "du site Chanel ne répondent plus depuis le relevé de 2023 et ils ne sont pas "
                                           "archivés. Cochez pour les écarter ; la recherche couvre alors moins de "
                                           "produits (par exemple 32 sacs à main sur 61).")
            cross = st.checkbox("Reclassement par cross-encodeur (Qwen3-Reranker)",
                                value=bool(cfg.get("text_rerank", False)),
                                help="Un second modèle relit les 30 premiers résultats avec la requête et les "
                                     "reclasse. Plus précis, environ 1,5 s de plus par requête.")
        if mode == "image":
            include_no_image = st.checkbox("Inclure les produits sans photo", value=False,
                                           help="Les 524 produits sans photo entrent dans la recherche. Avec SigLIP 2, "
                                                "chacun est représenté par son texte placé dans l'espace des images "
                                                "(écart de modalité corrigé, scores recalés) : 72 % de la valeur d'une "
                                                "vraie photo mesurée en validation croisée (notebook 3c). Autres "
                                                "descripteurs deep : photos des produits au texte le plus proche.")
            show_category = st.checkbox("Afficher la catégorie prédite", value=True,
                                        help="SigLIP 2 : classifieur + description des classes en mots (zero-shot), "
                                             "exactitude 0,857 sur 53 classes en validation croisée (notebook 3c). "
                                             "Pour un produit du catalogue, prédiction d'un modèle qui ne l'a pas vu.")
        alpha = 0.5
        if mode == "combined" and text_method != "qwen3vl_joint":
            alpha = st.slider("Poids de l'image (α)", 0.0, 1.0, default_alpha(image_method, text_method, attributes), 0.05,
                              help="score = α · image + (1 − α) · texte, chaque score étant standardisé "
                                   "sur la galerie. Valeur par défaut choisie sur les requêtes d'entraînement.")
        k = st.number_input("Nombre de résultats", 5, 30, cfg["k"], 5)
        note = quality_note(mode, image_method, text_method, attributes)
        if note:
            st.caption(f"Qualité mesurée (pertinence = même catégorie) — {note}")

    rec = get_recommender()
    try:
        if mode == "image":
            img, exclude = image_input(rec, "img")
            if img is None:
                st.info("Chargez une image ou choisissez un produit du catalogue.")
                return
            left, right = st.columns([1, 3])
            with left:
                st.image(img, caption="Requête", width=180)
            if show_category:
                with right:
                    show_prediction(rec, img, exclude)
            out = rec.search_image(img, k=int(k), method=image_method, exclude_rows=exclude,
                                   include_no_image=include_no_image)
        elif mode == "text":
            ex = st.pills("Exemples", EXAMPLE_TEXTS, key="ex_text")
            text = st.text_input("Description (allemand, français ou anglais)", value=ex or "",
                                 placeholder="ex. schwarze Handtasche aus Leder")
            if not text.strip():
                st.info("Saisissez une description du produit recherché.")
                return
            out = rec.search_text(text, k=int(k), method=text_method, attributes=attributes, rerank=cross,
                                  photos_only=photos_only)
        else:
            left, right = st.columns(2)
            with left:
                img, exclude = image_input(rec, "comb")
            with right:
                text = st.text_input("Texte complémentaire", placeholder="ex. rot, lammleder, gold")
                if img is not None:
                    st.image(img, caption="Image de la requête", width=180)
            if img is None or not text.strip():
                st.info("La recherche combinée demande une image et un texte.")
                return
            out = rec.search_combined(img, text, alpha=alpha, k=int(k), image_method=image_method,
                                      text_method=text_method, exclude_rows=exclude, attributes=attributes)
    except InvalidQuery as exc:
        st.error(str(exc))
        return

    methods = ", ".join(LABELS.get(v, v) for v in out.methods.values())
    extra = f" · α = {out.extra['alpha']:.2f}" if out.extra.get("alpha") is not None else ""
    st.subheader(f"{len(out.results)} produits recommandés")
    st.caption(f"{methods}{extra} · {out.ms:.0f} ms")
    show_results(out.results, out.mode, out.extra.get("text_score", "cosinus"))


main()
