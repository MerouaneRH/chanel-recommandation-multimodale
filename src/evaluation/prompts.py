"""Class descriptions for zero-shot classification (written once, before any
measurement, from the class names only; no product of the catalogue was read
to write them).

Classes are (category1_code, category2_code) pairs: FACE and LIPS exist both in
MAKEUP and in SKINCARE, so the sub-category alone is ambiguous. 53 classes.
"""
from __future__ import annotations

CLASS_TEXT: dict[str, str] = {
    "EYEWEAR/BLUE LIGHT GLASSES": "blue light glasses",
    "EYEWEAR/EYEGLASSES": "optical eyeglasses frames",
    "EYEWEAR/SUNGLASSES": "sunglasses",
    "FASHION/BELTS": "a belt",
    "FASHION/CAMELLIAS": "a camellia flower brooch",
    "FASHION/COSTUME JEWELRY": "costume jewelry",
    "FASHION/HANDBAGS": "a handbag",
    "FASHION/HEADWEAR": "a hat or headwear",
    "FASHION/OTHER ACCESSORIES": "a fashion accessory",
    "FASHION/READY-TO-WEAR": "ready-to-wear clothing",
    "FASHION/SCARVES": "a scarf",
    "FASHION/SHOES": "shoes",
    "FASHION/SMALL LEATHER GOODS": "a small leather good such as a wallet or a card holder",
    "FRAGRANCE/BATH AND BODY": "a bath and body product",
    "FRAGRANCE/LES EXCLUSIFS DE CHANEL": "a perfume from Les Exclusifs de Chanel",
    "FRAGRANCE/MEN": "a men's fragrance",
    "FRAGRANCE/WOMEN": "a women's perfume",
    "JEWELRY/1.5 1 CAMELIA. 5 ALLURES": "fine jewelry from the camelia collection",
    "JEWELRY/1932 COLLECTION (2022)": "fine jewelry from the 1932 collection",
    "JEWELRY/BRACELETS": "a fine jewelry bracelet",
    "JEWELRY/BROOCHES": "a fine jewelry brooch",
    "JEWELRY/COCO CRUSH": "Coco Crush fine jewelry",
    "JEWELRY/COMETE": "Comete fine jewelry with stars",
    "JEWELRY/EARRINGS": "fine jewelry earrings",
    "JEWELRY/L'ESPRIT DU LION": "fine jewelry with a lion",
    "JEWELRY/LES INTEMPORELS DE CHANEL": "timeless fine jewelry",
    "JEWELRY/NECKLACES": "a fine jewelry necklace",
    "JEWELRY/N°5": "N°5 fine jewelry",
    "JEWELRY/N°5 COLLECTION": "fine jewelry from the N°5 collection",
    "JEWELRY/RINGS": "a fine jewelry ring",
    "JEWELRY/SOUS LE SIGNE DU LION HJ": "high jewelry with a lion",
    "MAKEUP/BOY DE CHANEL": "makeup for men",
    "MAKEUP/BRUSHES AND ACCESSORIES": "a makeup brush or accessory",
    "MAKEUP/EYES": "eye makeup such as mascara or eyeshadow",
    "MAKEUP/FACE": "face makeup such as foundation or powder",
    "MAKEUP/LIPS": "a lipstick",
    "MAKEUP/NAILS": "a nail polish",
    "SKINCARE/BODY": "a body skincare cream",
    "SKINCARE/CLEANSERS & MAKEUP REMOVERS": "a facial cleanser or makeup remover",
    "SKINCARE/EYE & LIP CARE": "an eye and lip care cream",
    "SKINCARE/FACE": "a face skincare product",
    "SKINCARE/LIPS": "a lip balm",
    "SKINCARE/MASKS & EXFOLIATORS": "a face mask or exfoliator",
    "SKINCARE/MASSAGE ACCESSORIES": "a skincare massage accessory",
    "SKINCARE/MISTS": "a face mist spray",
    "SKINCARE/MOISTURIZERS": "a moisturizing face cream",
    "SKINCARE/OILS": "a face oil",
    "SKINCARE/SERUMS": "a face serum",
    "SKINCARE/SETS": "a skincare gift set",
    "SKINCARE/SUN PROTECTION": "a sunscreen",
    "SKINCARE/TONERS & LOTIONS": "a face toner or lotion",
    "WATCHES/EXCEPTIONAL PIECES": "an exceptional jewelry watch",
    "WATCHES/WATCHES": "a luxury watch",
}

# Prompt ensemble (Radford et al., 2021): the class embedding is the mean of its prompts.
TEMPLATES = ["a photo of {}.", "a product photo of {} by Chanel.", "Chanel {}."]


def class_labels() -> list[str]:
    return list(CLASS_TEXT)


def prompts() -> list[str]:
    """All prompts, class-major: prompts()[c * len(TEMPLATES) + t]."""
    return [t.format(CLASS_TEXT[c]) for c in CLASS_TEXT for t in TEMPLATES]
