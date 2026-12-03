# Références

Chaque référence a été vérifiée sur une source primaire (éditeur, DOI, arXiv, actes officiels).
Deux détails restent à confirmer ; ils sont signalés.

## Méthodologie

| Référence | Choix du projet qu'elle justifie |
|---|---|
| Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *IJCAI-95*, p. 1137–1144. <https://ijcai.org/proceedings/1995/147> | validation croisée stratifiée en K plis plutôt qu'un découpage unique |
| Kapoor, S. et Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 4(9), 100804. <https://doi.org/10.1016/j.patter.2023.100804> | grouper les quasi-doublons pour qu'ils ne soient jamais des deux côtés d'un pli |
| scikit-learn. `StratifiedGroupKFold`. <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html> | outil utilisé : plis stratifiés, un groupe jamais coupé |
| Manning, C.D., Raghavan, P. et Schütze, H. (2008). *Introduction to Information Retrieval*, chap. 8, § 8.4. Cambridge University Press. <https://doi.org/10.1017/CBO9780511809071> | P@k plafonné par le nombre de pertinents ; R-précision ; poids égal par requête |
| He, H. et Garcia, E.A. (2009). Learning from Imbalanced Data. *IEEE TKDE* 21(9), 1263–1284. <https://doi.org/10.1109/TKDE.2008.239> | analyse du déséquilibre, mesures par classe (macro) |
| Rubin, D.B. (1976). Inference and missing data. *Biometrika* 63(3), 581–592. <https://doi.org/10.1093/biomet/63.3.581> | mécanismes MCAR / MAR / MNAR des images manquantes |
| Little, R.J.A. et Rubin, D.B. (2019). *Statistical Analysis with Missing Data*, 3e éd. Wiley. <https://doi.org/10.1002/9781119482260> | tester la dépendance entre le manque et les variables observées |
| Snoek, C.G.M., Worring, M. et Smeulders, A.W.M. (2005). Early versus late fusion in semantic video analysis. *ACM Multimedia*, p. 399–402. <https://doi.org/10.1145/1101149.1101236> | comparer fusion précoce (concaténation) et tardive (scores) |
| Fox, E.A. et Shaw, J.A. (1994). Combination of Multiple Searches. *TREC-2*, NIST SP 500-215, p. 243 et suiv. <https://trec.nist.gov/pubs/trec2/papers/txt/23.txt> (année usuelle, non imprimée sur la page NIST) | combinaison de scores (CombSUM) |
| Cormack, G.V., Clarke, C.L.A. et Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*, p. 758–759. <https://doi.org/10.1145/1571941.1572114> | fusion par rang (RRF), sans normalisation des scores |
| Baltrušaitis, T., Ahuja, C. et Morency, L.-P. (2019). Multimodal Machine Learning: A Survey and Taxonomy. *IEEE TPAMI* 41(2), 423–443. <https://doi.org/10.1109/TPAMI.2018.2798607> | cadre général de la fusion et de la modalité manquante |
| Smucker, M.D., Allan, J. et Carterette, B. (2007). A comparison of statistical significance tests for information retrieval evaluation. *CIKM*, p. 623–632. <https://doi.org/10.1145/1321440.1321528> | tests appariés sur les scores par requête |
| Sakai, T. (2006). Evaluating evaluation metrics based on the bootstrap. *SIGIR*, p. 525–532. <https://doi.org/10.1145/1148170.1148261> | intervalles de confiance par bootstrap |
| Snell, J., Swersky, K. et Zemel, R.S. (2017). Prototypical Networks for Few-shot Learning. *NIPS 2017*. <https://arxiv.org/abs/1703.05175> | few-shot : prototype = moyenne des exemples d'une classe |
| Zhang, R. et al. (2022). Tip-Adapter: Training-free Adaption of CLIP for Few-shot Classification. *ECCV 2022*. <https://doi.org/10.1007/978-3-031-19833-5_29> | combiner zero-shot et quelques exemples sans entraînement |
| Zhai, X., Mustafa, B., Kolesnikov, A. et Beyer, L. (2023). Sigmoid Loss for Language Image Pre-Training. *ICCV 2023*. <https://arxiv.org/abs/2303.15343> | perte sigmoïde du fine-tuning de SigLIP 2 |
| Liang, W., Zhang, Y., Kwon, Y., Yeung, S. et Zou, J. (2022). Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning. *NeurIPS 2022*. <https://arxiv.org/abs/2203.02053> | correction de l'écart de modalité pour les substituts de photo |
| Ngiam, J., Khosla, A., Kim, M., Nam, J., Lee, H. et Ng, A.Y. (2011). Multimodal Deep Learning. *ICML 2011*, p. 689–696. <https://web.eecs.umich.edu/~honglak/icml11-MultimodalDeepLearning.pdf> | autoencodeur multimodal avec masquage d'une modalité (cours « Fusion multimodale ») |

## Modèles

| Référence | Utilisé pour |
|---|---|
| Radford, A. et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. *ICML*, PMLR 139, p. 8748–8763. <https://proceedings.mlr.press/v139/radford21a.html> | CLIP ViT-B/32 (image et texte) |
| Tschannen, M. et al. (2025). SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. arXiv:2502.14786. <https://arxiv.org/abs/2502.14786> | SigLIP 2 |
| Oquab, M. et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. *TMLR*. arXiv:2304.07193. <https://arxiv.org/abs/2304.07193> (page OpenReview non consultée) | DINOv2 |
| Zhang, Y. et al. (2025). Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models. arXiv:2506.05176. <https://arxiv.org/abs/2506.05176> | Qwen3-Embedding |
| Li, M. et al. (2026). Qwen3-VL-Embedding and Qwen3-VL-Reranker: A Unified Framework for State-of-the-Art Multimodal Retrieval and Ranking. arXiv:2601.04720. <https://arxiv.org/abs/2601.04720> | Qwen3-VL-Embedding |
| Bojanowski, P. et al. (2017). Enriching Word Vectors with Subword Information. *TACL* 5, 135–146. <https://doi.org/10.1162/tacl_a_00051> | FastText |
| Reimers, N. et Gurevych, I. (2019). Sentence-BERT. *EMNLP-IJCNLP*, p. 3982–3992. <https://doi.org/10.18653/v1/D19-1410> | SBERT multilingue |
