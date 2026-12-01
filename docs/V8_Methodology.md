# ResearchRadar V8 — final retrospective experiment

## Scope
2026 next-year publication breakout for OpenAlex Keywords. A positive outcome is the next-year publication count exceeding the maximum of the current and two prior years by at least max(5, ceiling(10% of the peak)). These thresholds are engineering choices specified before the experiment, not externally established scientific constants. This avoids classifying a rebound below a recent peak as a breakout. Two-year persistence is measured separately when both future years are observed, not claimed as a trained endpoint. Novelty, community formation, causal impact and future citations are not directly predicted. V6 Topic stays unchanged.

## Reproducibility and evaluation
The existing validated V7 2019–2024 dataset, 2025 inference counts/citations, and exact existing citation window are reused. No new requests during training. A fixed hash split excludes approximately 20% of keyword IDs from model selection and training during evaluation. Rolling development 2021–2023 uses only earlier feature years; 2024 evaluates the selected procedure on both remaining and reserved keyword IDs. 2024 was previously inspected in the project and is retrospective, not a pristine prospective holdout. The keyword universe was sampled using current catalog information, and papers may overlap across keyword IDs. The code cannot reconstruct historical OpenAlex snapshots. AP and Precision@20 compare all methods on the same newly defined label; a score is not a calibrated probability. The activation gate is a conservative engineering guardrail, not a statistical significance test. The heldout cohort is small, so do not generalize its observed precision to all OpenAlex keywords.

## References
- Rotolo, Hicks & Martin (2015), What is an emerging technology? Research Policy 44(10), 1827–1843. https://doi.org/10.1016/j.respol.2015.06.006
- Small, Boyack & Klavans (2014), Identifying emerging topics in science and technology. Research Policy 43(8), 1450–1467. https://www.sciencedirect.com/science/article/pii/S0048733314000298
- Emergence scoring to identify frontier R&D topics and key players. https://www.sciencedirect.com/science/article/pii/S0040162517314804
- Forecast evaluation for data scientists: common pitfalls and best practices. https://link.springer.com/article/10.1007/s10618-022-00894-5
- scikit-learn precision-recall and average precision. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
- OpenAlex works attributes (annual citation histories and field-normalized citations). https://help.openalex.org/data/works/attributes/

These sources inform the design; none establishes the exact V8 threshold or guarantees its predictive performance. Do not represent the operational publication-breakout label as a comprehensive scientific-emergence ground truth.
