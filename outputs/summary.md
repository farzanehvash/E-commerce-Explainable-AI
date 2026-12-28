# Run summary

## Data source
- Real corpus: MovieLens 100k (grouplens.org) - real users, movies, ratings and timestamps.
- Derived: 19 genres bucketed into 8 categories; item `avg_rating` uses train-window ratings only.
- Synthesised (no movie equivalent exists): `price`, `brand_id`, and the five distractor columns - seeded noise by construction, so the audit's distractor verdicts are sanity checks rather than a discovery.

## Measured ranking quality (test window, shared protocol)

|               |   precision@10 |   recall@10 |   ndcg@10 |    mrr |   hitrate@10 |
|:--------------|---------------:|------------:|----------:|-------:|-------------:|
| popularity    |         0.2038 |      0.2157 |    0.6371 | 0.7387 |       0.88   |
| item_cf       |         0.2237 |      0.2273 |    0.7113 | 0.746  |       0.8286 |
| deep_model    |         0.1894 |      0.2032 |    0.5926 | 0.7148 |       0.8914 |
| deep_plus_xai |         0.2007 |      0.2172 |    0.6221 | 0.7433 |       0.9086 |

## Feature-transparency audit

Attribution engine: `shap.GradientExplainer`.

|    | feature           | kind        |   mean_abs_attribution_train |   utility_val_delta_auc | verdict                                                  |
|---:|:------------------|:------------|-----------------------------:|------------------------:|:---------------------------------------------------------|
|  0 | cat_affinity      | informative |                       0.3781 |                 -0.0005 | prune (spurious: only helped inside the training window) |
|  1 | is_top_cat        | informative |                       0.0677 |                 -0.0011 | prune (spurious: only helped inside the training window) |
|  2 | recency_cat_match | informative |                       0.037  |                 -0.0005 | prune (spurious: only helped inside the training window) |
|  3 | price_fit         | informative |                       0.0379 |                  0      | prune (spurious: only helped inside the training window) |
|  4 | brand_affinity    | informative |                       0.6195 |                  0.0096 | keep                                                     |
|  5 | item_rating       | informative |                       0.0657 |                  0.0121 | keep                                                     |
|  6 | item_popularity   | informative |                       1.7977 |                  0.204  | keep                                                     |
|  7 | promo_flag        | distractor  |                       0.0319 |                 -0.0005 | prune (spurious: only helped inside the training window) |
|  8 | warehouse_code    | distractor  |                       0.0494 |                 -0.0021 | prune (spurious: only helped inside the training window) |
|  9 | shipping_weight   | distractor  |                       0.0395 |                 -0.0018 | prune (spurious: only helped inside the training window) |
| 10 | color_code        | distractor  |                       0.0456 |                 -0.0065 | prune (spurious: only helped inside the training window) |
| 11 | listing_dow       | distractor  |                       0.0403 |                 -0.0026 | prune (spurious: only helped inside the training window) |

Pruned from user-facing explanations: ['cat_affinity', 'color_code', 'is_top_cat', 'listing_dow', 'price_fit', 'promo_flag', 'recency_cat_match', 'shipping_weight', 'warehouse_code'].

## Training convergence
- deep model: loss 0.391 -> 0.350 over 50 epochs (val AUC 0.741)
- deep + XAI (pruned features): loss 0.392 -> 0.366 (val AUC 0.786)

## Simulated user study (placeholder - run the real questionnaire)
- trust with explanations: 4.61 vs 3.35 without (Wilcoxon p=2.95e-66, n=600)

## Honest framing
- The paper reports its own runs (72% CF / 85% deep / 89% deep+XAI; loss 0.80 -> 0.15 over 50 epochs). This repo reproduces the *procedure*; the tables above are this data's measurements, not the paper's numbers.
- The user study is a simulation until real respondents fill `outputs/questionnaire_template.csv`.
- Paper limitations apply: no real-shop data yet; operational definitions of explainability differ across studies; explanation quality depends on the model family.