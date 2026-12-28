"""Reference implementation of the paper:

    "An Implementation Framework for Explainable AI to Improve Transparency
     in E-Commerce Recommender Systems"

The code follows the paper's four-layer pipeline:

    Layer 1  ->  src/preprocessing.py    (data preparation, anonymisation, split)
    Layer 2  ->  src/models.py           (popularity / item-CF baselines + deep MLP)
    Layer 3  ->  src/xai.py              (SHAP attribution -> natural-language reasons)
    Layer 4  ->  src/evaluate.py         (ranking metrics + simulated user study)
"""
