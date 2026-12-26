# Explainable AI for E-Commerce Recommender Systems

This repository contains the implementation of the proposed framework described in the research paper: *"Presenting a Framework for Implementing Explainable AI to Improve Transparency in E-Commerce Recommender Systems."*

## 🚀 Overview
The goal of this project is to move beyond "black-box" recommendation models by integrating an **Attention Mechanism** that provides interpretable explanations for user recommendations.

## 🛠 Architecture
The implementation follows a 4-stage pipeline:
1. **Data Preprocessing:** Embedding generation and feature normalization.
2. **Core Model:** Neural Collaborative Filtering (NCF) combining linear and MLP components.
3. **Interpretability Layer:** An Attention Mechanism that calculates importance weights for user-item interactions.
4. **NLG Layer:** Translating mathematical weights into natural language explanations.

## 💻 How to Run
1. Ensure you have Python and PyTorch installed.
2. Run the main script:
```bash
   python recommender_system.py
   ## 👤 Author
**Name:** [Sanaz Farzanehvash]
