"""
Explainable AI (XAI) Module for Credit Card Fraud Detection

This module provides interpretability tools for ML models, essential for:
- Regulatory compliance (Basel III, GDPR, Fair Credit Reporting Act)
- Customer trust and transparency
- Model debugging and improvement
- Operational decision-making

Techniques included:
- SHAP (SHapley Additive exPlanations): Global and local interpretability
- LIME (Local Interpretable Model-agnostic Explanations): Instance-level explanations
- Custom visualization tools for fraud detection context
"""

from .shap_explainer import SHAPExplainer
from .lime_explainer import LIMEExplainer
from .visualization import ExplanationVisualizer

__version__ = "1.0.0"
__all__ = [
    "SHAPExplainer",
    "LIMEExplainer",
    "ExplanationVisualizer"
]
