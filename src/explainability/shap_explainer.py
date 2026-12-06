"""
SHAP (SHapley Additive exPlanations) Implementation

SHAP values provide unified framework for interpreting model predictions
based on game theory. They answer: "How much did each feature contribute
to this specific prediction?"

Business Value:
- Regulatory compliance (explainable model decisions)
- Trust building with customers
- Model debugging and improvement
- Fair lending compliance
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any
import warnings

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("SHAP not installed. Install with: pip install shap")


class SHAPExplainer:
    """
    Wrapper for SHAP explanations tailored for fraud detection.
    
    Provides both global (overall feature importance) and local 
    (individual prediction explanations) interpretability.
    """
    
    def __init__(self, model, model_type: str = 'tree'):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained ML model (sklearn, xgboost, lightgbm, etc.)
            model_type: Type of explainer ('tree', 'linear', 'kernel')
                - 'tree': Fast, for tree-based models (RF, XGBoost, LightGBM)
                - 'linear': For linear models (LogisticRegression, LinearSVC)
                - 'kernel': Model-agnostic but slower (any model)
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")
        
        self.model = model
        self.model_type = model_type
        self.explainer = None
        self.feature_names = None
        self.shap_values = None
        self.base_value = None
        
    def fit(self, X_train: pd.DataFrame, 
            feature_names: Optional[List[str]] = None,
            background_samples: int = 100) -> 'SHAPExplainer':
        """
        Fit the SHAP explainer on training data.
        
        Args:
            X_train: Training features
            feature_names: List of feature names (extracted from X_train if None)
            background_samples: Number of background samples for KernelExplainer
            
        Returns:
            self
        """
        self.feature_names = feature_names or list(X_train.columns)
        
        # Select appropriate explainer based on model type
        if self.model_type == 'tree':
            self.explainer = shap.TreeExplainer(self.model)
        elif self.model_type == 'linear':
            self.explainer = shap.LinearExplainer(
                self.model, 
                X_train,
                feature_perturbation="interventional"
            )
        elif self.model_type == 'kernel':
            # Use subset of data as background for efficiency
            background = shap.sample(X_train, background_samples)
            self.explainer = shap.KernelExplainer(
                self.model.predict_proba, 
                background
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")
        
        # Store base value (expected model output)
        if hasattr(self.explainer, 'expected_value'):
            base_val = self.explainer.expected_value
            if isinstance(base_val, (list, np.ndarray)):
                self.base_value = float(base_val[1] if len(base_val) > 1 else base_val[0])
            else:
                self.base_value = float(base_val)
        
        return self
    
    def explain(self, X: pd.DataFrame, 
                return_df: bool = True) -> Any:
        """
        Compute SHAP values for given samples.
        
        Args:
            X: Features to explain
            return_df: Return as DataFrame (True) or raw SHAP values (False)
            
        Returns:
            SHAP values as DataFrame or raw array
        """
        if self.explainer is None:
            raise ValueError("Must call fit() before explain()")
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(X)
        
        # For binary classification, extract fraud class (class 1)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1] if shap_values.shape[2] > 1 else shap_values[:, :, 0]
        
        self.shap_values = shap_values
        
        if return_df:
            return pd.DataFrame(
                shap_values,
                columns=self.feature_names,
                index=X.index
            )
        
        return shap_values
    
    def explain_instance(self, instance: pd.Series,
                        top_n: int = 10) -> Dict[str, Any]:
        """
        Explain a single prediction with business-friendly output.
        
        Args:
            instance: Single transaction (as Series)
            top_n: Number of top features to include
            
        Returns:
            Dictionary with explanation details
        """
        # Get SHAP values for this instance
        if isinstance(instance, pd.Series):
            instance_df = instance.to_frame().T
        else:
            instance_df = pd.DataFrame([instance])
        
        shap_vals = self.explain(instance_df, return_df=False)[0]
        
        # Sort features by absolute SHAP value impact
        feature_impact = list(zip(self.feature_names, shap_vals))
        feature_impact.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Get prediction
        if hasattr(self.model, 'predict_proba'):
            fraud_prob = self.model.predict_proba(instance_df)[0][1]
        else:
            fraud_prob = self.model.predict(instance_df)[0]
        
        # Build explanation
        explanation = {
            'fraud_probability': float(fraud_prob),
            'base_value': float(self.base_value) if self.base_value is not None else 0.5,
            'prediction_value': float(self.base_value + shap_vals.sum()) if self.base_value is not None else fraud_prob,
            'top_features': []
        }
        
        for feat_name, shap_val in feature_impact[:top_n]:
            feat_value = instance_df[feat_name].values[0]
            
            explanation['top_features'].append({
                'feature': feat_name,
                'value': float(feat_value),
                'shap_value': float(shap_val),
                'impact': 'increases' if shap_val > 0 else 'decreases',
                'magnitude': 'high' if abs(shap_val) > 0.1 else 'medium' if abs(shap_val) > 0.05 else 'low'
            })
        
        return explanation
    
    def get_global_importance(self, X: pd.DataFrame,
                             top_n: Optional[int] = 20) -> pd.DataFrame:
        """
        Get global feature importance across all samples.
        
        Args:
            X: Feature dataset
            top_n: Number of top features to return (None for all)
            
        Returns:
            DataFrame with feature importance scores
        """
        if self.shap_values is None:
            self.explain(X)
        
        # Mean absolute SHAP value for each feature
        importance = np.abs(self.shap_values).mean(axis=0)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        if top_n:
            importance_df = importance_df.head(top_n)
        
        return importance_df.reset_index(drop=True)
    
    def get_feature_interactions(self, X: pd.DataFrame,
                                 feature1: str,
                                 feature2: Optional[str] = None,
                                 sample_size: int = 100) -> np.ndarray:
        """
        Compute SHAP interaction values between features.
        
        Args:
            X: Feature dataset
            feature1: First feature name
            feature2: Second feature name (None for all interactions with feature1)
            sample_size: Sample size for efficiency
            
        Returns:
            Interaction values array
        """
        if not hasattr(self.explainer, 'shap_interaction_values'):
            raise ValueError("Interaction values only available for TreeExplainer")
        
        # Sample for efficiency
        X_sample = X.sample(min(sample_size, len(X)), random_state=42)
        
        interaction_values = self.explainer.shap_interaction_values(X_sample)
        
        # For binary classification, extract fraud class
        if isinstance(interaction_values, list):
            interaction_values = interaction_values[1] if len(interaction_values) > 1 else interaction_values[0]
        elif isinstance(interaction_values, np.ndarray) and interaction_values.ndim == 4:
            interaction_values = interaction_values[:, :, :, 1]
        
        feat1_idx = self.feature_names.index(feature1)
        
        if feature2:
            feat2_idx = self.feature_names.index(feature2)
            return interaction_values[:, feat1_idx, feat2_idx]
        
        return interaction_values[:, feat1_idx, :]
    
    def generate_explanation_text(self, explanation: Dict[str, Any],
                                 transaction_id: Optional[str] = None) -> str:
        """
        Generate human-readable explanation text.
        
        Args:
            explanation: Output from explain_instance()
            transaction_id: Optional transaction identifier
            
        Returns:
            Formatted explanation string
        """
        text = []
        
        if transaction_id:
            text.append(f"Transaction ID: {transaction_id}")
        
        text.append(f"\n{'='*70}")
        text.append("FRAUD DETECTION EXPLANATION")
        text.append(f"{'='*70}")
        
        fraud_prob = explanation['fraud_probability']
        text.append(f"\nFraud Probability: {fraud_prob*100:.1f}%")
        text.append(f"Risk Level: {'HIGH' if fraud_prob > 0.7 else 'MEDIUM' if fraud_prob > 0.3 else 'LOW'}")
        
        text.append(f"\nBase Rate: {explanation['base_value']*100:.1f}%")
        text.append(f"This Transaction: {explanation['prediction_value']*100:.1f}%")
        
        text.append(f"\n{'-'*70}")
        text.append("TOP CONTRIBUTING FACTORS:")
        text.append(f"{'-'*70}")
        
        for i, feat in enumerate(explanation['top_features'], 1):
            impact_symbol = "▲" if feat['impact'] == 'increases' else "▼"
            text.append(f"\n{i}. {feat['feature']}")
            text.append(f"   Value: {feat['value']:.3f}")
            text.append(f"   {impact_symbol} {feat['impact'].upper()} fraud risk by {abs(feat['shap_value'])*100:.2f}%")
            text.append(f"   Impact magnitude: {feat['magnitude'].upper()}")
        
        text.append(f"\n{'='*70}")
        text.append("\nNOTE: This explanation shows how each feature contributed to the")
        text.append("fraud prediction. Positive values increase fraud risk, negative values")
        text.append("decrease it. The model combines all factors to make the final decision.")
        
        return "\n".join(text)
    
    def save_explainer(self, filepath: str) -> None:
        """Save fitted explainer to disk."""
        import joblib
        joblib.dump({
            'model': self.model,
            'model_type': self.model_type,
            'feature_names': self.feature_names,
            'base_value': self.base_value
        }, filepath)
        print(f"✓ Explainer saved to {filepath}")
    
    @classmethod
    def load_explainer(cls, filepath: str) -> 'SHAPExplainer':
        """Load fitted explainer from disk."""
        import joblib
        data = joblib.load(filepath)
        
        explainer = cls(data['model'], data['model_type'])
        explainer.feature_names = data['feature_names']
        explainer.base_value = data['base_value']
        
        # Re-initialize the SHAP explainer
        if data['model_type'] == 'tree':
            explainer.explainer = shap.TreeExplainer(data['model'])
        
        print(f"✓ Explainer loaded from {filepath}")
        return explainer


# Example usage and testing
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Create sample data
    X, y = make_classification(
        n_samples=1000, 
        n_features=20, 
        n_informative=15,
        n_redundant=5,
        random_state=42
    )
    
    feature_names = [f'feature_{i}' for i in range(20)]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_df, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    print(f"Model Accuracy: {model.score(X_test, y_test):.3f}")
    
    # Initialize SHAP explainer
    shap_explainer = SHAPExplainer(model, model_type='tree')
    shap_explainer.fit(X_train, feature_names)
    
    # Explain test set
    shap_values_df = shap_explainer.explain(X_test)
    print(f"\n✓ Computed SHAP values for {len(X_test)} samples")
    
    # Global importance
    importance = shap_explainer.get_global_importance(X_test, top_n=10)
    print("\nTop 10 Most Important Features:")
    print(importance.to_string(index=False))
    
    # Explain single instance
    test_instance = X_test.iloc[0]
    explanation = shap_explainer.explain_instance(test_instance, top_n=5)
    
    # Generate explanation text
    explanation_text = shap_explainer.generate_explanation_text(
        explanation, 
        transaction_id="TXN_001"
    )
    print("\n" + explanation_text)
