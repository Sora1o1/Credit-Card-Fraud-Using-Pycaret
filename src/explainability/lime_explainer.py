"""
LIME (Local Interpretable Model-agnostic Explanations) Implementation

LIME explains individual predictions by approximating the model locally
with an interpretable model (like linear regression). It answers:
"What simple rule explains this specific prediction?"

Business Value:
- Complements SHAP with alternative perspective
- Model-agnostic (works with any black-box model)
- Generates counterfactual explanations ("what if" scenarios)
- Easy to understand for non-technical stakeholders
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple, Any, Callable
import warnings

try:
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    warnings.warn("LIME not installed. Install with: pip install lime")


class LIMEExplainer:
    """
    Wrapper for LIME explanations tailored for fraud detection.
    
    Provides local explanations and counterfactual analysis.
    """
    
    def __init__(self, model, 
                 feature_names: List[str],
                 class_names: Optional[List[str]] = None,
                 categorical_features: Optional[List[int]] = None):
        """
        Initialize LIME explainer.
        
        Args:
            model: Trained ML model with predict_proba method
            feature_names: List of feature names
            class_names: Names of classification classes
            categorical_features: Indices of categorical features
        """
        if not LIME_AVAILABLE:
            raise ImportError("LIME is required. Install with: pip install lime")
        
        self.model = model
        self.feature_names = feature_names
        self.class_names = list(class_names) if class_names is not None else ['Legitimate', 'Fraud']
        self.categorical_features = categorical_features or []
        self.explainer = None
        
    def fit(self, X_train: pd.DataFrame,
            mode: str = 'classification',
            discretize_continuous: bool = True) -> 'LIMEExplainer':
        """
        Fit the LIME explainer on training data.
        
        Args:
            X_train: Training features
            mode: 'classification' or 'regression'
            discretize_continuous: Whether to discretize continuous features
            
        Returns:
            self
        """
        self.explainer = lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=self.feature_names,
            class_names=self.class_names,
            categorical_features=self.categorical_features,
            mode=mode,
            discretize_continuous=discretize_continuous,
            random_state=42
        )
        
        return self
    
    def explain_instance(self, 
                        instance: pd.Series,
                        num_features: int = 10,
                        num_samples: int = 5000) -> Dict[str, Any]:
        """
        Explain a single prediction with LIME.
        
        Args:
            instance: Single transaction (as Series or array)
            num_features: Number of features to include in explanation
            num_samples: Number of samples for local approximation
            
        Returns:
            Dictionary with explanation details
        """
        if self.explainer is None:
            raise ValueError("Must call fit() before explain_instance()")
        
        # Convert to 1D numpy array
        instance_array = np.asarray(instance.values if isinstance(instance, pd.Series) else instance, dtype=float)
        
        # Get LIME explanation
        exp = self.explainer.explain_instance(
            instance_array,
            self.model.predict_proba,
            num_features=num_features,
            num_samples=num_samples
        )
        
        # Get prediction
        fraud_prob = self.model.predict_proba(instance_array.reshape(1, -1))[0][1]
        
        # Extract feature contributions
        feature_contributions = exp.as_list()
        
        # Build structured explanation
        explanation = {
            'fraud_probability': float(fraud_prob),
            'predicted_class': 'Fraud' if fraud_prob > 0.5 else 'Legitimate',
            'model_confidence': float(max(fraud_prob, 1 - fraud_prob)),
            'feature_contributions': [],
            'intercept': exp.intercept[1] if hasattr(exp, 'intercept') else None,
            'local_pred': exp.local_pred[1] if hasattr(exp, 'local_pred') else None,
            'score': exp.score
        }
        
        for feat_desc, weight in feature_contributions:
            # Parse feature description (e.g., "amount > 500.0")
            explanation['feature_contributions'].append({
                'description': feat_desc,
                'weight': float(weight),
                'impact': 'increases' if weight > 0 else 'decreases',
                'magnitude': 'high' if abs(weight) > 0.1 else 'medium' if abs(weight) > 0.05 else 'low'
            })
        
        return explanation
    
    def generate_counterfactuals(self,
                                instance: pd.Series,
                                target_class: int = 0,
                                max_changes: int = 3) -> Dict[str, Any]:
        """
        Generate counterfactual explanations.
        
        "What would need to change for this transaction to be classified differently?"
        
        Args:
            instance: Transaction to explain
            target_class: Desired class (0=legitimate, 1=fraud)
            max_changes: Maximum number of features to suggest changing
            
        Returns:
            Dictionary with counterfactual suggestions
        """
        if isinstance(instance, pd.Series):
            instance_array = np.asarray(instance.values, dtype=float)
            instance_dict = instance.to_dict()
        else:
            instance_array = np.asarray(instance, dtype=float)
            instance_dict = {self.feature_names[i]: val for i, val in enumerate(instance_array)}
        
        # Get current prediction
        current_pred = self.model.predict_proba(instance_array.reshape(1, -1))[0]
        current_class = int(current_pred[1] > 0.5)
        
        # Get LIME explanation
        exp = self.explainer.explain_instance(
            instance_array,
            self.model.predict_proba,
            num_features=len(self.feature_names)
        )
        
        # Get feature contributions
        contributions = dict(exp.as_list())
        
        # Find features to change
        counterfactual = {
            'current_prediction': {
                'class': 'Fraud' if current_class == 1 else 'Legitimate',
                'probability': float(current_pred[current_class])
            },
            'target_class': 'Fraud' if target_class == 1 else 'Legitimate',
            'suggested_changes': []
        }
        
        # Sort features by impact (prioritize features that would help reach target)
        if target_class == 1:
            # Want to increase fraud probability
            sorted_features = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
        else:
            # Want to decrease fraud probability
            sorted_features = sorted(contributions.items(), key=lambda x: x[1])
        
        for feat_desc, weight in sorted_features[:max_changes]:
            # Parse feature name from description
            feat_name = feat_desc.split()[0]
            if feat_name in instance_dict:
                current_val = instance_dict[feat_name]
            else:
                # Try to match feature name
                matching = [f for f in instance_dict.keys() if feat_name in f]
                current_val = instance_dict[matching[0]] if matching else "unknown"
            
            counterfactual['suggested_changes'].append({
                'feature': feat_name,
                'current_value': current_val,
                'condition': feat_desc,
                'impact_on_fraud_prob': float(weight),
                'suggestion': self._generate_suggestion(feat_desc, weight, target_class)
            })
        
        return counterfactual
    
    def _generate_suggestion(self, feat_desc: str, weight: float, target_class: int) -> str:
        """Generate human-readable suggestion for counterfactual."""
        if target_class == 1:
            # Want to increase fraud probability
            if weight > 0:
                return f"Keep or increase: {feat_desc}"
            else:
                return f"Change to opposite of: {feat_desc}"
        else:
            # Want to decrease fraud probability
            if weight < 0:
                return f"Keep or strengthen: {feat_desc}"
            else:
                return f"Change to opposite of: {feat_desc}"
    
    def compare_instances(self,
                         instance1: pd.Series,
                         instance2: pd.Series,
                         num_features: int = 10) -> Dict[str, Any]:
        """
        Compare explanations for two transactions.
        
        Useful for understanding why one transaction is flagged and another isn't.
        
        Args:
            instance1: First transaction
            instance2: Second transaction
            num_features: Number of features to compare
            
        Returns:
            Dictionary with comparison details
        """
        exp1 = self.explain_instance(instance1, num_features)
        exp2 = self.explain_instance(instance2, num_features)
        
        comparison = {
            'instance1': {
                'fraud_prob': exp1['fraud_probability'],
                'predicted_class': exp1['predicted_class']
            },
            'instance2': {
                'fraud_prob': exp2['fraud_probability'],
                'predicted_class': exp2['predicted_class']
            },
            'key_differences': []
        }
        
        # Find features with largest difference in contribution
        contrib1 = {c['description']: c['weight'] for c in exp1['feature_contributions']}
        contrib2 = {c['description']: c['weight'] for c in exp2['feature_contributions']}
        
        all_features = set(contrib1.keys()) | set(contrib2.keys())
        
        differences = []
        for feat in all_features:
            w1 = contrib1.get(feat, 0)
            w2 = contrib2.get(feat, 0)
            diff = abs(w1 - w2)
            differences.append((feat, w1, w2, diff))
        
        differences.sort(key=lambda x: x[3], reverse=True)
        
        for feat, w1, w2, diff in differences[:num_features]:
            comparison['key_differences'].append({
                'feature': feat,
                'instance1_weight': float(w1),
                'instance2_weight': float(w2),
                'difference': float(diff),
                'impact': 'Instance 1 more risky' if w1 > w2 else 'Instance 2 more risky'
            })
        
        return comparison
    
    def generate_explanation_text(self,
                                 explanation: Dict[str, Any],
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
        text.append("LIME EXPLANATION (Local Approximation)")
        text.append(f"{'='*70}")
        
        fraud_prob = explanation['fraud_probability']
        text.append(f"\nPrediction: {explanation['predicted_class']}")
        text.append(f"Fraud Probability: {fraud_prob*100:.1f}%")
        text.append(f"Model Confidence: {explanation['model_confidence']*100:.1f}%")
        
        if explanation.get('score'):
            text.append(f"Local Model R²: {explanation['score']:.3f}")
        
        text.append(f"\n{'-'*70}")
        text.append("FEATURE RULES (Simple Decision Logic):")
        text.append(f"{'-'*70}")
        
        for i, feat in enumerate(explanation['feature_contributions'], 1):
            impact_symbol = "▲" if feat['impact'] == 'increases' else "▼"
            text.append(f"\n{i}. IF {feat['description']}")
            text.append(f"   THEN {impact_symbol} {feat['impact'].upper()} fraud risk")
            text.append(f"   Weight: {feat['weight']:+.3f} ({feat['magnitude'].upper()} impact)")
        
        text.append(f"\n{'='*70}")
        text.append("\nNOTE: LIME approximates the complex model with simple rules.")
        text.append("These IF-THEN rules describe what the model 'thinks' locally")
        text.append("for this specific transaction.")
        
        return "\n".join(text)
    
    def generate_counterfactual_text(self,
                                    counterfactual: Dict[str, Any],
                                    transaction_id: Optional[str] = None) -> str:
        """Generate human-readable counterfactual explanation."""
        text = []
        
        if transaction_id:
            text.append(f"Transaction ID: {transaction_id}")
        
        text.append(f"\n{'='*70}")
        text.append("COUNTERFACTUAL ANALYSIS (What-If Scenarios)")
        text.append(f"{'='*70}")
        
        current = counterfactual['current_prediction']
        text.append(f"\nCurrent Prediction: {current['class']}")
        text.append(f"Current Confidence: {current['probability']*100:.1f}%")
        text.append(f"\nDesired Outcome: {counterfactual['target_class']}")
        
        text.append(f"\n{'-'*70}")
        text.append("SUGGESTED CHANGES:")
        text.append(f"{'-'*70}")
        
        for i, change in enumerate(counterfactual['suggested_changes'], 1):
            text.append(f"\n{i}. Feature: {change['feature']}")
            text.append(f"   Current: {change['current_value']}")
            text.append(f"   Suggestion: {change['suggestion']}")
            text.append(f"   Impact: {abs(change['impact_on_fraud_prob'])*100:.2f}% change in fraud probability")
        
        text.append(f"\n{'='*70}")
        text.append("\nNOTE: These are the minimum changes needed to change the classification.")
        text.append("Actual implementation may require business rule validation.")
        
        return "\n".join(text)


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
    
    # Initialize LIME explainer
    lime_explainer = LIMEExplainer(model, feature_names)
    lime_explainer.fit(X_train)
    
    # Explain single instance
    test_instance = X_test.iloc[0]
    explanation = lime_explainer.explain_instance(test_instance, num_features=5)
    
    # Generate explanation text
    explanation_text = lime_explainer.generate_explanation_text(
        explanation,
        transaction_id="TXN_001"
    )
    print("\n" + explanation_text)
    
    # Generate counterfactual
    counterfactual = lime_explainer.generate_counterfactuals(
        test_instance,
        target_class=0,  # Want to make it legitimate
        max_changes=3
    )
    
    counterfactual_text = lime_explainer.generate_counterfactual_text(
        counterfactual,
        transaction_id="TXN_001"
    )
    print("\n" + counterfactual_text)
    
    # Compare two instances
    if len(X_test) > 1:
        comparison = lime_explainer.compare_instances(
            X_test.iloc[0],
            X_test.iloc[1],
            num_features=5
        )
        
        print(f"\n{'='*70}")
        print("INSTANCE COMPARISON")
        print(f"{'='*70}")
        print(f"Instance 1 Fraud Prob: {comparison['instance1']['fraud_prob']*100:.1f}%")
        print(f"Instance 2 Fraud Prob: {comparison['instance2']['fraud_prob']*100:.1f}%")
        print("\nKey Differences:")
        for diff in comparison['key_differences'][:3]:
            print(f"  - {diff['feature']}: {diff['impact']}")
