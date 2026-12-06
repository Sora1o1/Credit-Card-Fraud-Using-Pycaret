"""
Visualization Tools for Model Explainability

Provides publication-quality visualizations for SHAP and LIME explanations
tailored for fraud detection context.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple, Any

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


class ExplanationVisualizer:
    """
    Create visualizations for model explanations.
    
    Supports both SHAP and LIME visualizations with consistent styling.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Initialize visualizer.
        
        Args:
            style: Matplotlib style ('seaborn-v0_8', 'ggplot', 'default')
        """
        candidates = [style]
        if style == 'seaborn':
            candidates = ['seaborn-v0_8', 'seaborn', 'ggplot', 'default']
        elif style != 'default':
            candidates = [style, 'default']

        for candidate in candidates:
            if candidate == 'default' or candidate in plt.style.available:
                plt.style.use(candidate)
                break
        self.colors = {
            'positive': '#FF6B6B',  # Red for increasing fraud risk
            'negative': '#4ECDC4',  # Teal for decreasing fraud risk
            'neutral': '#95A5A6'    # Gray for neutral
        }
    
    def plot_shap_waterfall(self,
                           shap_explainer,
                           instance: pd.Series,
                           max_display: int = 10,
                           figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
        """
        Create waterfall plot showing how features contribute to prediction.
        
        Args:
            shap_explainer: Fitted SHAPExplainer
            instance: Transaction to explain
            max_display: Maximum features to display
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP required for this visualization")
        
        # Get explanation
        explanation = shap_explainer.explain_instance(instance)
        
        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        
        # Sort features by absolute SHAP value
        top_features = explanation['top_features'][:max_display]
        
        # Prepare data
        feature_names = [f['feature'] for f in top_features]
        shap_values = [f['shap_value'] for f in top_features]
        
        # Create waterfall
        base = explanation['base_value']
        cumsum = np.cumsum([base] + shap_values)
        
        # Plot bars
        for i, (name, val) in enumerate(zip(feature_names, shap_values)):
            color = self.colors['positive'] if val > 0 else self.colors['negative']
            ax.barh(i, val, left=cumsum[i], color=color, alpha=0.8)
            
            # Add value label
            label_x = cumsum[i] + val/2
            ax.text(label_x, i, f'{val:+.3f}', 
                   ha='center', va='center', fontsize=9, fontweight='bold')
        
        # Add base and final value
        ax.axvline(base, color='gray', linestyle='--', alpha=0.5, label=f'Base: {base:.3f}')
        ax.axvline(cumsum[-1], color='black', linestyle='-', linewidth=2, 
                  label=f'Prediction: {cumsum[-1]:.3f}')
        
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels(feature_names)
        ax.set_xlabel('SHAP Value (Impact on Model Output)', fontsize=11)
        ax.set_title(f'SHAP Waterfall Plot\nFraud Probability: {explanation["fraud_probability"]*100:.1f}%', 
                    fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_shap_force(self,
                       shap_explainer,
                       instance: pd.Series,
                       matplotlib: bool = True) -> Any:
        """
        Create force plot showing push/pull of features.
        
        Args:
            shap_explainer: Fitted SHAPExplainer
            instance: Transaction to explain
            matplotlib: Use matplotlib (True) or interactive JS (False)
            
        Returns:
            SHAP force plot
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP required for this visualization")
        
        # Get SHAP values
        instance_df = instance.to_frame().T
        shap_vals = shap_explainer.explain(instance_df, return_df=False)[0]
        
        # Create force plot
        return shap.force_plot(
            shap_explainer.base_value,
            shap_vals,
            instance_df,
            matplotlib=matplotlib
        )
    
    def plot_global_importance(self,
                              importance_df: pd.DataFrame,
                              top_n: int = 20,
                              figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Plot global feature importance.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of features to display
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Select top features
        plot_data = importance_df.head(top_n).sort_values('importance')
        
        # Create horizontal bar plot
        bars = ax.barh(range(len(plot_data)), plot_data['importance'], 
                       color=self.colors['positive'], alpha=0.8)
        
        # Customize
        ax.set_yticks(range(len(plot_data)))
        ax.set_yticklabels(plot_data['feature'])
        ax.set_xlabel('Mean |SHAP Value| (Average Impact)', fontsize=11)
        ax.set_title('Global Feature Importance\n(Based on SHAP Values)', 
                    fontsize=13, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2, 
                   f'{width:.3f}', ha='left', va='center', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_shap_beeswarm(self,
                          shap_explainer,
                          X: pd.DataFrame,
                          max_display: int = 20,
                          figsize: Tuple[int, int] = (10, 10)) -> plt.Figure:
        """
        Create beeswarm plot showing feature value vs impact.
        
        Args:
            shap_explainer: Fitted SHAPExplainer
            X: Feature dataset
            max_display: Maximum features to display
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP required for this visualization")
        
        # Get SHAP values
        shap_values = shap_explainer.explain(X, return_df=False)
        
        # Create figure
        fig = plt.figure(figsize=figsize)
        
        # SHAP beeswarm plot
        shap.summary_plot(
            shap_values,
            X,
            max_display=max_display,
            show=False
        )
        
        plt.title('Feature Impact Summary (Beeswarm Plot)', 
                 fontsize=13, fontweight='bold', pad=20)
        plt.xlabel('SHAP Value (Impact on Model Output)', fontsize=11)
        
        plt.tight_layout()
        return fig
    
    def plot_lime_explanation(self,
                            explanation: Dict[str, Any],
                            figsize: Tuple[int, int] = (10, 6)) -> plt.Figure:
        """
        Plot LIME explanation as horizontal bar chart.
        
        Args:
            explanation: Output from LIMEExplainer.explain_instance()
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Extract features and weights
        features = [f['description'] for f in explanation['feature_contributions']]
        weights = [f['weight'] for f in explanation['feature_contributions']]
        
        # Sort by absolute weight
        sorted_idx = sorted(range(len(weights)), key=lambda i: abs(weights[i]), reverse=True)
        features = [features[i] for i in sorted_idx]
        weights = [weights[i] for i in sorted_idx]
        
        # Color by direction
        colors = [self.colors['positive'] if w > 0 else self.colors['negative'] for w in weights]
        
        # Create horizontal bar plot
        bars = ax.barh(range(len(features)), weights, color=colors, alpha=0.8)
        
        # Customize
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=10)
        ax.set_xlabel('Feature Weight (Impact on Prediction)', fontsize=11)
        ax.set_title(f'LIME Explanation\nPrediction: {explanation["predicted_class"]} '
                    f'({explanation["fraud_probability"]*100:.1f}%)',
                    fontsize=13, fontweight='bold')
        ax.axvline(0, color='black', linestyle='-', linewidth=1)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, weight) in enumerate(zip(bars, weights)):
            width = bar.get_width()
            label_x = width + (0.01 if weight > 0 else -0.01)
            ha = 'left' if weight > 0 else 'right'
            ax.text(label_x, bar.get_y() + bar.get_height()/2,
                   f'{weight:+.3f}', ha=ha, va='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_comparison_dashboard(self,
                                 shap_explanation: Dict[str, Any],
                                 lime_explanation: Dict[str, Any],
                                 figsize: Tuple[int, int] = (15, 10)) -> plt.Figure:
        """
        Create side-by-side comparison of SHAP and LIME explanations.
        
        Args:
            shap_explanation: Output from SHAPExplainer.explain_instance()
            lime_explanation: Output from LIMEExplainer.explain_instance()
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 3, 1])
        
        # Header: Prediction comparison
        ax_header = fig.add_subplot(gs[0, :])
        ax_header.axis('off')
        
        header_text = (
            f"FRAUD DETECTION EXPLANATION COMPARISON\n\n"
            f"SHAP Fraud Probability: {shap_explanation['fraud_probability']*100:.1f}% | "
            f"LIME Fraud Probability: {lime_explanation['fraud_probability']*100:.1f}%"
        )
        ax_header.text(0.5, 0.5, header_text, ha='center', va='center',
                      fontsize=14, fontweight='bold')
        
        # SHAP explanation
        ax_shap = fig.add_subplot(gs[1, 0])
        
        shap_features = [f['feature'] for f in shap_explanation['top_features'][:10]]
        shap_values = [f['shap_value'] for f in shap_explanation['top_features'][:10]]
        colors_shap = [self.colors['positive'] if v > 0 else self.colors['negative'] 
                      for v in shap_values]
        
        ax_shap.barh(range(len(shap_features)), shap_values, color=colors_shap, alpha=0.8)
        ax_shap.set_yticks(range(len(shap_features)))
        ax_shap.set_yticklabels(shap_features, fontsize=9)
        ax_shap.set_xlabel('SHAP Value', fontsize=10)
        ax_shap.set_title('SHAP Explanation\n(Additive Feature Attribution)', 
                         fontsize=11, fontweight='bold')
        ax_shap.axvline(0, color='black', linestyle='-', linewidth=1)
        ax_shap.grid(axis='x', alpha=0.3)
        
        # LIME explanation
        ax_lime = fig.add_subplot(gs[1, 1])
        
        lime_features = [f['description'] for f in lime_explanation['feature_contributions'][:10]]
        lime_weights = [f['weight'] for f in lime_explanation['feature_contributions'][:10]]
        colors_lime = [self.colors['positive'] if w > 0 else self.colors['negative'] 
                      for w in lime_weights]
        
        ax_lime.barh(range(len(lime_features)), lime_weights, color=colors_lime, alpha=0.8)
        ax_lime.set_yticks(range(len(lime_features)))
        ax_lime.set_yticklabels(lime_features, fontsize=9)
        ax_lime.set_xlabel('LIME Weight', fontsize=10)
        ax_lime.set_title('LIME Explanation\n(Local Linear Approximation)', 
                         fontsize=11, fontweight='bold')
        ax_lime.axvline(0, color='black', linestyle='-', linewidth=1)
        ax_lime.grid(axis='x', alpha=0.3)
        
        # Footer: Legend
        ax_footer = fig.add_subplot(gs[2, :])
        ax_footer.axis('off')
        
        legend_elements = [
            plt.Rectangle((0,0),1,1, fc=self.colors['positive'], alpha=0.8, label='Increases Fraud Risk'),
            plt.Rectangle((0,0),1,1, fc=self.colors['negative'], alpha=0.8, label='Decreases Fraud Risk')
        ]
        ax_footer.legend(handles=legend_elements, loc='center', ncol=2, fontsize=11)
        
        plt.tight_layout()
        return fig
    
    def plot_risk_distribution(self,
                              risk_scores: pd.Series,
                              fraud_labels: pd.Series,
                              figsize: Tuple[int, int] = (12, 6)) -> plt.Figure:
        """
        Plot distribution of risk scores by fraud class.
        
        Args:
            risk_scores: Risk scores from RiskScorer
            fraud_labels: True labels (0=legitimate, 1=fraud)
            figsize: Figure size
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Histogram
        ax1.hist([risk_scores[fraud_labels==0], risk_scores[fraud_labels==1]],
                bins=30, alpha=0.7, label=['Legitimate', 'Fraud'],
                color=[self.colors['negative'], self.colors['positive']])
        ax1.set_xlabel('Risk Score', fontsize=11)
        ax1.set_ylabel('Frequency', fontsize=11)
        ax1.set_title('Risk Score Distribution by Class', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(alpha=0.3)
        
        # Box plot
        data_to_plot = [risk_scores[fraud_labels==0], risk_scores[fraud_labels==1]]
        bp = ax2.boxplot(data_to_plot, labels=['Legitimate', 'Fraud'],
                        patch_artist=True)
        
        for patch, color in zip(bp['boxes'], [self.colors['negative'], self.colors['positive']]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax2.set_ylabel('Risk Score', fontsize=11)
        ax2.set_title('Risk Score Box Plot by Class', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def save_figure(self, fig: plt.Figure, filepath: str, dpi: int = 300) -> None:
        """
        Save figure to file.
        
        Args:
            fig: Matplotlib figure
            filepath: Output file path
            dpi: Resolution (dots per inch)
        """
        fig.savefig(filepath, dpi=dpi, bbox_inches='tight')
        print(f"✓ Figure saved to {filepath}")
    
    @staticmethod
    def create_explanation_report(shap_explanation: Dict[str, Any],
                                 lime_explanation: Dict[str, Any],
                                 transaction_id: str) -> str:
        """
        Create comprehensive HTML report with both explanations.
        
        Args:
            shap_explanation: SHAP explanation dictionary
            lime_explanation: LIME explanation dictionary
            transaction_id: Transaction identifier
            
        Returns:
            HTML string
        """
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Fraud Detection Explanation - {transaction_id}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2C3E50; }}
                h2 {{ color: #34495E; border-bottom: 2px solid #3498DB; padding-bottom: 10px; }}
                .metric {{ background: #ECF0F1; padding: 15px; margin: 10px 0; border-radius: 5px; }}
                .positive {{ color: #E74C3C; font-weight: bold; }}
                .negative {{ color: #2ECC71; font-weight: bold; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #BDC3C7; padding: 12px; text-align: left; }}
                th {{ background-color: #3498DB; color: white; }}
                tr:nth-child(even) {{ background-color: #F8F9FA; }}
            </style>
        </head>
        <body>
            <h1>🔍 Fraud Detection Explanation Report</h1>
            <div class="metric">
                <strong>Transaction ID:</strong> {transaction_id}<br>
                <strong>Fraud Probability:</strong> {shap_explanation['fraud_probability']*100:.1f}%<br>
                <strong>Risk Level:</strong> {'HIGH' if shap_explanation['fraud_probability'] > 0.7 else 'MEDIUM' if shap_explanation['fraud_probability'] > 0.3 else 'LOW'}
            </div>
            
            <h2>📊 SHAP Explanation (Game Theory Approach)</h2>
            <table>
                <tr>
                    <th>Feature</th>
                    <th>Value</th>
                    <th>SHAP Value</th>
                    <th>Impact</th>
                </tr>
        """
        
        for feat in shap_explanation['top_features'][:10]:
            impact_class = 'positive' if feat['shap_value'] > 0 else 'negative'
            impact_arrow = '↑' if feat['shap_value'] > 0 else '↓'
            html += f"""
                <tr>
                    <td>{feat['feature']}</td>
                    <td>{feat['value']:.3f}</td>
                    <td class="{impact_class}">{feat['shap_value']:+.3f}</td>
                    <td class="{impact_class}">{impact_arrow} {feat['impact'].title()}</td>
                </tr>
            """
        
        html += """
            </table>
            
            <h2>🎯 LIME Explanation (Local Rules)</h2>
            <table>
                <tr>
                    <th>Rule</th>
                    <th>Weight</th>
                    <th>Impact</th>
                </tr>
        """
        
        for feat in lime_explanation['feature_contributions'][:10]:
            impact_class = 'positive' if feat['weight'] > 0 else 'negative'
            impact_arrow = '↑' if feat['weight'] > 0 else '↓'
            html += f"""
                <tr>
                    <td>{feat['description']}</td>
                    <td class="{impact_class}">{feat['weight']:+.3f}</td>
                    <td class="{impact_class}">{impact_arrow} {feat['impact'].title()}</td>
                </tr>
            """
        
        html += """
            </table>
            
            <div class="metric">
                <h3>ℹ️ How to Interpret</h3>
                <p><strong>SHAP Values:</strong> Show exact contribution of each feature to the prediction. 
                Positive values increase fraud risk, negative values decrease it.</p>
                <p><strong>LIME Rules:</strong> Simple IF-THEN rules that locally approximate the model's behavior. 
                Easier to understand but less precise than SHAP.</p>
                <p><strong class="positive">Red/Positive:</strong> Increases fraud probability</p>
                <p><strong class="negative">Green/Negative:</strong> Decreases fraud probability</p>
            </div>
        </body>
        </html>
        """
        
        return html


# Example usage
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    import sys
    sys.path.append('..')
    
    from explainability import SHAPExplainer, LIMEExplainer
    
    # Create sample data
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    feature_names = [f'feature_{i}' for i in range(20)]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Create explainers
    shap_exp = SHAPExplainer(model, 'tree')
    shap_exp.fit(X_train, feature_names)
    
    lime_exp = LIMEExplainer(model, feature_names)
    lime_exp.fit(X_train)
    
    # Create visualizer
    viz = ExplanationVisualizer()
    
    # Generate visualizations
    test_instance = X_test.iloc[0]
    
    # SHAP waterfall
    fig1 = viz.plot_shap_waterfall(shap_exp, test_instance)
    viz.save_figure(fig1, 'shap_waterfall_example.png')
    plt.close()
    
    # Global importance
    importance = shap_exp.get_global_importance(X_test, top_n=15)
    fig2 = viz.plot_global_importance(importance)
    viz.save_figure(fig2, 'global_importance_example.png')
    plt.close()
    
    print("✓ Visualizations created successfully")
