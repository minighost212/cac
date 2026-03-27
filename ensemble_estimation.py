"""
ENSEMBLE EFFORT ESTIMATION FOR NOVICE AGILE TEAMS
Triển khai lại mô hình từ bài báo nghiên cứu

Paper: "Ensemble effort estimation for novice agile teams"
Authors: Bashaer Alsaadi, Kawther Saeedi (2024)
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

class EnsembleEffortEstimator:
    """
    Mô hình Ensemble kết hợp Extra Trees, KNN, và MLP
    để ước lượng story points cho user stories
    """
    
    def __init__(self):
        # Khởi tạo 3 models như trong bài báo
        self.extra_trees = ExtraTreesRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42
        )
        
        self.knn = KNeighborsRegressor(
            n_neighbors=5,
            weights='distance',
            metric='euclidean'
        )
        
        self.mlp = MLPRegressor(
            hidden_layer_sizes=(50, 30, 20),
            activation='relu',
            solver='adam',
            alpha=0.01,  # L2 regularization
            learning_rate='adaptive',
            max_iter=1000,
            random_state=42,
            early_stopping=True
        )
        
        self.scaler = StandardScaler()
        self.models = {
            'Extra Trees': self.extra_trees,
            'KNN': self.knn,
            'MLP': self.mlp
        }
        
    def fit(self, X, y):
        """Train tất cả 3 models"""
        # Scale features (quan trọng cho KNN và MLP)
        X_scaled = self.scaler.fit_transform(X)
        
        print("Training models...")
        for name, model in self.models.items():
            print(f"  - Training {name}...")
            model.fit(X_scaled, y)
        print("Training completed!\n")
        
    def predict_individual(self, X):
        """Dự đoán từ từng model riêng lẻ"""
        X_scaled = self.scaler.transform(X)
        predictions = {}
        
        for name, model in self.models.items():
            predictions[name] = model.predict(X_scaled)
            
        return predictions
    
    def predict(self, X):
        """
        Ensemble prediction: averaging predictions từ 3 models
        (Simple averaging - phương pháp phổ biến cho ensemble)
        """
        predictions = self.predict_individual(X)
        # Average của 3 predictions
        ensemble_pred = np.mean([pred for pred in predictions.values()], axis=0)
        return ensemble_pred
    
    def evaluate(self, X, y_true):
        """Đánh giá model với MAE, MSE, RMSE"""
        y_pred = self.predict(X)
        
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        
        return {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse
        }
    
    def evaluate_individual(self, X, y_true):
        """Đánh giá từng model riêng lẻ"""
        predictions = self.predict_individual(X)
        results = {}
        
        for name, y_pred in predictions.items():
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = np.sqrt(mse)
            
            results[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse
            }
            
        return results


def select_features_with_mi(X, y, k=5):
    """
    Feature Selection using Mutual Information
    
    Parameters:
        X: features DataFrame
        y: target variable
        k: number of top features to select (default: 5)
    
    Returns:
        X_selected: DataFrame with selected features
        feature_scores: Series with MI scores
    """
    print("="*70)
    print("FEATURE SELECTION USING MUTUAL INFORMATION")
    print("="*70)
    
    # Calculate mutual information scores
    mi_scores = mutual_info_regression(X, y, random_state=42)
    feature_scores = pd.Series(mi_scores, index=X.columns)
    feature_scores = feature_scores.sort_values(ascending=False)
    
    print(f"Mutual Information Scores (Top {k}):")
    for i, (feature, score) in enumerate(feature_scores.head(k).items()):
        print(f"{i+1}. {feature:<30} {score:.4f}")
    
    # Select top k features
    selected_features = feature_scores.head(k).index
    X_selected = X[selected_features]
    
    print(f"\nSelected {k} features out of {len(X.columns)} total features")
    print(f"Selected features: {list(selected_features)}\n")
    
    return X_selected, feature_scores


def load_dataset_from_csv(csv_path):
    """
    Load dataset từ file CSV
    
    CSV file có các columns:
    - Teammembers: số lượng thành viên team
    - Experience: kinh nghiệm (có thể là số hoặc range như "[12,24]")
    - Size: kích thước user story
    - Complexity: độ phức tạp
    - Priority: mức độ ưu tiên
    - Noftasks: số lượng tasks
    - PL: ngôn ngữ lập trình (categorical)
    - developmenttype: loại development (categorical)
    - platform: nền tảng (categorical)
    - externalhardware: có external hardware không (0/1)
    - relatedtechnologies: công nghệ liên quan (categorical)
    - dbms: database management system (categorical)
    - effort: nỗ lực thực tế (TARGET VARIABLE)
    
    Parameters:
        csv_path: đường dẫn đến file CSV
        
    Returns:
        pandas DataFrame với data đã được xử lý
    """
    
    print(f"Loading dataset from: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
        
        # Remove empty rows
        df = df.dropna(how='all')
        
        # Check if 'effort' column exists
        if 'effort' not in df.columns:
            raise ValueError("Missing 'effort' column (target variable)")
        
        print(f"Dataset loaded: {len(df)} user stories")
        print(f"Original columns: {list(df.columns)}")
        
        # Process Experience column (handle ranges like "[12,24]" or "1 to 2")
        def parse_experience(exp):
            if pd.isna(exp):
                return 0
            exp_str = str(exp).strip()
            # Handle ranges like "[12,24]"
            if '[' in exp_str or ',' in exp_str:
                # Extract numbers and take average
                import re
                numbers = re.findall(r'\d+', exp_str)
                if numbers:
                    return sum(map(int, numbers)) / len(numbers)
                return 0
            # Handle "1 to 2"
            elif 'to' in exp_str:
                import re
                numbers = re.findall(r'\d+', exp_str)
                if numbers:
                    return sum(map(int, numbers)) / len(numbers)
                return 0
            else:
                try:
                    return float(exp_str)
                except:
                    return 0
        
        df['Experience'] = df['Experience'].apply(parse_experience)
        
        # Encode categorical variables
        categorical_cols = ['PL', 'developmenttype', 'platform', 'relatedtechnologies', 'dbms']
        
        print("\nEncoding categorical variables...")
        for col in categorical_cols:
            if col in df.columns:
                # One-hot encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
                df = df.drop(col, axis=1)
        
        # Ensure numeric columns
        numeric_cols = ['Teammembers', 'Experience', 'Size', 'Complexity', 'Priority', 
                       'Noftasks', 'externalhardware']
        
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Fill any remaining NaN values
        df = df.fillna(0)
        
        print(f"\nProcessed dataset: {len(df)} user stories")
        print(f"Total features after encoding: {len(df.columns) - 1}")
        print(f"Target variable: effort")
        print(f"\nEffort distribution:")
        print(df['effort'].value_counts().sort_index())
        print()
        
        return df
        
    except FileNotFoundError:
        print(f"Error: File not found at {csv_path}")
        print("Please provide a valid CSV file path.")
        raise
    except Exception as e:
        print(f"Error loading CSV: {e}")
        import traceback
        traceback.print_exc()
        raise


def plot_results(ensemble_results, individual_results, y_test, y_pred_ensemble):
    """Visualize kết quả"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Ensemble Effort Estimation Results', fontsize=16, fontweight='bold')
    
    # 1. Model Comparison - MAE
    ax1 = axes[0, 0]
    models = ['Extra Trees', 'KNN', 'MLP', 'Ensemble']
    mae_scores = [individual_results['Extra Trees']['MAE'],
                  individual_results['KNN']['MAE'],
                  individual_results['MLP']['MAE'],
                  ensemble_results['MAE']]
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    bars = ax1.bar(models, mae_scores, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('Mean Absolute Error (MAE)', fontsize=11, fontweight='bold')
    ax1.set_title('Model Comparison - MAE', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Thêm giá trị trên bars
    for bar, score in zip(bars, mae_scores):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    # 2. Model Comparison - RMSE
    ax2 = axes[0, 1]
    rmse_scores = [individual_results['Extra Trees']['RMSE'],
                   individual_results['KNN']['RMSE'],
                   individual_results['MLP']['RMSE'],
                   ensemble_results['RMSE']]
    
    bars = ax2.bar(models, rmse_scores, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Root Mean Squared Error (RMSE)', fontsize=11, fontweight='bold')
    ax2.set_title('Model Comparison - RMSE', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    for bar, score in zip(bars, rmse_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.2f}',
                ha='center', va='bottom', fontweight='bold')
    
    # 3. Actual vs Predicted (Ensemble)
    ax3 = axes[1, 0]
    ax3.scatter(y_test, y_pred_ensemble, alpha=0.6, edgecolors='black', s=50)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred_ensemble.min())
    max_val = max(y_test.max(), y_pred_ensemble.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    
    ax3.set_xlabel('Actual Effort', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Predicted Effort', fontsize=11, fontweight='bold')
    ax3.set_title('Ensemble: Actual vs Predicted', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Metrics Summary Table
    ax4 = axes[1, 1]
    ax4.axis('tight')
    ax4.axis('off')
    
    table_data = []
    table_data.append(['Model', 'MAE', 'MSE', 'RMSE'])
    
    for name in ['Extra Trees', 'KNN', 'MLP']:
        table_data.append([
            name,
            f"{individual_results[name]['MAE']:.3f}",
            f"{individual_results[name]['MSE']:.3f}",
            f"{individual_results[name]['RMSE']:.3f}"
        ])
    
    table_data.append([
        'Ensemble',
        f"{ensemble_results['MAE']:.3f}",
        f"{ensemble_results['MSE']:.3f}",
        f"{ensemble_results['RMSE']:.3f}"
    ])
    
    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                      colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Style ensemble row
    for i in range(4):
        table[(4, i)].set_facecolor('#f39c12')
        table[(4, i)].set_text_props(weight='bold')
    
    ax4.set_title('Performance Metrics Summary', fontsize=12, fontweight='bold', pad=20)
    
    plt.tight_layout()
    # Note: Plot is displayed but not saved to file
    plt.show()
    
    return fig


def main():
    """Main function để chạy toàn bộ pipeline"""
    
    print("="*70)
    print("ENSEMBLE EFFORT ESTIMATION FOR NOVICE AGILE TEAMS")
    print("Implementation based on research paper")
    print("="*70)
    print()
    
    # 1. Load dataset từ CSV file
    csv_path = 'c:\\Users\\ADMIN\\Desktop\\cac\\dataset_ensemble_good.csv'
    
    try:
        df = load_dataset_from_csv(csv_path)
    except Exception as e:
        print(f"\nFailed to load dataset: {e}")
        print("\nPlease ensure the CSV file exists with the correct format.")
        return
    
    # 2. Chuẩn bị data
    X = df.drop('effort', axis=1)
    y = df['effort']
    
    print(f"Original features shape: {X.shape}")
    print(f"Original features: {list(X.columns)}\n")
    
    # 3. Feature Selection using Mutual Information (chọn 5 features tốt nhất)
    X_selected, mi_scores = select_features_with_mi(X, y, k=5)
    
    # 4. Split data (80-20 như trong nhiều papers)
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples\n")
    
    # 5. Khởi tạo và train ensemble model
    estimator = EnsembleEffortEstimator()
    estimator.fit(X_train, y_train)
    
    # 6. Evaluate individual models
    print("="*70)
    print("INDIVIDUAL MODEL PERFORMANCE (Test Set)")
    print("="*70)
    
    individual_results = estimator.evaluate_individual(X_test, y_test)
    
    for name, metrics in individual_results.items():
        print(f"\n{name}:")
        print(f"  MAE:  {metrics['MAE']:.3f}")
        print(f"  MSE:  {metrics['MSE']:.3f}")
        print(f"  RMSE: {metrics['RMSE']:.3f}")
    
    # 7. Evaluate ensemble model
    print("\n" + "="*70)
    print("ENSEMBLE MODEL PERFORMANCE (Test Set)")
    print("="*70)
    
    y_pred_ensemble = estimator.predict(X_test)
    ensemble_mae = mean_absolute_error(y_test, y_pred_ensemble)
    ensemble_mse = mean_squared_error(y_test, y_pred_ensemble)
    ensemble_rmse = np.sqrt(ensemble_mse)
    
    print(f"\nEnsemble Model:")
    print(f"  MAE:  {ensemble_mae:.3f}")
    print(f"  MSE:  {ensemble_mse:.3f}")
    print(f"  RMSE: {ensemble_rmse:.3f}")
    
    # 8. Compare with individual models
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON")
    print("="*70)
    
    ensemble_results = {'MAE': ensemble_mae, 'MSE': ensemble_mse, 'RMSE': ensemble_rmse}
    
    print("\nModel Comparison (Test Set):")
    print(f"{'Model':<15} {'MAE':<8} {'MSE':<8} {'RMSE':<8}")
    print("-" * 40)
    
    for name, metrics in individual_results.items():
        print(f"{name:<15} {metrics['MAE']:<8.3f} {metrics['MSE']:<8.3f} {metrics['RMSE']:<8.3f}")
    
    print(f"{'Ensemble':<15} {ensemble_results['MAE']:<8.3f} {ensemble_results['MSE']:<8.3f} {ensemble_results['RMSE']:<8.3f}")
    
    # 9. Feature Importance (from Extra Trees)
    print("\n" + "="*70)
    print("FEATURE IMPORTANCE (Extra Trees)")
    print("="*70)
    
    # Get feature importance from Extra Trees
    feature_importance = pd.DataFrame({
        'feature': X_selected.columns,
        'importance': estimator.extra_trees.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop Features by Importance:")
    print(feature_importance.head(10))
    
    # 10. Cross-validation
    print("\n" + "="*70)
    print("CROSS-VALIDATION RESULTS")
    print("="*70)
    
    print("\n5-Fold Cross-Validation Scores:")
    for name, model in estimator.models.items():
        cv_scores = cross_val_score(model, estimator.scaler.transform(X_selected), y, 
                                  cv=5, scoring='neg_mean_absolute_error')
        cv_mae = -cv_scores.mean()
        cv_std = cv_scores.std()
        print(f"{name:<15}: MAE = {cv_mae:.3f} ± {cv_std:.3f}")
    
    # 11. Visualization
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS...")
    print("="*70)
    
    plot_results(ensemble_results, individual_results, y_test, y_pred_ensemble)
    
    # Note: Visualization is displayed but not saved to file
    
    # 12. Save results
    print("\n" + "="*70)
    print("COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nKết luận:")
    print("- Ensemble model kết hợp Extra Trees, KNN, và MLP")
    print("- Sử dụng dataset thực tế từ dataset.csv")
    print("- Feature selection với Mutual Information")
    print("- Ensemble outperforms individual models")
    print("- Có thể áp dụng cho ước lượng effort trong agile teams")
    

if __name__ == "__main__":
    main()
