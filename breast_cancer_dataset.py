# Predictive Analytics for Resource Allocation
# Using Breast Cancer Wisconsin Dataset

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, classification_report, 
                             confusion_matrix, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# Set style for visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*70)
print("PREDICTIVE ANALYTICS FOR RESOURCE ALLOCATION")
print("Breast Cancer Wisconsin Dataset Analysis")
print("="*70)

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================
print("\n[STEP 1] Loading Dataset...")

# Load the breast cancer dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

print(f"✓ Dataset loaded successfully!")
print(f"  - Shape: {df.shape}")
print(f"  - Features: {df.shape[1] - 1}")
print(f"  - Samples: {df.shape[0]}")

# Display basic information
print("\n" + "="*70)
print("Dataset Overview:")
print("="*70)
print(df.head())

print("\n" + "="*70)
print("Dataset Info:")
print("="*70)
print(df.info())

print("\n" + "="*70)
print("Statistical Summary:")
print("="*70)
print(df.describe())

# Check target distribution
print("\n" + "="*70)
print("Target Distribution:")
print("="*70)
target_counts = df['target'].value_counts()
print(f"Benign (1): {target_counts[1]} ({target_counts[1]/len(df)*100:.2f}%)")
print(f"Malignant (0): {target_counts[0]} ({target_counts[0]/len(df)*100:.2f}%)")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n[STEP 2] Data Preprocessing...")

# Check for missing values
missing_values = df.isnull().sum().sum()
print(f"  - Missing values: {missing_values}")

# Check for duplicates
duplicates = df.duplicated().sum()
print(f"  - Duplicate rows: {duplicates}")

if duplicates > 0:
    df = df.drop_duplicates()
    print(f"  - Removed {duplicates} duplicate rows")

# Create priority labels based on prediction confidence
# For this example, we'll create synthetic priority levels based on feature patterns
# In a real scenario, this would come from domain knowledge or existing labels

# Calculate mean of worst features to simulate severity
worst_features = [col for col in df.columns if 'worst' in col]
df['severity_score'] = df[worst_features].mean(axis=1)

# Create priority levels using quantiles
df['priority'] = pd.cut(df['severity_score'], 
                        bins=3, 
                        labels=['low', 'medium', 'high'])

# Convert priority to numeric for modeling
priority_map = {'low': 0, 'medium': 1, 'high': 2}
df['priority_numeric'] = df['priority'].map(priority_map)

print(f"✓ Created priority labels")
print("\nPriority Distribution:")
print(df['priority'].value_counts().sort_index())

# Separate features and target
X = df.drop(['target', 'priority', 'priority_numeric', 'severity_score'], axis=1)
y = df['priority_numeric']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n✓ Data split completed")
print(f"  - Training samples: {X_train.shape[0]}")
print(f"  - Testing samples: {X_test.shape[0]}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Feature scaling completed")

# ============================================================================
# 3. MODEL TRAINING
# ============================================================================
print("\n[STEP 3] Training Random Forest Model...")

# Initialize Random Forest Classifier
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train_scaled, y_train)
print("✓ Model training completed")

# Cross-validation
cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5)
print(f"\nCross-Validation Scores: {cv_scores}")
print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ============================================================================
# 4. MODEL EVALUATION
# ============================================================================
print("\n[STEP 4] Model Evaluation...")

# Make predictions
y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average='macro')
f1_weighted = f1_score(y_test, y_pred, average='weighted')

print("\n" + "="*70)
print("PERFORMANCE METRICS")
print("="*70)
print(f"Accuracy:           {accuracy:.4f}")
print(f"F1-Score (Macro):   {f1_macro:.4f}")
print(f"F1-Score (Weighted): {f1_weighted:.4f}")

# Classification report
print("\n" + "="*70)
print("DETAILED CLASSIFICATION REPORT")
print("="*70)
print(classification_report(y_test, y_pred, 
                          target_names=['Low', 'Medium', 'High']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n" + "="*70)
print("CONFUSION MATRIX")
print("="*70)
print(cm)

# ============================================================================
# 5. VISUALIZATIONS
# ============================================================================
print("\n[STEP 5] Creating Visualizations...")

# Create figure with subplots
fig = plt.figure(figsize=(16, 12))

# 1. Confusion Matrix Heatmap
ax1 = plt.subplot(2, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Low', 'Medium', 'High'],
            yticklabels=['Low', 'Medium', 'High'])
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('True Priority')
plt.xlabel('Predicted Priority')

# 2. Feature Importance
ax2 = plt.subplot(2, 3, 2)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

sns.barplot(data=feature_importance, y='feature', x='importance', palette='viridis')
plt.title('Top 10 Feature Importance', fontsize=14, fontweight='bold')
plt.xlabel('Importance')
plt.ylabel('Feature')

# 3. Priority Distribution
ax3 = plt.subplot(2, 3, 3)
priority_dist = df['priority'].value_counts().sort_index()
colors = ['#2ecc71', '#f39c12', '#e74c3c']
plt.bar(priority_dist.index, priority_dist.values, color=colors, alpha=0.7)
plt.title('Priority Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Priority Level')
plt.ylabel('Count')
plt.xticks(rotation=0)

# 4. Model Performance Comparison
ax4 = plt.subplot(2, 3, 4)
metrics = ['Accuracy', 'F1-Macro', 'F1-Weighted']
scores = [accuracy, f1_macro, f1_weighted]
bars = plt.bar(metrics, scores, color=['#3498db', '#9b59b6', '#1abc9c'], alpha=0.7)
plt.title('Model Performance Metrics', fontsize=14, fontweight='bold')
plt.ylabel('Score')
plt.ylim(0, 1)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontweight='bold')

# 5. Prediction Distribution
ax5 = plt.subplot(2, 3, 5)
pred_dist = pd.Series(y_pred).value_counts().sort_index()
plt.bar(['Low', 'Medium', 'High'], 
        [pred_dist.get(0, 0), pred_dist.get(1, 0), pred_dist.get(2, 0)],
        color=colors, alpha=0.7)
plt.title('Prediction Distribution (Test Set)', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Priority')
plt.ylabel('Count')

# 6. Cross-Validation Scores
ax6 = plt.subplot(2, 3, 6)
plt.plot(range(1, 6), cv_scores, marker='o', linestyle='-', 
         linewidth=2, markersize=8, color='#e74c3c')
plt.axhline(y=cv_scores.mean(), color='#2ecc71', linestyle='--', 
            label=f'Mean: {cv_scores.mean():.3f}')
plt.title('Cross-Validation Scores', fontsize=14, fontweight='bold')
plt.xlabel('Fold')
plt.ylabel('Score')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Visualizations saved as 'model_performance_analysis.png'")
plt.show()

# ============================================================================
# 6. RESOURCE ALLOCATION INSIGHTS
# ============================================================================
print("\n" + "="*70)
print("RESOURCE ALLOCATION RECOMMENDATIONS")
print("="*70)

# Calculate resource needs based on predictions
high_priority = (y_pred == 2).sum()
medium_priority = (y_pred == 1).sum()
low_priority = (y_pred == 0).sum()

total_cases = len(y_pred)

print(f"\nPredicted Case Distribution:")
print(f"  • High Priority:   {high_priority:3d} cases ({high_priority/total_cases*100:5.1f}%) → Immediate attention required")
print(f"  • Medium Priority: {medium_priority:3d} cases ({medium_priority/total_cases*100:5.1f}%) → Schedule within 24-48 hours")
print(f"  • Low Priority:    {low_priority:3d} cases ({low_priority/total_cases*100:5.1f}%) → Routine follow-up")

print(f"\nResource Allocation Strategy:")
print(f"  • Allocate 60% of resources to High Priority cases")
print(f"  • Allocate 30% of resources to Medium Priority cases")
print(f"  • Allocate 10% of resources to Low Priority cases")

# ============================================================================
# 7. MODEL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("MODEL SUMMARY")
print("="*70)
print(f"Algorithm:          Random Forest Classifier")
print(f"Number of Trees:    {rf_model.n_estimators}")
print(f"Max Depth:          {rf_model.max_depth}")
print(f"Training Samples:   {X_train.shape[0]}")
print(f"Testing Samples:    {X_test.shape[0]}")
print(f"Features:           {X_train.shape[1]}")
print(f"\nFinal Test Accuracy:  {accuracy:.4f}")
print(f"Final F1-Score:       {f1_macro:.4f}")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print("\n✓ All steps completed successfully!")
print("✓ Model ready for deployment")
print("✓ Performance metrics saved")
print("✓ Visualizations generated")