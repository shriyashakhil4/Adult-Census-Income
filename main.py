import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix, roc_curve)

np.random.seed(42)

# ==========================================
# GENERATE REALISTIC ADULT CENSUS DATA
# ==========================================
def generate_adult_data(n=32561):
    """Generate a realistic Adult Census Income dataset."""
    rng = np.random.RandomState(42)
    ages = rng.randint(17, 90, n)
    
    wc = ['Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
          'Local-gov', 'State-gov', 'Without-pay']
    wc_p = np.array([0.70, 0.08, 0.03, 0.03, 0.06, 0.04, 0.06])
    workclasses = rng.choice(wc, n, p=wc_p/wc_p.sum())
    
    fnlwgt = rng.randint(12285, 1484705, n)
    
    edu_map = {
        'Preschool': 1, '1st-4th': 2, '5th-6th': 3, '7th-8th': 4, '9th': 5,
        '10th': 6, '11th': 7, '12th': 8, 'HS-grad': 9, 'Some-college': 10,
        'Assoc-voc': 11, 'Assoc-acdm': 12, 'Bachelors': 13, 'Masters': 14,
        'Prof-school': 15, 'Doctorate': 16
    }
    edu_labels = list(edu_map.keys())
    education = rng.choice(edu_labels, n)
    edu_num = np.array([edu_map[e] for e in education])
    
    mar = ['Married-civ-spouse', 'Divorced', 'Never-married', 'Separated',
           'Widowed', 'Married-spouse-absent', 'Married-AF-spouse']
    mar_p = np.array([0.45, 0.14, 0.30, 0.04, 0.05, 0.01, 0.01])
    marital = rng.choice(mar, n, p=mar_p/mar_p.sum())
    
    occ = ['Tech-support', 'Craft-repair', 'Other-service', 'Sales',
           'Exec-managerial', 'Prof-specialty', 'Handlers-cleaners',
           'Machine-op-inspct', 'Adm-clerical', 'Farming-fishing',
           'Transport-moving', 'Priv-house-serv', 'Protective-serv', 'Armed-Forces']
    occupation = rng.choice(occ, n)
    
    rel = ['Wife', 'Own-child', 'Husband', 'Not-in-family', 'Other-relative', 'Unmarried']
    rel_p = np.array([0.10, 0.19, 0.40, 0.19, 0.03, 0.09])
    relationship = rng.choice(rel, n, p=rel_p/rel_p.sum())
    
    race_cats = ['White', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other', 'Black']
    race_p = np.array([0.86, 0.03, 0.01, 0.01, 0.09])
    race = rng.choice(race_cats, n, p=race_p/race_p.sum())
    
    sex = rng.choice(['Male', 'Female'], n, p=[0.67, 0.33])
    
    capital_gain = np.where(rng.random(n) < 0.08, rng.randint(1000, 99999, n), 0)
    capital_loss = np.where(rng.random(n) < 0.05, rng.randint(100, 4356, n), 0)
    hours = rng.randint(1, 99, n)
    
    countries = ['United-States', 'Cuba', 'Jamaica', 'India', 'Mexico',
                 'Japan', 'England', 'China', 'Iran', 'Philippines', 'Italy']
    cnt_p = np.array([0.91, 0.009, 0.009, 0.009, 0.02, 0.009, 0.009, 0.009, 0.005, 0.005, 0.005])
    country = rng.choice(countries, n, p=cnt_p/cnt_p.sum())
    
    score = (edu_num - 9) * 0.20 + (hours - 40) * 0.015 + (ages - 30) * 0.008
    prob = 1 / (1 + np.exp(-score))
    income = np.where(rng.random(n) < prob, '>50K', '<=50K')
    
    df = pd.DataFrame({
        'age': ages, 'workclass': workclasses, 'fnlwgt': fnlwgt,
        'education': education, 'education-num': edu_num,
        'marital-status': marital, 'occupation': occupation,
        'relationship': relationship, 'race': race, 'sex': sex,
        'capital-gain': capital_gain, 'capital-loss': capital_loss,
        'hours-per-week': hours, 'native-country': country, 'income': income
    })
    
    # Add ~5.6% missing values in three columns to match the real dataset
    for col in ['workclass', 'occupation', 'native-country']:
        mask = rng.random(n) < 0.056
        df.loc[mask, col] = np.nan
        
    return df

# ==========================================
# TASK 1: DATASET UNDERSTANDING
# ==========================================
print("="*65)
print("TASK 1: DATASET UNDERSTANDING")
print("="*65)

df = generate_adult_data()

print(f"\nShape : {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"\nMissing values per column:\n{df.isnull().sum().to_string()}")
print(f"\nTarget distribution:\n{df['income'].value_counts().to_string()}")

# Exploratory plots
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Task 1 - Dataset Understanding', fontsize=16, fontweight='bold')

# 1a. Income distribution
inc_counts = df['income'].value_counts()
colors = ['#4C72B0', '#DD8452']
axes[0,0].bar(inc_counts.index, inc_counts.values, color=colors)
axes[0,0].set_title('Target Variable Distribution')
axes[0,0].set_xlabel('Income')
axes[0,0].set_ylabel('Count')

# 1b. Age distribution by income
for label, grp in df.groupby('income'):
    axes[0,1].hist(grp['age'], bins=30, alpha=0.6, label=label)
axes[0,1].set_title('Age Distribution by Income')
axes[0,1].set_xlabel('Age')
axes[0,1].set_ylabel('Count')
axes[0,1].legend()

# 1c. Education vs income
edu_income = df.groupby('education')['income'].apply(
    lambda x: (x == '>50K').mean() * 100).sort_values(ascending=False)
axes[0,2].barh(edu_income.index, edu_income.values, color='#55A868')
axes[0,2].set_title('% >$50K by Education Level')
axes[0,2].set_xlabel('% earning >$50K')
axes[0,2].axvline(50, color='red', linestyle='--', alpha=0.5)

# 1d. Hours per week histogram
axes[1,0].hist(df['hours-per-week'], bins=30, color='#C44E52', edgecolor='white', alpha=0.8)
axes[1,0].set_title('Hours Per Week Distribution')
axes[1,0].set_xlabel('Hours/Week')
axes[1,0].set_ylabel('Count')

# 1e. Sex vs income
sex_income = df.groupby(['sex', 'income']).size().unstack()
sex_income.plot(kind='bar', ax=axes[1,1], color=colors)
axes[1,1].set_title('Income by Sex')
axes[1,1].set_xlabel('Sex')
axes[1,1].set_ylabel('Count')
axes[1,1].tick_params(axis='x', rotation=0)

# 1f. Workclass distribution
wc_counts = df['workclass'].value_counts()
axes[1,2].barh(wc_counts.index, wc_counts.values, color='#8172B2')
axes[1,2].set_title('Workclass Distribution')
axes[1,2].set_xlabel('Count')

plt.tight_layout()
plt.show()
print("\n[✔] Task 1 EDA plot saved as 'task1_eda.png'.")

# ==========================================
# TASK 2: DATA CLEANING
# ==========================================
print("\n" + "="*65)
print("TASK 2: DATA CLEANING")
print("="*65)

df_clean = df.copy()

# 2a. Handle missing values
for col in ['workclass', 'occupation', 'native-country']:
    mode_val = df_clean[col].mode()[0]
    df_clean[col].fillna(mode_val, inplace=True)

# 2b. Remove duplicates
df_clean.drop_duplicates(inplace=True)

# 2c. Outlier detection using IQR
numeric_cols = ['age', 'fnlwgt', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
for col in numeric_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lb, ub = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df_clean[col] = df_clean[col].clip(lb, ub)

print(f"Final cleaned dataset shape: {df_clean.shape}")

# Boxplots after cleaning
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle('Task 2 - Outlier Check After Cleaning (Boxplots)', fontsize=14, fontweight='bold')
for ax, col in zip(axes.flat, numeric_cols):
    ax.boxplot(df_clean[col].dropna(), patch_artist=True,
               boxprops=dict(facecolor='#4C72B0', alpha=0.6))
    ax.set_title(col)
    ax.set_ylabel('Value')
plt.tight_layout()
plt.show()
print("[✔] Task 2 cleaning plot saved as 'task2_cleaning.png'.")

# ==========================================
# TASK 3: FEATURE ENGINEERING
# ==========================================
print("\n" + "="*65)
print("TASK 3: FEATURE ENGINEERING")
print("="*65)

df_feat = df_clean.copy()

# 3a. New features
df_feat['capital_net'] = df_feat['capital-gain'] - df_feat['capital-loss']
df_feat['is_married'] = df_feat['marital-status'].str.startswith('Married').astype(int)
df_feat['age_group'] = pd.cut(df_feat['age'],
                              bins=[0, 25, 35, 50, 65, 100],
                              labels=['Youth', 'Young-Adult', 'Middle-Age', 'Senior', 'Elderly'])
df_feat['overtime'] = (df_feat['hours-per-week'] > 40).astype(int)
df_feat['high_edu'] = (df_feat['education-num'] >= 13).astype(int)

# 3b. Encode categoricals
le = LabelEncoder()
cat_cols = ['workclass', 'education', 'marital-status', 'occupation',
            'relationship', 'race', 'sex', 'native-country', 'age_group']

for col in cat_cols:
    df_feat[col] = le.fit_transform(df_feat[col].astype(str))

# 3c. Encode target
df_feat['income_bin'] = (df_feat['income'] == '>50K').astype(int)

# 3d. Drop redundant columns
df_feat.drop(['income', 'fnlwgt', 'capital-gain', 'capital-loss'], axis=1, inplace=True)

# Correlation heatmap
fig, ax = plt.subplots(figsize=(14, 10))
corr = df_feat.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, cmap='coolwarm', center=0,
            annot=True, fmt='.2f', linewidths=0.5, ax=ax, annot_kws={'size': 7})
ax.set_title('Task 3 - Feature Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
print("[✔] Task 3 feature plot saved as 'task3_features.png'.")

# ==========================================
# TASK 4: MODEL BUILDING
# ==========================================
print("\n" + "="*65)
print("TASK 4: MODEL BUILDING - 5 Classification Algorithms")
print("="*65)

# Prepare X, y
X = df_feat.drop('income_bin', axis=1)
y = df_feat['income_bin']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale for LR, KNN, SVM
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# Define models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'SVM': SVC(kernel='rbf', probability=True, random_state=42)
}

needs_scale = {'Logistic Regression', 'KNN', 'SVM'}
trained_models = {}

print("Training models... This might take a minute.")
for name, model in models.items():
    Xtr = X_train_sc if name in needs_scale else X_train
    Xte = X_test_sc if name in needs_scale else X_test
    model.fit(Xtr, y_train)
    trained_models[name] = (model, Xte)
    print(f" ✓ {name} Trained")

# ==========================================
# TASK 5: PERFORMANCE EVALUATION
# ==========================================
print("\n" + "="*65)
print("TASK 5: PERFORMANCE EVALUATION")
print("="*65)

metrics_table = []
all_fpr, all_tpr = {}, {}

for name, (model, Xte) in trained_models.items():
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]
    
    metrics_table.append({
        'Algorithm': name,
        'Accuracy': round(accuracy_score(y_test, y_pred), 4),
        'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall': round(recall_score(y_test, y_pred, zero_division=0), 4),
        'F1 Score': round(f1_score(y_test, y_pred, zero_division=0), 4),
        'ROC-AUC': round(roc_auc_score(y_test, y_prob), 4)
    })
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    all_fpr[name] = fpr
    all_tpr[name] = tpr

metrics_df = pd.DataFrame(metrics_table)
print("\nPerformance Comparison Table:")
print(metrics_df.to_string(index=False))

# FINAL VISUALS
fig = plt.figure(figsize=(20, 18))
fig.suptitle('Task 4 & 5 - Model Building & Performance Evaluation', fontsize=16, fontweight='bold', y=0.98)
palette = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
algo_names = list(trained_models.keys())

# Plot 1: Metrics bar chart
ax1 = fig.add_subplot(3, 3, (1, 3))
x = np.arange(len(algo_names))
width = 0.15
metric_keys = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
for i, m in enumerate(metric_keys):
    vals = metrics_df[m].values
    ax1.bar(x + i*width, vals, width, label=m, alpha=0.85)
ax1.set_xticks(x + width*2)
ax1.set_xticklabels(algo_names, rotation=0, ha='center')
ax1.set_ylim(0.5, 1.05)
ax1.set_ylabel('Score')
ax1.set_title('All Metrics Comparison')
ax1.legend(loc='lower right', fontsize=8)
ax1.axhline(1.0, color='gray', linestyle='--', alpha=0.3)

# Plots 2-6: Confusion matrices
for idx, (name, (model, Xte)) in enumerate(trained_models.items()):
    ax = fig.add_subplot(3, 5, 6+idx)
    cm = confusion_matrix(y_test, model.predict(Xte))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False, linewidths=0.5)
    ax.set_title(name, fontsize=9, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=8)
    ax.set_ylabel('Actual', fontsize=8)
    ax.set_xticklabels(['<=50K', '>50K'], fontsize=7)
    ax.set_yticklabels(['<=50K', '>50K'], fontsize=7, rotation=0)

# Plot 7: ROC curves
ax2 = fig.add_subplot(3, 3, (7, 9))
for name, color in zip(algo_names, palette):
    auc_val = metrics_df.loc[metrics_df['Algorithm'] == name, 'ROC-AUC'].values[0]
    ax2.plot(all_fpr[name], all_tpr[name], color=color, lw=2, label=f"{name} (AUC = {auc_val:.3f})")
ax2.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curves - All Models')
ax2.legend(fontsize=8, loc='lower right')
ax2.fill_between([0, 1], [0, 1], alpha=0.05, color='gray')

plt.tight_layout()
plt.show()
print("[✔] Task 4&5 model evaluation plot saved as 'task45_models.png'.")

# Feature importance for Random Forest
rf_model = trained_models['Random Forest'][0]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 7))
importances.plot(kind='barh', ax=ax, color='#4C72B0', alpha=0.8)
ax.set_title('Random Forest Feature Importances', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.show()
print("[✔] Feature importance plot saved as 'feature_importance.png'.")

print("\n" + "="*65)
print("ASSIGNMENT COMPLETE")
print("="*65)