# =============================================
# PROYEK DATA MINING - KLASIFIKASI DIABETES MELLITUS
# =============================================
# Judul: "Penerapan K-Fold Stratified Cross Validation dan SMOTE-ENN
#         dengan Optimasi Hyperparameter pada Klasifikasi Diabetes
#         Mellitus Menggunakan XGBoost"
#
# Dataset: Pima Indians Diabetes Dataset (768 data, 8 fitur)
# Sumber: National Institute of Diabetes and Digestive and Kidney Diseases
# =============================================

# %%
# =============================================
# 1. INSTALASI & IMPORT LIBRARY
# =============================================

# Jalankan cell ini terlebih dahulu untuk install library yang diperlukan
# !pip install xgboost imbalanced-learn

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (StratifiedKFold, GridSearchCV,
                                     cross_val_score, train_test_split)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve)
from imblearn.combine import SMOTEENN
from xgboost import XGBClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

# Pengaturan visualisasi
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 11

print("✅ Semua library berhasil diimpor!")

# %%
# =============================================
# 2. PENGAMBILAN DATA (DATA ACQUISITION)
# =============================================

print("=" * 60)
print("📥 TAHAP 1: PENGAMBILAN DATA")
print("=" * 60)

# Load dataset dari URL
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv(url, names=columns)

print(f"\n📊 Informasi Dataset:")
print(f"   Jumlah Data   : {df.shape[0]} baris")
print(f"   Jumlah Fitur  : {df.shape[1] - 1} fitur + 1 target")
print(f"   Kolom         : {list(df.columns)}")
print(f"\n📋 5 Data Pertama:")
df.head()

# %%
# Info dataset
print("\n📋 Tipe Data:")
print(df.dtypes)
print(f"\n📋 Info Dataset:")
df.info()

# %%
# =============================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================

print("=" * 60)
print("🔍 TAHAP 2: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

# %%
# 3.1 Statistik Deskriptif
print("\n📊 3.1 Statistik Deskriptif:")
df.describe().round(2)

# %%
# 3.2 Cek Missing Values
print("\n📊 3.2 Pengecekan Missing Values:")
missing = df.isnull().sum()
print(missing)
print(f"\nTotal missing values: {missing.sum()}")
print("Catatan: Meskipun tidak ada NaN, beberapa kolom memiliki nilai 0")
print("yang secara medis tidak mungkin (misal Glucose=0, BMI=0)")

# %%
# 3.3 Identifikasi Nilai 0 yang Seharusnya Missing
zero_columns = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("\n📊 3.3 Jumlah Nilai 0 (Potensi Missing Values):")
print("-" * 45)
for col in zero_columns:
    zero_count = (df[col] == 0).sum()
    pct = zero_count / len(df) * 100
    print(f"   {col:30s}: {zero_count:3d} ({pct:.1f}%)")

# %%
# 3.4 Distribusi Kelas Target
print("\n📊 3.4 Distribusi Kelas Target (Outcome):")
print("-" * 45)
class_counts = df['Outcome'].value_counts()
print(f"   Non-Diabetes (0) : {class_counts[0]} ({class_counts[0]/len(df)*100:.1f}%)")
print(f"   Diabetes (1)     : {class_counts[1]} ({class_counts[1]/len(df)*100:.1f}%)")
print(f"   Rasio            : {class_counts[0]/class_counts[1]:.2f} : 1")
print("\n⚠️  Data tidak seimbang! Kelas Non-Diabetes lebih banyak.")
print("    Solusi: Akan diterapkan SMOTE-ENN pada tahap preprocessing.")

# Visualisasi distribusi kelas
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = ['#2ecc71', '#e74c3c']
labels = ['Non-Diabetes (0)', 'Diabetes (1)']

# Pie chart
wedges, texts, autotexts = axes[0].pie(
    class_counts.values, labels=labels, colors=colors,
    autopct='%1.1f%%', startangle=90, explode=(0.05, 0.05),
    textprops={'fontsize': 12, 'fontweight': 'bold'}
)
axes[0].set_title('Distribusi Kelas Target', fontsize=14, fontweight='bold')

# Bar chart
bars = axes[1].bar(labels, class_counts.values, color=colors, edgecolor='white', linewidth=2)
axes[1].set_title('Jumlah Data per Kelas', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Jumlah', fontsize=12)
for bar, val in zip(bars, class_counts.values):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 5,
                 str(val), ha='center', va='bottom', fontweight='bold', fontsize=13)

plt.tight_layout()
plt.savefig('distribusi_kelas.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# 3.5 Distribusi Setiap Fitur
print("\n📊 3.5 Distribusi Setiap Fitur:")

features = columns[:-1]
fig, axes = plt.subplots(2, 4, figsize=(22, 10))

for i, feature in enumerate(features):
    row, col = i // 4, i % 4
    sns.histplot(data=df, x=feature, hue='Outcome', kde=True,
                 ax=axes[row][col], palette=colors, alpha=0.6)
    axes[row][col].set_title(f'Distribusi {feature}', fontsize=12, fontweight='bold')
    axes[row][col].legend(['Non-Diabetes', 'Diabetes'])

plt.suptitle('Distribusi Fitur Berdasarkan Kelas Target', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('distribusi_fitur.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# 3.6 Heatmap Korelasi
print("\n📊 3.6 Heatmap Korelasi Antar Fitur:")

plt.figure(figsize=(12, 9))
correlation = df.corr()
mask = np.triu(np.ones_like(correlation, dtype=bool))
sns.heatmap(correlation, annot=True, cmap='RdYlBu_r', center=0,
            fmt='.2f', linewidths=0.5, mask=mask,
            square=True, cbar_kws={"shrink": 0.8})
plt.title('Heatmap Korelasi Antar Fitur', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('heatmap_korelasi.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n🔎 Insight Korelasi:")
print("   - Glucose memiliki korelasi tertinggi dengan Outcome (0.47)")
print("   - BMI juga berkorelasi cukup kuat dengan Outcome (0.29)")
print("   - Age dan Pregnancies saling berkorelasi (0.54)")

# %%
# 3.7 Boxplot untuk Deteksi Outlier
print("\n📊 3.7 Boxplot Deteksi Outlier:")

fig, axes = plt.subplots(2, 4, figsize=(22, 10))
box_colors = {'boxes': '#3498db', 'whiskers': '#2c3e50',
              'medians': '#e74c3c', 'caps': '#2c3e50'}

for i, feature in enumerate(features):
    row, col = i // 4, i % 4
    sns.boxplot(data=df, y=feature, x='Outcome', palette=colors, ax=axes[row][col])
    axes[row][col].set_title(f'Boxplot {feature}', fontsize=12, fontweight='bold')
    axes[row][col].set_xticklabels(['Non-Diabetes', 'Diabetes'])

plt.suptitle('Boxplot Setiap Fitur Berdasarkan Kelas', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('boxplot_outlier.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# =============================================
# 4. PREPROCESSING
# =============================================

print("\n" + "=" * 60)
print("🧹 TAHAP 3: PREPROCESSING")
print("=" * 60)

# %%
# 4.1 Mengganti Nilai 0 dengan Median
print("\n📊 4.1 Penanganan Missing Values (Nilai 0 → Median):")
print("-" * 55)

df_clean = df.copy()
for col in zero_columns:
    median_val = df_clean[col].replace(0, np.nan).median()
    count_zero = (df_clean[col] == 0).sum()
    df_clean[col] = df_clean[col].replace(0, median_val)
    print(f"   {col:25s}: {count_zero:3d} nilai 0 → diganti median ({median_val:.2f})")

print("\n✅ Missing values berhasil ditangani!")

# Verifikasi
print(f"\nVerifikasi - Jumlah nilai 0 setelah penanganan:")
for col in zero_columns:
    print(f"   {col:25s}: {(df_clean[col] == 0).sum()}")

# %%
# 4.2 Pisahkan Fitur dan Target
print("\n📊 4.2 Pemisahan Fitur (X) dan Target (y):")

X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

print(f"   Ukuran X (fitur)  : {X.shape}")
print(f"   Ukuran y (target) : {y.shape}")

# %%
# 4.3 Standardisasi Fitur
print("\n📊 4.3 Standardisasi Fitur (StandardScaler):")

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("\n   Statistik SEBELUM Standardisasi:")
print(f"   Mean (rata-rata)    : {X.mean().mean():.2f}")
print(f"   Std (standar deviasi): {X.std().mean():.2f}")

print("\n   Statistik SESUDAH Standardisasi:")
print(f"   Mean (rata-rata)    : {X_scaled.mean().mean():.4f} (≈ 0)")
print(f"   Std (standar deviasi): {X_scaled.std().mean():.4f} (≈ 1)")

print("\n✅ Standardisasi berhasil! Data telah dinormalisasi.")

# %%
# 4.4 SMOTE-ENN (Penanganan Ketidakseimbangan Data)
print("\n📊 4.4 Penerapan SMOTE-ENN:")
print("-" * 55)

print(f"\n   Distribusi SEBELUM SMOTE-ENN:")
print(f"   ├── Non-Diabetes (0) : {(y == 0).sum()} ({(y == 0).mean()*100:.1f}%)")
print(f"   ├── Diabetes (1)     : {(y == 1).sum()} ({(y == 1).mean()*100:.1f}%)")
print(f"   └── Total            : {len(y)}")

smote_enn = SMOTEENN(random_state=42)
X_resampled, y_resampled = smote_enn.fit_resample(X_scaled, y)

print(f"\n   Distribusi SESUDAH SMOTE-ENN:")
print(f"   ├── Non-Diabetes (0) : {(y_resampled == 0).sum()} ({(y_resampled == 0).mean()*100:.1f}%)")
print(f"   ├── Diabetes (1)     : {(y_resampled == 1).sum()} ({(y_resampled == 1).mean()*100:.1f}%)")
print(f"   └── Total            : {len(y_resampled)}")

print("\n✅ SMOTE-ENN berhasil diterapkan!")
print("   SMOTE: Menambahkan data sintetis untuk kelas minoritas")
print("   ENN: Membersihkan data noise di area perbatasan antar kelas")

# Visualisasi sebelum vs sesudah SMOTE-ENN
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Sebelum
before_counts = [int((y == 0).sum()), int((y == 1).sum())]
bars1 = axes[0].bar(labels, before_counts, color=colors, edgecolor='white', linewidth=2)
axes[0].set_title('SEBELUM SMOTE-ENN', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Jumlah Data', fontsize=12)
for bar, val in zip(bars1, before_counts):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 3,
                 str(val), ha='center', va='bottom', fontweight='bold', fontsize=13)

# Sesudah
after_counts = [int((y_resampled == 0).sum()), int((y_resampled == 1).sum())]
bars2 = axes[1].bar(labels, after_counts, color=colors, edgecolor='white', linewidth=2)
axes[1].set_title('SESUDAH SMOTE-ENN', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Jumlah Data', fontsize=12)
for bar, val in zip(bars2, after_counts):
    axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 3,
                 str(val), ha='center', va='bottom', fontweight='bold', fontsize=13)

plt.suptitle('Perbandingan Distribusi Kelas Sebelum vs Sesudah SMOTE-ENN',
             fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('smote_enn_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# =============================================
# 5. MODELLING - XGBoost
# =============================================

print("\n" + "=" * 60)
print("🤖 TAHAP 4: MODELLING (XGBoost)")
print("=" * 60)

# %%
# 5.1 K-Fold Stratified Cross Validation (Baseline)
print("\n📊 5.1 K-Fold Stratified Cross Validation (K=5) - BASELINE")
print("-" * 55)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Model XGBoost Baseline (parameter default)
xgb_baseline = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

# Cross validation
cv_scores_baseline = cross_val_score(
    xgb_baseline, X_resampled, y_resampled,
    cv=skf, scoring='accuracy'
)

print("\n   Hasil Cross Validation - XGBoost BASELINE:")
print("   " + "-" * 35)
for i, score in enumerate(cv_scores_baseline):
    print(f"   │ Fold {i+1} : Akurasi = {score:.4f} ({score*100:.2f}%)")
print("   " + "-" * 35)
print(f"   │ Mean    : {cv_scores_baseline.mean():.4f} ({cv_scores_baseline.mean()*100:.2f}%)")
print(f"   │ Std     : {cv_scores_baseline.std():.4f}")
print("   " + "-" * 35)

# Visualisasi CV Scores Baseline
plt.figure(figsize=(10, 6))
fold_labels = [f'Fold {i+1}' for i in range(5)]
bar_colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

bars = plt.bar(fold_labels, cv_scores_baseline, color=bar_colors,
               edgecolor='white', linewidth=2, alpha=0.85)
plt.axhline(y=cv_scores_baseline.mean(), color='red', linestyle='--',
            linewidth=2, label=f'Mean = {cv_scores_baseline.mean():.4f}')
plt.ylim(min(cv_scores_baseline) - 0.05, max(cv_scores_baseline) + 0.05)
plt.title('Akurasi per Fold - XGBoost Baseline\n(K-Fold Stratified Cross Validation, K=5)',
          fontsize=14, fontweight='bold')
plt.ylabel('Akurasi', fontsize=12)
plt.legend(fontsize=12)

for bar, score in zip(bars, cv_scores_baseline):
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.003,
             f'{score:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

plt.tight_layout()
plt.savefig('cv_baseline.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# 5.2 Optimasi Hyperparameter dengan GridSearchCV
print("\n📊 5.2 Optimasi Hyperparameter (GridSearchCV)")
print("-" * 55)
print("\n   Mencari kombinasi parameter terbaik...")
print("   (Proses ini mungkin memakan waktu beberapa menit)")

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'gamma': [0, 0.1, 0.2]
}

total_combinations = 1
for v in param_grid.values():
    total_combinations *= len(v)
print(f"   Total kombinasi parameter: {total_combinations}")

xgb_model = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

grid_search = GridSearchCV(
    estimator=xgb_model,
    param_grid=param_grid,
    cv=skf,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

grid_search.fit(X_resampled, y_resampled)

print(f"\n   ✅ Optimasi selesai!")
print(f"\n   Parameter Terbaik:")
print("   " + "-" * 35)
for param, value in grid_search.best_params_.items():
    print(f"   │ {param:20s}: {value}")
print("   " + "-" * 35)
print(f"   │ Best CV Accuracy   : {grid_search.best_score_:.4f} ({grid_search.best_score_*100:.2f}%)")
print("   " + "-" * 35)

# %%
# 5.3 Cross Validation dengan Model Terbaik (Optimized)
print("\n📊 5.3 K-Fold Stratified CV - XGBoost OPTIMIZED")
print("-" * 55)

best_model = grid_search.best_estimator_

cv_scores_optimized = cross_val_score(
    best_model, X_resampled, y_resampled,
    cv=skf, scoring='accuracy'
)

print("\n   Hasil Cross Validation - XGBoost OPTIMIZED:")
print("   " + "-" * 35)
for i, score in enumerate(cv_scores_optimized):
    print(f"   │ Fold {i+1} : Akurasi = {score:.4f} ({score*100:.2f}%)")
print("   " + "-" * 35)
print(f"   │ Mean    : {cv_scores_optimized.mean():.4f} ({cv_scores_optimized.mean()*100:.2f}%)")
print(f"   │ Std     : {cv_scores_optimized.std():.4f}")
print("   " + "-" * 35)

# Perbandingan
improvement = (cv_scores_optimized.mean() - cv_scores_baseline.mean()) * 100
print(f"\n   📈 Perbandingan Baseline vs Optimized:")
print(f"   │ Baseline  : {cv_scores_baseline.mean():.4f}")
print(f"   │ Optimized : {cv_scores_optimized.mean():.4f}")
print(f"   │ Peningkatan: {improvement:+.2f}%")

# Visualisasi perbandingan
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(5)
width = 0.35

bars1 = ax.bar(x - width/2, cv_scores_baseline, width,
               label=f'Baseline (Mean={cv_scores_baseline.mean():.4f})',
               color='#e74c3c', alpha=0.8, edgecolor='white', linewidth=2)
bars2 = ax.bar(x + width/2, cv_scores_optimized, width,
               label=f'Optimized (Mean={cv_scores_optimized.mean():.4f})',
               color='#2ecc71', alpha=0.8, edgecolor='white', linewidth=2)

ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Akurasi', fontsize=12)
ax.set_title('Perbandingan Akurasi per Fold: Baseline vs Optimized',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'Fold {i+1}' for i in range(5)])
ax.legend(fontsize=11)
ax.set_ylim(min(min(cv_scores_baseline), min(cv_scores_optimized)) - 0.05,
            max(max(cv_scores_baseline), max(cv_scores_optimized)) + 0.05)

plt.tight_layout()
plt.savefig('cv_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# =============================================
# 6. EVALUASI MODEL
# =============================================

print("\n" + "=" * 60)
print("📊 TAHAP 5: EVALUASI MODEL")
print("=" * 60)

# %%
# 6.1 Split data untuk evaluasi final
print("\n📊 6.1 Split Data (80% Train - 20% Test):")

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled,
    test_size=0.2,
    random_state=42,
    stratify=y_resampled
)

print(f"   Data Training : {X_train.shape[0]} sampel")
print(f"   Data Testing  : {X_test.shape[0]} sampel")

# Train model terbaik
best_model.fit(X_train, y_train)

# Prediksi
y_pred = best_model.predict(X_test)
y_pred_proba = best_model.predict_proba(X_test)[:, 1]

# %%
# 6.2 Metrik Evaluasi
print("\n📊 6.2 Metrik Evaluasi:")
print("-" * 55)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_pred_proba)

print(f"\n   ┌{'─'*40}┐")
print(f"   │ {'Metrik':<20s} │ {'Nilai':>8s} │ {'Persen':>6s} │")
print(f"   ├{'─'*40}┤")
print(f"   │ {'Accuracy':<20s} │ {accuracy:>8.4f} │ {accuracy*100:>5.2f}% │")
print(f"   │ {'Precision':<20s} │ {precision:>8.4f} │ {precision*100:>5.2f}% │")
print(f"   │ {'Recall':<20s} │ {recall:>8.4f} │ {recall*100:>5.2f}% │")
print(f"   │ {'F1-Score':<20s} │ {f1:>8.4f} │ {f1*100:>5.2f}% │")
print(f"   │ {'ROC-AUC':<20s} │ {roc_auc:>8.4f} │ {roc_auc*100:>5.2f}% │")
print(f"   └{'─'*40}┘")

# %%
# 6.3 Classification Report
print("\n📊 6.3 Classification Report:")
print("-" * 55)
print(classification_report(y_test, y_pred,
                            target_names=['Non-Diabetes', 'Diabetes']))

# %%
# 6.4 Confusion Matrix
print("\n📊 6.4 Confusion Matrix:")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Confusion matrix biasa
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Diabetes', 'Diabetes'],
            yticklabels=['Non-Diabetes', 'Diabetes'],
            ax=axes[0], annot_kws={'size': 16})
axes[0].set_title('Confusion Matrix (Jumlah)', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontsize=12)
axes[0].set_ylabel('True Label', fontsize=12)

# Confusion matrix persentase
cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Greens',
            xticklabels=['Non-Diabetes', 'Diabetes'],
            yticklabels=['Non-Diabetes', 'Diabetes'],
            ax=axes[1], annot_kws={'size': 16})
axes[1].set_title('Confusion Matrix (Persentase %)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontsize=12)
axes[1].set_ylabel('True Label', fontsize=12)

plt.suptitle('Confusion Matrix - XGBoost (Optimized)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\n   True Negative  (TN) : {cm[0][0]} - Non-Diabetes diprediksi benar")
print(f"   False Positive (FP) : {cm[0][1]} - Non-Diabetes diprediksi salah (sebagai Diabetes)")
print(f"   False Negative (FN) : {cm[1][0]} - Diabetes diprediksi salah (sebagai Non-Diabetes)")
print(f"   True Positive  (TP) : {cm[1][1]} - Diabetes diprediksi benar")

# %%
# 6.5 ROC Curve
print("\n📊 6.5 ROC Curve:")

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 7))
plt.plot(fpr, tpr, color='#3498db', lw=3,
         label=f'XGBoost Optimized (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--',
         label='Random Classifier (AUC = 0.5)')
plt.fill_between(fpr, tpr, alpha=0.15, color='#3498db')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontsize=12)
plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('ROC Curve - XGBoost (Optimized)', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# 6.6 Feature Importance
print("\n📊 6.6 Feature Importance (Fitur Paling Berpengaruh):")

importance = best_model.feature_importances_
feat_imp = pd.Series(importance, index=features).sort_values(ascending=True)

plt.figure(figsize=(10, 7))
bars = plt.barh(feat_imp.index, feat_imp.values, color=plt.cm.viridis(np.linspace(0.3, 0.9, 8)),
                edgecolor='white', linewidth=1.5)
plt.title('Feature Importance - XGBoost (Optimized)', fontsize=14, fontweight='bold')
plt.xlabel('Importance Score', fontsize=12)

for bar, val in zip(bars, feat_imp.values):
    plt.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2.,
             f'{val:.4f}', ha='left', va='center', fontweight='bold', fontsize=11)

plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n   Ranking Fitur Paling Berpengaruh:")
for rank, (feat, imp) in enumerate(feat_imp.sort_values(ascending=False).items(), 1):
    print(f"   {rank}. {feat:30s}: {imp:.4f}")

# %%
# 6.7 Visualisasi Ringkasan Semua Metrik
print("\n📊 6.7 Ringkasan Evaluasi Model:")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart metrik
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
metrics_values = [accuracy, precision, recall, f1, roc_auc]
bar_colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

bars = axes[0].bar(metrics_names, metrics_values, color=bar_colors,
                   edgecolor='white', linewidth=2, alpha=0.85)
axes[0].set_ylim(0.7, 1.05)
axes[0].set_title('Metrik Evaluasi Model XGBoost (Optimized)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Score', fontsize=12)
axes[0].axhline(y=0.9, color='gray', linestyle=':', alpha=0.5)

for bar, val in zip(bars, metrics_values):
    axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.008,
                 f'{val:.4f}\n({val*100:.1f}%)', ha='center', va='bottom',
                 fontweight='bold', fontsize=10)

# Perbandingan CV baseline vs optimized
cv_data = pd.DataFrame({
    'Baseline': cv_scores_baseline,
    'Optimized': cv_scores_optimized
}, index=[f'Fold {i+1}' for i in range(5)])

cv_data.plot(kind='bar', ax=axes[1], color=['#e74c3c', '#2ecc71'],
             edgecolor='white', linewidth=2, alpha=0.85)
axes[1].set_title('Perbandingan CV: Baseline vs Optimized', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Akurasi', fontsize=12)
axes[1].set_ylim(min(min(cv_scores_baseline), min(cv_scores_optimized)) - 0.05, 1.05)
axes[1].legend(fontsize=11)
axes[1].set_xticklabels([f'Fold {i+1}' for i in range(5)], rotation=0)

plt.suptitle('Ringkasan Evaluasi Model', fontsize=16, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('ringkasan_evaluasi.png', dpi=150, bbox_inches='tight')
plt.show()

# %%
# =============================================
# 7. SIMPAN MODEL DAN SCALER
# =============================================

print("\n" + "=" * 60)
print("💾 TAHAP 6: MENYIMPAN MODEL")
print("=" * 60)

# Retrain model terbaik dengan seluruh data resampled
best_model.fit(X_resampled, y_resampled)

# Simpan model dan scaler
joblib.dump(best_model, 'xgboost_diabetes_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n   ✅ Model berhasil disimpan!")
print("   📁 File yang dihasilkan:")
print("   ├── xgboost_diabetes_model.pkl (Model XGBoost terbaik)")
print("   └── scaler.pkl (StandardScaler untuk normalisasi input)")

print("\n" + "=" * 60)
print("🎉 PROSES DATA MINING SELESAI!")
print("=" * 60)
print(f"\n   Ringkasan Hasil:")
print(f"   ├── Model      : XGBoost (Optimized)")
print(f"   ├── Accuracy    : {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"   ├── Precision   : {precision:.4f} ({precision*100:.2f}%)")
print(f"   ├── Recall      : {recall:.4f} ({recall*100:.2f}%)")
print(f"   ├── F1-Score    : {f1:.4f} ({f1*100:.2f}%)")
print(f"   └── ROC-AUC     : {roc_auc:.4f} ({roc_auc*100:.2f}%)")

# %%
# =============================================
# 8. CONTOH PREDIKSI BARU
# =============================================

print("\n" + "=" * 60)
print("🔮 CONTOH PREDIKSI DATA BARU")
print("=" * 60)

# Contoh data pasien baru
contoh_data = pd.DataFrame({
    'Pregnancies': [2],
    'Glucose': [140],
    'BloodPressure': [80],
    'SkinThickness': [30],
    'Insulin': [150],
    'BMI': [33.5],
    'DiabetesPedigreeFunction': [0.5],
    'Age': [45]
})

print("\n   Data Pasien:")
for col in contoh_data.columns:
    print(f"   │ {col:30s}: {contoh_data[col].values[0]}")

# Standardisasi input
contoh_scaled = scaler.transform(contoh_data)

# Prediksi
prediksi = best_model.predict(contoh_scaled)
probabilitas = best_model.predict_proba(contoh_scaled)

print(f"\n   Hasil Prediksi:")
print(f"   ├── Kelas          : {'DIABETES' if prediksi[0] == 1 else 'NON-DIABETES'}")
print(f"   ├── Prob. Non-Diab : {probabilitas[0][0]*100:.2f}%")
print(f"   └── Prob. Diabetes : {probabilitas[0][1]*100:.2f}%")
