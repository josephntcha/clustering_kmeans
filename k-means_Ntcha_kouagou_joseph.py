
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

df = pd.read_csv('customers.csv')

print("=" * 60)
print("ÉTAPE 1 : EXPLORATION DES DONNÉES")
print("=" * 60)
print(f"\nNombre de lignes    : {df.shape[0]}")
print(f"Nombre de colonnes  : {df.shape[1]}")
print(f"\nAperçu des données :")
print(df.head(10))
print(f"\nStatistiques descriptives :")
print(df.describe())
print(f"\nValeurs manquantes :")
print(df.isnull().sum())


print("\n" + "=" * 60)
print("ÉTAPE 2 : PRÉPARATION ET NORMALISATION")
print("=" * 60)

# Sélection des features (variables d'entrée)
features = ['Age', 'AnnualIncome', 'SpendingScore', 'PurchaseFrequency']
X = df[features]

# NORMALISATION avec StandardScaler
# Pourquoi normaliser ?
# - AnnualIncome est en milliers (40000) et Age en dizaines (35)
# - Sans normalisation, K-means serait dominé par les grandes valeurs
# - StandardScaler transforme chaque colonne : moyenne=0, écart-type=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Données normalisées (5 premières lignes) :")
print(pd.DataFrame(X_scaled, columns=features).head())


print("\n" + "=" * 60)
print("ÉTAPE 3 : MÉTHODE DU COUDE")
print("=" * 60)

inerties = []
K_range = range(1, 11)

for k in K_range:
    kmeans_test = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_test.fit(X_scaled)
    inertie = kmeans_test.inertia_
    inerties.append(inertie)
    print(f"K={k} → Inertie = {inertie:.2f}")

# Visualisation de la courbe du coude
plt.figure(figsize=(8, 5))
plt.plot(K_range, inerties, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Nombre de clusters (K)', fontsize=12)
plt.ylabel('Inertie', fontsize=12)
plt.title('Méthode du Coude — Choix du K optimal', fontsize=14)
plt.xticks(K_range)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('elbow_kmeans.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n→ Graphique sauvegardé : elbow_kmeans.png")


print("\n" + "=" * 60)
print("ÉTAPE 4 : APPLICATION K-MEANS (K=3)")
print("=" * 60)

K_OPTIMAL = 3

kmeans = KMeans(
    n_clusters=K_OPTIMAL,   # Nombre de clusters
    random_state=42,         # Graine aléatoire pour la reproductibilité
    n_init=10,               # Nombre d'initialisations différentes (prend la meilleure)
    max_iter=300             # Nombre max d'itérations
)

# Entraînement du modèle
kmeans.fit(X_scaled)

# Récupération des labels (cluster attribué à chaque point : 0, 1 ou 2)
labels = kmeans.labels_
df['Cluster_KMeans'] = labels

print(f"Clusters trouvés : {np.unique(labels)}")
print(f"\nRépartition des clients par cluster :")
print(df['Cluster_KMeans'].value_counts().sort_index())


print("\n" + "=" * 60)
print("ÉTAPE 5 : ÉVALUATION")
print("=" * 60)

silhouette = silhouette_score(X_scaled, labels)
davies_bouldin = davies_bouldin_score(X_scaled, labels)

print(f"Silhouette Score    : {silhouette:.4f}  (plus proche de 1 = mieux)")
print(f"Davies-Bouldin Score: {davies_bouldin:.4f}  (plus proche de 0 = mieux)")
print(f"Inertie finale      : {kmeans.inertia_:.2f}")

# =============================================================================
# ÉTAPE 6 : VISUALISATION DES CLUSTERS
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 6 : VISUALISATION")
print("=" * 60)

colors = ['#2196F3', '#4CAF50', '#FF9800']
cluster_names = ['Cluster 0', 'Cluster 1', 'Cluster 2']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Graphique 1 : Revenu vs Score de dépense
for cluster_id in range(K_OPTIMAL):
    mask = df['Cluster_KMeans'] == cluster_id
    axes[0].scatter(
        df[mask]['AnnualIncome'],
        df[mask]['SpendingScore'],
        c=colors[cluster_id],
        label=cluster_names[cluster_id],
        alpha=0.7, s=60
    )
axes[0].set_xlabel('Revenu Annuel (FCFA)', fontsize=11)
axes[0].set_ylabel('Score de Dépense', fontsize=11)
axes[0].set_title('Clusters K-Means : Revenu vs Dépense', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Graphique 2 : Âge vs Fréquence d'achat
for cluster_id in range(K_OPTIMAL):
    mask = df['Cluster_KMeans'] == cluster_id
    axes[1].scatter(
        df[mask]['Age'],
        df[mask]['PurchaseFrequency'],
        c=colors[cluster_id],
        label=cluster_names[cluster_id],
        alpha=0.7, s=60
    )
axes[1].set_xlabel('Âge', fontsize=11)
axes[1].set_ylabel('Fréquence d\'achat', fontsize=11)
axes[1].set_title('Clusters K-Means : Âge vs Fréquence', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clusters_kmeans.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ Graphique sauvegardé : clusters_kmeans.png")

# =============================================================================
# ÉTAPE 7 : ANALYSE DES CLUSTERS
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 7 : PROFIL DE CHAQUE CLUSTER")
print("=" * 60)

profil = df.groupby('Cluster_KMeans')[features].mean().round(2)
print(profil)

# Graphique profil moyen
fig, ax = plt.subplots(figsize=(10, 5))
profil_norm = (profil - profil.min()) / (profil.max() - profil.min())
x = np.arange(len(features))
width = 0.25

for i, cluster_id in enumerate(range(K_OPTIMAL)):
    ax.bar(x + i * width, profil_norm.iloc[cluster_id],
           width, label=f'Cluster {cluster_id}', color=colors[i], alpha=0.85)

ax.set_xticks(x + width)
ax.set_xticklabels(features, fontsize=10)
ax.set_ylabel('Valeur normalisée (0-1)', fontsize=11)
ax.set_title('Profil moyen par Cluster (normalisé)', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('profil_kmeans.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ Graphique sauvegardé : profil_kmeans.png")

print("\n✅ K-Means terminé avec succès !")
print(f"   Silhouette Score : {silhouette:.4f}")
print(f"   Davies-Bouldin   : {davies_bouldin:.4f}")