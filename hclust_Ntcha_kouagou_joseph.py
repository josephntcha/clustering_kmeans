

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist

# =============================================================================
# ÉTAPE 1 : CHARGEMENT DES DONNÉES
# =============================================================================

print("=" * 60)
print("ÉTAPE 1 : CHARGEMENT DES DONNÉES")
print("=" * 60)

df = pd.read_csv('customers.csv')
print(f"Données chargées : {df.shape[0]} lignes × {df.shape[1]} colonnes")
print(df.head())

# =============================================================================
# ÉTAPE 2 : NORMALISATION
# =============================================================================


print("\n" + "=" * 60)
print("ÉTAPE 2 : NORMALISATION DES DONNÉES")
print("=" * 60)

features = ['Age', 'AnnualIncome', 'SpendingScore', 'PurchaseFrequency']
X = df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Normalisation effectuée avec StandardScaler")

# =============================================================================
# ÉTAPE 3 : CALCUL DU LINKAGE ET DENDROGRAMME
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 3 : CALCUL DE LA HIÉRARCHIE (LINKAGE)")
print("=" * 60)

# On utilise la méthode 'ward' (recommandée en général)
Z = linkage(X_scaled, method='ward')
print(f"Matrice de linkage calculée : {Z.shape[0]} fusions effectuées")
print("(Chaque ligne = une fusion entre 2 clusters)")


plt.figure(figsize=(14, 6))
dendrogram(
    Z,
    truncate_mode='lastp',   # Affiche seulement les 30 dernières fusions
    p=30,
    leaf_rotation=90,
    leaf_font_size=9,
    show_contracted=True,
    color_threshold=6        # Ligne de coupe automatique à hauteur 6
)
plt.title('Dendrogramme — Clustering Hiérarchique (Ward)', fontsize=14)
plt.xlabel('Clients (groupes)', fontsize=12)
plt.ylabel('Distance de fusion', fontsize=12)
plt.axhline(y=6, color='red', linestyle='--', linewidth=2, label='Coupe suggérée (K=3)')
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('dendrogramme.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ Dendrogramme sauvegardé : dendrogramme.png")
print("→ La ligne rouge montre où on coupe pour obtenir 3 clusters")

# =============================================================================
# ÉTAPE 4 : APPLICATION DU CLUSTERING HIÉRARCHIQUE AVEC K=3
# =============================================================================


print("\n" + "=" * 60)
print("ÉTAPE 4 : APPLICATION HCLUST (K=3)")
print("=" * 60)

K_OPTIMAL = 3

hclust = AgglomerativeClustering(
    n_clusters=K_OPTIMAL,   # Nombre de clusters finaux
    metric='euclidean',      # Distance euclidienne entre les points
    linkage='ward'           # Méthode de fusion : Ward
)

# Entraînement et prédiction
labels = hclust.fit_predict(X_scaled)
df['Cluster_HClust'] = labels

print(f"Clusters trouvés : {np.unique(labels)}")
print(f"\nRépartition des clients par cluster :")
print(df['Cluster_HClust'].value_counts().sort_index())

# =============================================================================
# ÉTAPE 5 : ÉVALUATION
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 5 : ÉVALUATION DU MODÈLE")
print("=" * 60)

silhouette = silhouette_score(X_scaled, labels)
davies_bouldin = davies_bouldin_score(X_scaled, labels)

print(f"Silhouette Score     : {silhouette:.4f}  (plus proche de 1 = mieux)")
print(f"Davies-Bouldin Score : {davies_bouldin:.4f}  (plus proche de 0 = mieux)")

# Comparaison des méthodes de linkage
print("\n--- Comparaison des méthodes de linkage ---")
for method in ['ward', 'complete', 'average', 'single']:
    hc_temp = AgglomerativeClustering(n_clusters=3, metric='euclidean', linkage=method)
    l_temp = hc_temp.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, l_temp)
    print(f"  {method:10s} → Silhouette = {sil:.4f}")

# =============================================================================
# ÉTAPE 6 : VISUALISATION DES CLUSTERS
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 6 : VISUALISATION DES CLUSTERS")
print("=" * 60)

colors = ['#2196F3', '#4CAF50', '#FF9800']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Graphique 1 : Revenu vs Score de dépense
for cluster_id in range(K_OPTIMAL):
    mask = df['Cluster_HClust'] == cluster_id
    axes[0].scatter(
        df[mask]['AnnualIncome'],
        df[mask]['SpendingScore'],
        c=colors[cluster_id],
        label=f'Cluster {cluster_id}',
        alpha=0.7, s=60
    )
axes[0].set_xlabel('Revenu Annuel', fontsize=11)
axes[0].set_ylabel('Score de Dépense', fontsize=11)
axes[0].set_title('HClust : Revenu vs Dépense', fontsize=12)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Graphique 2 : Âge vs Fréquence d'achat
for cluster_id in range(K_OPTIMAL):
    mask = df['Cluster_HClust'] == cluster_id
    axes[1].scatter(
        df[mask]['Age'],
        df[mask]['PurchaseFrequency'],
        c=colors[cluster_id],
        label=f'Cluster {cluster_id}',
        alpha=0.7, s=60
    )
axes[1].set_xlabel('Âge', fontsize=11)
axes[1].set_ylabel('Fréquence d\'achat', fontsize=11)
axes[1].set_title('HClust : Âge vs Fréquence', fontsize=12)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('clusters_hclust.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ Graphique sauvegardé : clusters_hclust.png")

# =============================================================================
# ÉTAPE 7 : PROFIL DES CLUSTERS
# =============================================================================

print("\n" + "=" * 60)
print("ÉTAPE 7 : PROFIL DES CLUSTERS")
print("=" * 60)

profil = df.groupby('Cluster_HClust')[features].mean().round(2)
print(profil)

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
ax.set_title('Profil moyen par Cluster HClust (normalisé)', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('profil_hclust.png', dpi=150, bbox_inches='tight')
plt.close()
print("→ Graphique sauvegardé : profil_hclust.png")

print("\n✅ HClust terminé avec succès !")
print(f"   Silhouette Score : {silhouette:.4f}")
print(f"   Davies-Bouldin   : {davies_bouldin:.4f}")