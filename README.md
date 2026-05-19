# Projet : Clustering K-Means & HClust

> **Big Data & Intelligence Artificielle**  
> Auteur : N'TCHA Kouagou Joseph | Mai 2026

---

## 📌 Description du projet

Ce projet implémente et compare deux algorithmes de **clustering non supervisé** appliqués à un dataset de segmentation de clients :

- **K-Means** : algorithme itératif basé sur les centroïdes
- **HClust** : clustering hiérarchique agglomératif (méthode Ward)

L'objectif est d'identifier des groupes de clients aux comportements similaires à partir de 4 variables : âge, revenu annuel, score de dépense et fréquence d'achat.

---

## 📁 Structure du projet

```
TP2_clustering/
│
├── k-means_Ntcha_kouagou_joseph.py                       # Code K-Means avec explications détaillées
├── hclust_Ntcha_kouagou_joseph.py                        # Code HClust avec explications détaillées
├── customers.csv          # Dataset utilisé              (500 clients, 4 variables)
├── clustering K-means_rapport_Ntcha Kouagou Joseph.pdf    # Rapport complet modifiable
└── README.md              # Ce fichier
```

---

## 🗂️ Dataset

Le dataset `customers.csv` contient **500 transactions** de clients avec les variables suivantes :

| Variable | Description |
|---|---|
| `Age` | Âge du client (années) |
| `AnnualIncome` | Revenu annuel |
| `SpendingScore` | Score de dépense (0 à 100) |
| `PurchaseFrequency` | Nombre d'achats par mois |

---

## ⚙️ Prérequis

- Python 3.8 ou supérieur
- Les bibliothèques suivantes :

```bash
pip install scikit-learn pandas numpy matplotlib seaborn scipy
```

---

## 🚀 Exécution

**Étape 1 — Se placer dans le dossier du projet**

```bash
cd chemin/vers/votre/dossier
```

**Étape 2 — Installer les bibliothèques**

```bash
pip install scikit-learn pandas numpy matplotlib seaborn scipy
```

**Étape 3 — Exécuter le K-Means**

```bash
python k-means_Ntcha_kouagou_joseph.py
```

**Étape 4 — Exécuter le HClust**

```bash
python hclust_Ntcha_kouagou_joseph.py
```


## 🛠️ Technologies utilisées

| Outil | Rôle |
|---|---|
| `pandas` | Chargement et manipulation des données |
| `numpy` | Calculs mathématiques |
| `scikit-learn` | Algorithmes K-Means et HClust |
| `scipy` | Dendrogramme et linkage |
| `matplotlib` / `seaborn` | Visualisations |

---

## 👤 Auteur

**N'TCHA Kouagou Joseph**  
Master Génie Logiciel — IFRI  