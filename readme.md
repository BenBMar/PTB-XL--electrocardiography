
# Classification d'ECG Multi-Label avec Deep Learning (PTB-XL)

Ce projet implémente un pipeline complet de Deep Learning pour la classification automatique de pathologies cardiaques à partir d'électrocardiogrammes (ECG) à 12 dérivations.

Le modèle utilise le dataset **PTB-XL** et compare les performances d'une architecture récurrente (**BiLSTM**) face à une architecture convolutive résiduelle (**1D-ResNet18**). Le suivi des expériences (MLOps) est assuré par **MLflow** et **DagsHub**.

## 📋 Table des Matières
- [Aperçu du Projet](#aperçu-du-projet)
- [Dataset et Pré-traitement](#dataset-et-pré-traitement)
- [Architectures des Modèles](#architectures-des-modèles)
- [Résultats et Performances](#résultats-et-performances)
- [Installation et Utilisation](#installation-et-utilisation)
- [MLOps et Tracking](#mlops-et-tracking)

## 🏥 Aperçu du Projet
L'objectif est de prédire 5 "super-classes" de diagnostics cardiaques à partir de signaux bruts :
1.  **NORM** : ECG Normal
2.  **MI** : Infarctus du Myocarde
3.  **STTC** : Changements ST/T
4.  **CD** : Troubles de la conduction
5.  **HYP** : Hypertrophie

Il s'agit d'un problème de **classification multi-label** (un patient peut avoir plusieurs pathologies simultanément).

## 📊 Dataset et Pré-traitement
Nous utilisons le dataset [PTB-XL](https://physionet.org/content/ptb-xl/) (Version 1.0.1+).

*   **Entrée :** Signaux bruts de 10 secondes échantillonnés à 100Hz.
*   **Forme des données :** `(N_samples, 1000, 12)`
*   **Validation :** Utilisation de la colonne `strat_fold` recommandée par les auteurs (Folds 1-8: Train, 9: Val, 10: Test).

**Pipeline de traitement :**
1.  Chargement des signaux via `wfdb`.
2.  Agrégation des codes SCP en 5 super-classes.
3.  Binarisation des labels (Multi-Hot Encoding).
4.  **Normalisation Z-Score** : Standardisation des signaux (Mean=0, Std=1) pour accélérer la convergence.

## 🧠 Architectures des Modèles

Deux architectures ont été implémentées et comparées :

### 1. LSTM Bidirectionnel (Baseline)
*   Couche `Bidirectional(LSTM)` pour capturer les dépendances temporelles dans les deux sens.
*   Couches `Dense` et `Dropout` pour la régularisation.
*   *Observation :* Converge plus lentement et plafonne autour de 0.81 AUC.

### 2. ResNet18-1D (State-of-the-Art)
*   Implémentation personnalisée de **ResNet18** adaptée aux séries temporelles (Conv1D).
*   Utilisation de **Blocs Résiduels** (Skip Connections) pour permettre un entraînement profond sans perte de gradient.
*   `GlobalAveragePooling1D` en sortie pour gérer l'invariance temporelle.
*   *Observation :* Performance nettement supérieure, capturant mieux la morphologie des ondes P-QRS-T.

## 📈 Résultats et Performances

Les métriques sont suivies via MLflow. Voici un résumé des meilleures configurations :

| Modèle | Learning Rate | Batch Size | Test AUC (ROC) | Observation |
| :--- | :--- | :--- | :--- | :--- |
| **BiLSTM (128 units)** | 0.0001 | 128 | 0.8098 | Bon apprentissage, mais limité sur les signaux complexes. |
| **ResNet18-1D** | 0.001 | 64 | **0.9144** | **Meilleur Modèle.** Excellente généralisation. |

**Points clés :**
*   Le **ResNet18** surpasse le LSTM de +10% en AUC.
*   Le rappel (Recall) sur la classe critique **MI (Infarctus)** est significativement amélioré avec le ResNet.

## 🛠 Installation et Utilisation

Le projet est conçu pour tourner sur Kaggle ou en local avec GPU.

### Pré-requis
```bash
pip install tensorflow pandas numpy wfdb mlflow scikit-learn seaborn matplotlib
```

### Configuration MLOps (DagsHub)
Pour logger les résultats, configurez les variables d'environnement ou les Secrets Kaggle :
*   `MLFLOW_TRACKING_USERNAME`
*   `MLFLOW_TRACKING_PASSWORD`
*   URI DagsHub : `https://dagshub.com/<votre-user>/<votre-repo>.mlflow`

### Lancer l'entraînement
Le script principal inclut :
1.  Chargement des données.
2.  Définition de l'architecture (fonction `ResNet18_1D`).
3.  Boucle d'entraînement avec `EarlyStopping` et `ReduceLROnPlateau`.
4.  Logging automatique vers DagsHub.

## 🚀 MLOps et Tracking
Ce projet utilise **MLflow** connecté à **DagsHub** pour :
*   Comparer les hyperparamètres (Learning Rate, Batch Size, Architecture).
*   Stocker les courbes de perte (Loss) et de précision (Accuracy).
*   Sauvegarder les métriques finales sur le jeu de test.

---

**Auteurs :**
- **Étudiant 1 :** Marouane
- **Étudiant 2 :** Imad

**Crédits Dataset :** Wagner et al. (PhysioNet)