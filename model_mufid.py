import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# 1. Chargement des données avancées
df = pd.read_csv('data/mufid_advanced_data.csv')

# 2. Sélection des variables prédictives (Features)
# On retire Client_ID et Churn (la cible)
features = ['Age', 'Anciennete_Mois', 'Solde_Actuel_FCFA', 
            'Variation_Solde_3M', 'Nb_Transactions_30J', 
            'Derniere_Activite_Jours', 'Utilise_App_Mobile', 'Incident_Paiement']

X = df[features]
y = df['Churn']

# 3. Séparation Entraînement / Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entraînement de l'algorithme
print("🧠 Entraînement de l'IA MUFID en cours...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Évaluation du modèle
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Précision du modèle : {accuracy * 100:.2f}%")
print("\n--- Rapport détaillé ---")
print(classification_report(y_test, y_pred))

# 6. Sauvegarde du modèle (Le "Cerveau") et des colonnes
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/mufid_churn_model.joblib')
joblib.dump(features, 'models/model_features.joblib')
print("\n📁 Modèle sauvegardé dans le dossier 'models/'")