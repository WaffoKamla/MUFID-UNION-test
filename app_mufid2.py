import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# 1. CHARGEMENT DES COMPOSANTS IA
model = joblib.load('models/mufid_churn_model.joblib')
features = joblib.load('models/model_features.joblib')

st.set_page_config(page_title="MUFID - Intelligence Client", layout="wide")

st.title("🛡️ MUFID UNION : Système de Prévention de l'Attrition")
st.markdown("Ce système utilise l'IA pour détecter les signaux faibles de départ des membres.")

# 2. CHARGEMENT DES DONNÉES POUR LES STATS
df = pd.read_csv('data/mufid_advanced_data.csv')

# --- SECTION 1 : VUE D'ENSEMBLE ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Membres Analysés", len(df))
col2.metric("Risque Moyen", f"{df['Churn'].mean()*100:.1f}%")
col3.metric("Solde Moyen (FCFA)", f"{df['Solde_Actuel_FCFA'].mean():,.0f}")
col4.metric("Inactivité > 30j", len(df[df['Derniere_Activite_Jours'] > 30]))

# --- SECTION 2 : SIMULATEUR DE RISQUE INDIVIDUEL ---
st.divider()
st.subheader("🔍 Simulateur de Risque en Temps Réel")
st.info("Modifiez les paramètres ci-dessous pour voir comment l'IA évalue le risque pour ce profil.")

with st.container():
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Âge du membre", 18, 90, 35)
    anc = c2.number_input("Ancienneté (Mois)", 1, 300, 24)
    solde = c3.number_input("Solde Actuel (FCFA)", 0, 10000000, 250000)
    var_solde = c4.slider("Variation Solde (3 derniers mois %)", -1.0, 1.0, -0.1)

    c5, c6, c7, c8 = st.columns(4)
    nb_trans = c5.number_input("Transactions (30j)", 0, 100, 5)
    recency = c6.number_input("Dernière activité (Jours)", 0, 365, 10)
    app = c7.selectbox("Utilise App Mobile ?", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")
    incident = c8.selectbox("Incident de Paiement ?", [0, 1], format_func=lambda x: "Oui" if x==1 else "Non")

# Prédiction
input_data = pd.DataFrame([[age, anc, solde, var_solde, nb_trans, recency, app, incident]], columns=features)
prediction_proba = model.predict_proba(input_data)[0][1]
prediction = model.predict(input_data)[0]

st.write(f"### Score de risque : `{prediction_proba*100:.1f}%`")

if prediction == 1:
    st.error("🚨 ALERTE : Risque de départ critique détecté. Une action commerciale est recommandée.")
else:
    st.success("✅ PROFIL STABLE : Le membre présente une faible probabilité de départ.")

# --- SECTION 3 : VISUALISATION COMPORTEMENTALE ---
st.divider()
st.subheader("📊 Analyse Comportementale Globale")
fig = px.scatter(df, x="Derniere_Activite_Jours", y="Variation_Solde_3M", 
                 color="Churn", size="Solde_Actuel_FCFA",
                 title="Relation Récence / Variation Solde / Churn",
                 color_continuous_scale='RdYlGn_r')
st.plotly_chart(fig, width='stretch')