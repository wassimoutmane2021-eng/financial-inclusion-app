import streamlit as st
import pandas as pd
import pickle
import os

# 1. Configuration
st.set_page_config(page_title="Prédiction Inclusion Financière", layout="wide")

# 2. Chargement des modèles
@st.cache_resource
def load_models():
    try:
        models_dir = "models"
        model = pickle.load(open(os.path.join(models_dir, "financial_inclusion_model.pkl"), "rb"))
        label_encoders = pickle.load(open(os.path.join(models_dir, "label_encoders.pkl"), "rb"))
        target_encoder = pickle.load(open(os.path.join(models_dir, "target_encoder.pkl"), "rb"))
        # st.success("✅ Modèles chargés avec succès")
        return model, label_encoders, target_encoder
    except Exception as e:
        # st.error(f"❌ Erreur de chargement: {e}")
        return None, None, None


model, label_encoders, target_encoder = load_models()
if model is None:
    st.stop()

# 3. Récupération de l'ordre des features
feature_order = getattr(model, 'feature_names_in_', None)
if feature_order is None:
    st.error("❌ Impossible de déterminer l'ordre des features. Vérifiez votre modèle.")
    st.stop()

# 4. Interface utilisateur
st.title("Prédiction d'Inclusion Financière")

# Description de l'application
st.markdown("""
Cette application prédit si une personne a accès à des services bancaires en fonction de plusieurs caractéristiques.
""")

# 5. Création du formulaire
with st.form("prediction_form"):
    st.subheader("Informations du répondant")

    # Sélection du pays
    country = st.selectbox(
        "Pays",
        ["Kenya", "Rwanda", "Tanzania", "Uganda"],
        index=0
    )

    # Année de la réponse
    year = st.slider(
        "Année",
        min_value=2016,
        max_value=2018,
        value=2016
    )

    # Type de localisation
    location_type = st.selectbox(
        "Type de localisation",
        ["Urban", "Rural"],
        index=0
    )

    # Accès au téléphone portable
    cellphone_access = st.checkbox(
        "Accès au téléphone portable",
        value=True
    )

    # Genre du répondant
    gender = st.radio(
        "Genre du répondant",
        ["Male", "Female"],
        index=0
    )

    # Âge du répondant
    age = st.slider(
        "Âge du répondant",
        min_value=18,
        max_value=100,
        value=30
    )

    # Taille du ménage
    household_size = st.slider(
        "Taille du ménage",
        min_value=1,
        max_value=10,
        value=4
    )

    # Statut marital
    marital_status = st.selectbox(
        "Statut marital",
        ["Single/No Legal Access", "Married/Legal Partnership", "Widowed", "Divorced/Separated", "No Legal Marriage"],
        index=0
    )

    # Relation avec le chef de ménage
    relationship_with_head = st.selectbox(
        "Relation avec le chef de ménage",
        ["Head of Household", "Spouse", "Child", "Other relative", "Other non-relatives", "Not recorded"],
        index=0
    )

    # Niveau d'éducation
    education_level = st.selectbox(
        "Niveau d'éducation",
        ["No formal education", "Primary education", "Secondary education", "Tertiary education", "Other"],
        index=0
    )

    # Type de travail
    job_type = st.selectbox(
        "Type de travail",
        ["Farming and Fishing", "Formally employed Government", "Formally employed Private", "Informally employed", "No Income", "Other Income", "Remittance Dependent", "Self-employed"],
        index=0
    )

    # Bouton de soumission
    submitted = st.form_submit_button("Prédire")

# 6. Traitement et prédiction
if submitted:
    st.markdown("---")
    st.subheader("⚙️ Traitement des données...")

    # Création du DataFrame avec TOUTES les colonnes dans le bon ordre
    input_data = pd.DataFrame({
        'country': [country],
        'year': [year],
        'location_type': [location_type],
        'cellphone_access': [int(cellphone_access)],
        'gender_of_respondent': [gender],
        'age_of_respondent': [age],
        'household_size': [household_size],
        'marital_status': [marital_status],
        'relationship_with_head': [relationship_with_head],
        'education_level': [education_level],
        'job_type': [job_type]
    })

    # Réorganisation FORCÉE selon l'ordre du modèle
    input_data = input_data[feature_order]

    # Fonction d'encodage sécurisée
    def safe_encode(value, encoder):
        try:
            return encoder.transform([str(value)])[0]
        except ValueError:
            # Si la valeur est inconnue, utiliser la première catégorie de l'encoder
            return encoder.transform([encoder.classes_[0]])[0]

    # Encodage des variables catégorielles
    try:
        for col in label_encoders:
            if col in input_data.columns:
                input_data[col] = input_data[col].apply(
                    lambda x: safe_encode(x, label_encoders[col])
                )

        # Prédiction
        prediction_proba = model.predict_proba(input_data)[0]
        prediction = model.predict(input_data)[0]
        confidence = max(prediction_proba) * 100

        # Affichage des résultats
        st.markdown("---")
        st.subheader("📊 Résultat de la prédiction")

        if prediction == 1:
            st.success(f"✅ **Oui** ({confidence:.1f}%) : Cette personne a probablement accès à des services bancaires.")
        else:
            st.warning(f"❌ **Non** ({confidence:.1f}%) : Cette personne n'a probablement pas accès à des services bancaires.")

        st.progress(confidence / 100)

        # Détails techniques
        with st.expander("🔍 Détails techniques"):
            st.write("**Probabilités:**", {i: f"{p*100:.2f}%" for i, p in enumerate(prediction_proba)})
            st.write("**Données d'entrée:**", input_data)

    except Exception as e:
        st.error(f"❌ Erreur lors de la prédiction: {e}")
        st.write("**Valeurs d'entrée:**", input_data.iloc[0].to_dict())

# 7. Section d'information supplémentaire
st.markdown("---")
st.subheader("À propos de cette application")
st.write("""
Cette application utilise un modèle de machine learning pour prédire l'accès aux services bancaires
en fonction de caractéristiques démographiques et socio-économiques.

Les données utilisées proviennent d'une étude sur l'inclusion financière dans plusieurs pays africains.
""")


