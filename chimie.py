import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# ================= CONFIG =================
st.set_page_config(page_title="ChemExplain AI", page_icon="🧪", layout="wide")

st.title("🧪 ChemExplain AI")
st.markdown("Assistant intelligent en génie des procédés chimiques")

# ================= MODE =================
mode = st.sidebar.selectbox("Mode :", ["Étudiant", "Industriel"])

# ================= BASE DE CONNAISSANCE =================
documents = [
    {"titre": "Réaction exothermique", "contenu": "Une réaction exothermique libère de la chaleur et peut entraîner une augmentation de température."},
    {"titre": "Surpression", "contenu": "Une augmentation de pression peut être causée par accumulation de gaz, réaction chimique ou obstruction."},
    {"titre": "Échangeur thermique", "contenu": "Un échangeur peut perdre efficacité à cause de l’encrassement ou d’un mauvais débit."},
    {"titre": "Cinétique chimique", "contenu": "La vitesse de réaction dépend de la température et de la concentration."},
    {"titre": "PID", "contenu": "Un mauvais réglage PID peut provoquer oscillations et instabilité du système."},
]

# ================= MODELE =================
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ================= EMBEDDINGS =================
@st.cache_resource
def build_embeddings():
    texts = [d["titre"] + " : " + d["contenu"] for d in documents]
    emb = model.encode(texts)
    return texts, emb

texts, embeddings = build_embeddings()

# ================= CHAT =================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ================= RECHERCHE =================
def search_rag(query):
    q_emb = model.encode([query])
    scores = cosine_similarity(q_emb, embeddings)[0]
    top_indices = np.argsort(scores)[-3:][::-1]
    return top_indices

# ================= GENERATION =================
def generate_response(prompt, top_indices):

    context = []
    explanation = []
    actions = []

    for i in top_indices:
        txt = texts[i]
        context.append(f"🔹 {txt}")

        if "exothermique" in txt.lower():
            explanation.append("La réaction libère de la chaleur, ce qui augmente la température.")
            actions.append("Activer le système de refroidissement")

        if "pression" in txt.lower():
            explanation.append("Une accumulation de gaz ou une réaction peut augmenter la pression.")
            actions.append("Vérifier soupapes et conduites")

        if "échangeur" in txt.lower():
            explanation.append("L’efficacité thermique peut diminuer à cause de l’encrassement.")
            actions.append("Nettoyer l’échangeur thermique")

        if "pid" in txt.lower():
            explanation.append("Un mauvais réglage peut créer des oscillations.")
            actions.append("Ajuster les paramètres PID")

    explanation = list(set(explanation))
    actions = list(set(actions))

    # 🎯 Mode étudiant vs industriel
    if mode == "Étudiant":
        response = f"""
### 📘 Explication pédagogique

{" ".join(explanation)}

---

### 📚 Concepts liés
{"\n".join(context)}

⏱️ {datetime.now().strftime('%H:%M:%S')}
"""
    else:
        response = f"""
### 🔍 Diagnostic industriel

{"\n".join(context)}

---

### 🧠 Analyse
{" ".join(explanation)}

---

### ✅ Actions recommandées
{"".join(["- " + a + "\n" for a in actions])}

⏱️ {datetime.now().strftime('%H:%M:%S')}
"""

    return response

# ================= INPUT =================
if prompt := st.chat_input("Pose ta question ou décris un problème..."):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    top_indices = search_rag(prompt)
    response = generate_response(prompt, top_indices)

    st.session_state.messages.append({"role": "assistant", "content": response})

    with st.chat_message("assistant"):
        st.markdown(response)

# ================= SIDEBAR =================
with st.sidebar:
    st.header("📚 Base de connaissances")

    for d in documents:
        st.write("•", d["titre"])

    st.info("RAG + IA explicative actif")