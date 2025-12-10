import streamlit as st
import json
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer
import requests

# Configuration de la page
st.set_page_config(
    page_title="Chatbot ML - RAG",
    page_icon="🤖",
    layout="wide"
)

# Configuration API OpenRouter
API_KEY = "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"
API_URL = "https://openrouter.ai/api/v1/chat/completions"

# Fonction de chunking intelligent (conforme au CDC - Section 3.2)
def simple_chunking(text, chunk_size=100, overlap=50):
    """
    Découpe le texte en chunks intelligents qui respectent les phrases complètes.
    Conforme à la section 3.2.1 du CDC
    """
    if not text:
        return []
    
    # Séparer le texte en phrases
    import re
    # Pattern pour détecter la fin des phrases (., !, ?, etc.)
    sentence_endings = re.compile(r'([.!?]+[\s\n]+|[\n]{2,})')
    sentences = sentence_endings.split(text)
    
    # Reconstruire les phrases avec leur ponctuation
    full_sentences = []
    for i in range(0, len(sentences), 2):
        if i < len(sentences):
            sentence = sentences[i]
            if i + 1 < len(sentences):
                sentence += sentences[i + 1]
            if sentence.strip():
                full_sentences.append(sentence.strip())
    
    # Créer des chunks en respectant les phrases complètes
    chunks = []
    current_chunk = ""
    
    for sentence in full_sentences:
        # Si ajouter cette phrase dépasse la taille max
        if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            
            # Créer overlap avec les dernières phrases du chunk précédent
            if overlap > 0:
                # Prendre les derniers mots du chunk précédent pour l'overlap
                words = current_chunk.split()
                overlap_words = []
                overlap_length = 0
                
                for word in reversed(words):
                    if overlap_length + len(word) < overlap:
                        overlap_words.insert(0, word)
                        overlap_length += len(word) + 1
                    else:
                        break
                
                current_chunk = " ".join(overlap_words) + " " + sentence
            else:
                current_chunk = sentence
        else:
            # Ajouter la phrase au chunk actuel
            if current_chunk:
                current_chunk += " " + sentence
            else:
                current_chunk = sentence
    
    # Ajouter le dernier chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    # Filtrer les chunks vides et trop courts
    chunks = [chunk for chunk in chunks if len(chunk.strip()) > 20]
    
    return chunks

# Chargement du modèle d'embedding (Section 3.1 du CDC)
@st.cache_resource
def load_embedder():
    """Charge le modèle all-MiniLM-L6-v2 (384 dimensions)"""
    return SentenceTransformer('all-MiniLM-L6-v2')

# Initialisation et gestion de FAISS (Section 3.3 du CDC)
def initialize_faiss_index(dimension=384):
    """Crée un nouvel index FAISS avec IndexFlatL2"""
    return faiss.IndexFlatL2(dimension)

def load_or_create_faiss_index():
    """Charge l'index FAISS existant ou en crée un nouveau"""
    if os.path.exists('faiss_index.bin') and os.path.exists('chunks_data.json'):
        try:
            index = faiss.read_index('faiss_index.bin')
            with open('chunks_data.json', 'r', encoding='utf-8') as f:
                chunks = json.load(f)
            return index, chunks
        except:
            pass
    
    # Créer un nouvel index
    return initialize_faiss_index(), []

def save_faiss_index(index, chunks):
    """Sauvegarde l'index FAISS et les chunks"""
    faiss.write_index(index, 'faiss_index.bin')
    with open('chunks_data.json', 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

# Fonction de recherche de similarité (Section 3.3.2 du CDC)
def search_similar_chunks(query, embedder, index, chunks, k=5):
    """
    Recherche les k chunks les plus similaires.
    Utilise la distance L2 et calcule la similarité.
    """
    if len(chunks) == 0:
        return []
    
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    
    distances, indices = index.search(query_embedding.astype('float32'), min(k, len(chunks)))
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx < len(chunks):  # Vérification de sécurité
            results.append({
                'chunk': chunks[idx],
                'distance': float(distances[0][i]),
                'similarity': 1 / (1 + float(distances[0][i]))
            })
    
    return results

# Génération de réponse avec GPT-OSS-20B (Section 5 du CDC)
def generate_response(question, retrieved_docs):
    """
    Génère une réponse en utilisant le template de prompt du CDC (Section 4.1)
    """
    # Construction du contexte
    context = "\n\n".join([doc['chunk'] for doc in retrieved_docs])
    
    # Template de prompt conforme au CDC (Section 4.1)
    prompt = f"""Tu es un professeur patient qui explique le machine learning à des débutants.

Documents de référence :
{context}

Question de l'utilisateur : {question}

Instructions :
- Réponds UNIQUEMENT en te basant sur les documents fournis
- Utilise un langage simple et des analogies du quotidien
- Si la réponse n'est pas dans les documents, dis-le clairement
- Sois concis mais complet

Réponse :"""
    
    try:
        response = requests.post(
            url=API_URL,
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/gpt-oss-20b:free",
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "extra_body": {"reasoning": {"enabled": True}}
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()['choices'][0]['message']['content']
        else:
            return f"Erreur API: {response.status_code}"
    
    except Exception as e:
        return f"Erreur lors de la génération: {str(e)}"

# Traitement des fichiers TXT uploadés (Section 2 et 6.1 du CDC)
def process_txt_file(file_content, embedder, index, chunks):
    """
    Traite un fichier .txt : chunking + embeddings + ajout à FAISS
    """
    # Chunking simple et uniforme (Section 3.2)
    new_chunks = simple_chunking(file_content, chunk_size=100, overlap=50)
    
    # Génération des embeddings
    new_embeddings = embedder.encode(new_chunks, convert_to_numpy=True)
    
    # Ajout à l'index FAISS
    index.add(new_embeddings.astype('float32'))
    
    # Mise à jour de la liste des chunks
    chunks.extend(new_chunks)
    
    return len(new_chunks)

# Interface Streamlit principale (Section 6 du CDC)
def main():
    st.title("🤖 Chatbot RAG - Machine Learning")
    st.markdown("*Système RAG pour l'Apprentissage du Machine Learning*")
    
    # Chargement des ressources
    with st.spinner("Chargement du modèle et de l'index FAISS..."):
        embedder = load_embedder()
        
        # Initialiser ou charger l'index FAISS
        if 'faiss_index' not in st.session_state or 'chunks' not in st.session_state:
            index, chunks = load_or_create_faiss_index()
            st.session_state.faiss_index = index
            st.session_state.chunks = chunks
        else:
            index = st.session_state.faiss_index
            chunks = st.session_state.chunks
    
    # Sidebar - Upload de fichiers (Section 6.1 du CDC)
    with st.sidebar:
        st.header("📤 Ajouter vos fichiers")
        st.markdown("*Format supporté : fichiers .txt*")
        
        uploaded_files = st.file_uploader(
            "Uploadez des fichiers .txt",
            type=['txt'],
            accept_multiple_files=True,
            help="Ajoutez vos propres fichiers texte pour enrichir la base de connaissances"
        )
        
        if uploaded_files:
            for file in uploaded_files:
                try:
                    content = file.read().decode('utf-8')
                    
                    with st.spinner(f"Traitement de {file.name}..."):
                        num_chunks = process_txt_file(
                            content, 
                            embedder, 
                            st.session_state.faiss_index, 
                            st.session_state.chunks
                        )
                        
                        # Sauvegarde
                        save_faiss_index(st.session_state.faiss_index, st.session_state.chunks)
                        
                        st.success(f"✅ {file.name} ajouté ({num_chunks} chunks)")
                
                except Exception as e:
                    st.error(f"❌ Erreur avec {file.name}: {str(e)}")
        
        st.markdown("---")
        
        # Statistiques (Section 7.1 du CDC)
        st.header("📊 Statistiques du Système")
        st.metric("Chunks stockés", len(st.session_state.chunks))
        st.metric("Vecteurs FAISS", st.session_state.faiss_index.ntotal)
        st.metric("Dimension", 384)
        st.metric("Modèle LLM", "GPT-OSS-20B")
        
        st.markdown("---")
        
        # Bouton de réinitialisation
        if st.button("🔄 Réinitialiser", help="Effacer tous les documents"):
            if os.path.exists('faiss_index.bin'):
                os.remove('faiss_index.bin')
            if os.path.exists('chunks_data.json'):
                os.remove('chunks_data.json')
            
            st.session_state.faiss_index = initialize_faiss_index()
            st.session_state.chunks = []
            st.success("Système réinitialisé!")
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 💡 Exemples de questions")
        st.markdown("""
        - C'est quoi le supervised learning ?
        - Explique-moi la régression linéaire
        - Quelle différence entre overfitting et underfitting ?
        - Comment fonctionne un réseau de neurones ?
        """)
    
    # Zone principale - Interface Chat (Section 6.2 du CDC)
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    # Affichage de l'historique
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Input utilisateur
    if question := st.chat_input("Posez votre question sur le ML..."):
        # Vérifier qu'il y a des documents
        if len(st.session_state.chunks) == 0:
            st.warning("⚠️ Aucun document chargé. Veuillez d'abord uploader des fichiers .txt dans la sidebar.")
        else:
            # Affichage de la question
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            
            # Génération de la réponse
            with st.chat_message("assistant"):
                with st.spinner("🔍 Recherche dans la base de connaissances..."):
                    # Recherche FAISS (k=3 par défaut, Section 1.3)
                    retrieved_docs = search_similar_chunks(
                        question, 
                        embedder, 
                        st.session_state.faiss_index,
                        st.session_state.chunks,
                        k=3
                    )
                
                with st.spinner("✍️ Génération de la réponse..."):
                    response = generate_response(question, retrieved_docs)
                
                st.markdown(response)
                
                # Affichage des sources
                with st.expander("📚 Documents sources utilisés"):
                    for i, doc in enumerate(retrieved_docs):
                        st.markdown(f"**Document {i+1}** (Similarité: {doc['similarity']:.2%})")
                        st.text(doc['chunk'][:300] + "..." if len(doc['chunk']) > 300 else doc['chunk'])
                        st.markdown("---")
                
                st.session_state.messages.append({"role": "assistant", "content": response})
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p><strong>Architecture RAG</strong> - Pipeline en 5 étapes</p>
        <p>📄 Fichiers .txt → 🔪 Chunking → 🧠 Embeddings → 🔍 FAISS → 🤖 GPT-OSS-20B</p>
        <p><em>Projet 2025 - Système d'Apprentissage du Machine Learning</em></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()