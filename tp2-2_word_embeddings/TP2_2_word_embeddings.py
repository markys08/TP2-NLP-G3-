"""
TP 2-2 : Word Embeddings et Représentations Denses
UPB - NLP - Chapitres 3 & 4

Exécution : python3 TP2_2_word_embeddings.py
Utilise le corpus IMDB prétraité (sortie de TP2_1, outputs/imdb_clean.csv).
Si ce fichier n'existe pas encore, ce script relance un prétraitement rapide.

Partie C (GloVe) nécessite le fichier glove.6B.100d.txt téléchargé depuis
https://nlp.stanford.edu/projects/glove/ et placé dans data/glove.6B.100d.txt
(fichier volumineux, non fourni ici — le script vous dira quoi faire s'il est absent).
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

import gensim
from gensim.models import Word2Vec, Doc2Vec
from gensim.models.doc2vec import TaggedDocument

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)


def load_clean_corpus(sample_size=5000):
    """Réutilise la sortie de TP2-1 si elle existe, sinon reprétraite."""
    if os.path.exists("outputs/imdb_clean.csv"):
        df = pd.read_csv("outputs/imdb_clean.csv")
    else:
        df = pd.read_csv("data/IMDB.csv")
        if sample_size:
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        df["review_clean"] = df["review"].apply(preprocess_text)
    df = df.dropna(subset=["review_clean"])
    return df


# ===========================================================================
# PARTIE A : Word2Vec avec Gensim
# ===========================================================================

def train_word2vec(sentences, sg=1):
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=10,
        sg=sg,          # 1 = Skip-Gram, 0 = CBoW
        negative=5,
        epochs=5,
    )
    return model


def explore_word2vec(model, label=""):
    print(f"\n--- Modèle Word2Vec ({label}) ---")
    if "movie" in model.wv:
        vec = model.wv["movie"]
        print(f"Vecteur de 'movie' — dimension : {vec.shape}")

    for word in ["movie", "good", "bad"]:
        if word in model.wv:
            sims = model.wv.most_similar(word, topn=5)
            print(f"Mots les plus proches de '{word}': {sims}")

    # Analogie : essaie king-man+woman, sinon good-bad+terrible
    try:
        result = model.wv.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
        print(f"king - man + woman = {result}")
    except KeyError:
        try:
            result = model.wv.most_similar(positive=["good", "terrible"], negative=["bad"], topn=3)
            print(f"good - bad + terrible = {result}")
        except KeyError:
            print("Vocabulaire insuffisant pour tester une analogie.")


# ===========================================================================
# PARTIE B : Visualisation des embeddings
# ===========================================================================

def visualize_embeddings(model, top_n=200, out_path="outputs/embeddings_tsne.png"):
    vocab = model.wv.index_to_key[:top_n]
    vectors = np.array([model.wv[w] for w in vocab])

    # PCA
    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(vectors)

    # t-SNE
    # NB: l'énoncé demande n_iter=1000 ; les versions récentes de scikit-learn
    # (>=1.5) ont renommé ce paramètre en max_iter. On gère les deux cas.
    try:
        tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, init="pca")
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, init="pca")
    tsne_result = tsne.fit_transform(vectors)

    # Clustering KMeans sur les vecteurs complets (100D)
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(vectors)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, coords, title in [(axes[0], pca_result, "PCA"), (axes[1], tsne_result, "t-SNE")]:
        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap="tab10", alpha=0.7)
        ax.set_title(f"Word2Vec embeddings — {title}")
        # Annoter un sous-ensemble de mots représentatifs
        for i in range(0, len(vocab), 8):
            ax.annotate(vocab[i], (coords[i, 0], coords[i, 1]), fontsize=8)

    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"\nVisualisation sauvegardée : {out_path}")
    plt.close()

    return pca_result, tsne_result, clusters


# ===========================================================================
# PARTIE C : GloVe (embeddings pré-entraînés)
# ===========================================================================

def load_glove_embeddings(filepath):
    embeddings = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.asarray(values[1:], dtype="float32")
            embeddings[word] = vector
    return embeddings


def glove_nearest_neighbors(embeddings, word, topn=5):
    if word not in embeddings:
        return []
    target = embeddings[word]
    sims = []
    for w, vec in embeddings.items():
        if w == word:
            continue
        cos_sim = np.dot(target, vec) / (np.linalg.norm(target) * np.linalg.norm(vec) + 1e-9)
        sims.append((w, cos_sim))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims[:topn]


def run_glove_section(w2v_model, glove_path="data/glove.6B.100d.txt"):
    if not os.path.exists(glove_path):
        print(f"""
[Partie C ignorée] Le fichier {glove_path} est introuvable.
Téléchargez glove.6B.zip depuis https://nlp.stanford.edu/projects/glove/,
extrayez glove.6B.100d.txt et placez-le dans data/ pour exécuter cette partie.
""")
        return

    embeddings = load_glove_embeddings(glove_path)
    print(f"\nVecteur GloVe de 'computer' (dim {embeddings['computer'].shape[0]}) : {embeddings['computer'][:5]} ...")

    glove_neighbors = glove_nearest_neighbors(embeddings, "computer", topn=5)
    print(f"5 plus proches voisins GloVe de 'computer' : {glove_neighbors}")

    if "computer" in w2v_model.wv:
        w2v_neighbors = w2v_model.wv.most_similar("computer", topn=5)
        print(f"5 plus proches voisins Word2Vec (IMDB) de 'computer' : {w2v_neighbors}")
        print("""
Interprétation attendue : GloVe (entraîné sur un très grand corpus généraliste,
Wikipedia + Gigaword) capture un voisinage plus 'encyclopédique' de 'computer'
(ex: hardware, software, technology). Word2Vec entraîné sur IMDB, corpus plus
petit et thématique (cinéma), capture un voisinage plus étroit voire bruité,
car 'computer' y est un mot rare et le contexte est dominé par le vocabulaire
du cinéma.
""")


# ===========================================================================
# PARTIE D : Doc2Vec
# ===========================================================================

def run_doc2vec(df):
    tokenized_docs = [doc.split() for doc in df["review_clean"]]
    tagged_docs = [TaggedDocument(words=doc, tags=[str(i)]) for i, doc in enumerate(tokenized_docs)]

    model = Doc2Vec(
        vector_size=100,
        window=5,
        min_count=5,
        epochs=20,
    )
    model.build_vocab(tagged_docs)
    model.train(tagged_docs, total_examples=model.corpus_count, epochs=model.epochs)

    sim_0_1 = model.dv.similarity("0", "1")
    print(f"\nSimilarité cosinus entre le document 0 et le document 1 : {sim_0_1:.4f}")

    # Inférence sur un nouveau document fictif
    new_review = (
        "this movie was absolutely fantastic the acting was great "
        "and the story kept me engaged from start to finish"
    )
    new_tokens = preprocess_text(new_review).split()
    inferred_vector = model.infer_vector(new_tokens)

    most_similar_docs = model.dv.most_similar([inferred_vector], topn=3)
    print(f"3 documents les plus proches du nouveau texte : {most_similar_docs}")
    for tag, score in most_similar_docs:
        idx = int(tag)
        print(f"  - doc {tag} (score={score:.3f}): {df['review_clean'].iloc[idx][:150]}...")

    return model


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    df = load_clean_corpus(sample_size=5000)
    sentences = [doc.split() for doc in df["review_clean"]]

    # --- Partie A ---
    w2v_skipgram = train_word2vec(sentences, sg=1)
    explore_word2vec(w2v_skipgram, label="Skip-Gram")

    w2v_cbow = train_word2vec(sentences, sg=0)
    explore_word2vec(w2v_cbow, label="CBoW")

    print("""
Comparaison Skip-Gram / CBoW : sur un corpus de taille modeste comme cet
échantillon IMDB, Skip-Gram tend à mieux capturer les mots rares (il prédit
le contexte à partir du mot cible, ce qui lui donne plus de signal par mot
rare), tandis que CBoW converge plus vite mais lisse davantage les
représentations des mots peu fréquents.
""")

    # --- Partie B ---
    visualize_embeddings(w2v_skipgram, top_n=200)

    # --- Partie C ---
    run_glove_section(w2v_skipgram)

    # --- Partie D ---
    run_doc2vec(df)

    print("""
=== Tableau comparatif (à inclure dans le notebook) ===
| Méthode      | Forces                                   | Faiblesses                          | Cas d'usage                       |
|--------------|-------------------------------------------|--------------------------------------|------------------------------------|
| Skip-Gram    | Bon sur mots rares, corpus petits/moyens  | Plus lent à entraîner                | Vocabulaire spécialisé, corpus niche |
| CBoW         | Rapide, bon sur mots fréquents            | Moins bon sur mots rares             | Gros corpus, mots courants         |
| GloVe        | Pré-entraîné sur corpus massif, robuste   | Ne capture pas le vocabulaire du domaine | Cas généraux, transfert rapide |
| Doc2Vec      | Représente un document entier             | Sensible à la taille du corpus       | Similarité de documents, recommandation |
""")
