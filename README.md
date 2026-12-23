# Local RAG Assistant

Assistant documentaire **100 % local** basé sur une architecture **RAG (Retrieval-Augmented Generation)**, conçu pour répondre à des questions sur des documents PDF internes sans envoyer aucune donnée vers des serveurs externes.

![Interface Streamlit Local RAG Assistant](assets/streamlit-demo.png)

## Objectifs du projet

- **Confidentialité totale** : ingestion, vectorisation, recherche et génération s'exécutent localement avec Ollama et FAISS.
- **Anti-hallucination** : génération à `temperature=0.0` avec prompt système strict (si l'information n'est pas présente dans les documents, l'assistant indique ne pas savoir).
- **Traçabilité** : citation systématique du nom du fichier source et du numéro de page pour permettre une vérification humaine immédiate.
- **Comparaison de métriques** : choix entre **similarité cosinus** (par défaut, score entre 0 et 1) et **distance L2** dans FAISS.

## Architecture

```text
PDF (docs/)
   │
   ▼
ingestion.py      → Lecture et découpage en passages (chunks)
   │
   ▼
vectorstore.py    → Vectorisation locale (Ollama: bge-m3) + index FAISS
   │
   ▼
rag_chain.py      → Recherche sémantique + génération locale (Ollama: Qwen2.5)
   │
   ▼
app.py            → Interface web Streamlit (upload PDF, réindexation, métrique, k)
```

## Prérequis

- **Python 3.11+** (pour une exécution hors Docker)
- **Ollama** installé et lancé sur la machine hôte (port `11434`)
- Modèles Ollama téléchargés localement :
  ```bash
  ollama pull bge-m3
  ollama pull qwen2.5
  ```
- **Docker Desktop** (recommandé pour le lancement conteneurisé)

## Lancement rapide avec Docker Compose

1. Cloner le dépôt et ajouter des fichiers PDF dans le dossier `docs/` (ou les importer depuis l'interface).
   ```bash
   git clone [https://github.com/malikiskn/local-rag-assistant.git](https://github.com/malikiskn/local-rag-assistant.git)
   cd local-rag-assistant
   ```
2. Vérifier qu'Ollama tourne sur la machine hôte, puis lancer :
   ```bash
   docker compose up --build
   ```
3. Ouvrir **`http://localhost:8501`** dans le navigateur.
4. Pour arrêter le service : `Ctrl + C` (ou `docker compose down`).

*(Commande équivalente avec `docker run` sans Compose :)*
```bash
docker build -t local-rag-assistant .
docker run --name rag-assistant -p 8501:8501 \
  -e OLLAMA_BASE_URL=[http://host.docker.internal:11434](http://host.docker.internal:11434) \
  -v "$(pwd)/docs:/app/docs" \
  local-rag-assistant
```

## Lancement en local (sans Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Note technique : Similarité cosinus vs Distance L2

Avec `bge-m3`, les embeddings produits sont normalisés ($\|v\| = 1$). Mathématiquement, la distance L2 au carré vérifie :

$$d_{\text{L2}}^2 = 2 - 2\cos(\theta)$$

Les deux métriques produisent donc le **même classement**. La **similarité cosinus** est retenue par défaut dans l'interface pour deux raisons : un score borné entre `0` et `1` plus simple à interpréter, et une meilleure robustesse en cas de changement vers un modèle d'embedding non normalisé.

## Structure du dépôt

- `ingestion.py` : chargement et découpage des fichiers PDF.
- `vectorstore.py` : génération des embeddings (`bge-m3`), indexation/chargement FAISS et choix de métrique.
- `rag_chain.py` : chaîne RAG, prompt anti-hallucination et appel au LLM local (`Qwen2.5`).
- `app.py` : interface Streamlit (paramètres `k`/métrique, spinner de chargement, upload PDF avec réindexation automatique).
- `Dockerfile` / `.dockerignore` / `docker-compose.yml` : conteneurisation de l'application Streamlit.
- `docs/` : répertoire destiné aux documents PDF locaux (non versionnés).