FROM python:3.11-slim

WORKDIR /app

# Copier et installer les dépendances en premier (profite du cache Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier les 4 modules de l'application
COPY ingestion.py vectorstore.py rag_chain.py app.py ./

# Créer le dossier docs pour accueillir les PDF uploadés
RUN mkdir -p docs

# Port utilisé par Streamlit
EXPOSE 8501

# Lancer Streamlit accessible depuis l'extérieur du conteneur
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]