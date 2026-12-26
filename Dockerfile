FROM python:3.13-slim

WORKDIR /app

# PyTorch CPU (version 2.16.0), installé depuis le dépôt officiel
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu

# Autres dépendances nécessaires pour l'application Streamlit
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier uniquement les fichiers nécessaires
COPY app/streamlit_app.py ./app/
COPY src/model.py ./src/
COPY src/evaluate.py ./src/
COPY src/dataset.py ./src/
COPY models/cnn_colorization_v2_finetuned.pth ./models/

EXPOSE 8501

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
