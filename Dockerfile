FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Train once at build time if artifacts aren't already present (they are,
# committed under models/ and reports/, but this keeps the image
# reproducible if you ever delete them).
RUN [ -f models/model.pkl ] || (cd src && python train.py)

EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
