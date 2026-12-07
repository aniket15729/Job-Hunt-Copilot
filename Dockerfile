FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Download the embedding model at build time so the first request is fast.
RUN python -c "from jobcopilot.embeddings import default_embedder; default_embedder()"
ENV PORT=8501
EXPOSE 8501
CMD streamlit run app/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
