FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Couleur principale de l'interface (curseur, éléments actifs) et pas de télémétrie
ENV STREAMLIT_THEME_PRIMARY_COLOR="#1E4FD8"
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"

EXPOSE 8501

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]