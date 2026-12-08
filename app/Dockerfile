FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Hugging Face Spaces runs containers as user 1000 and expects the app on port 7860.
RUN useradd -m -u 1000 user && chown -R user /app
USER user
ENV HOME=/home/user
EXPOSE 7860
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
