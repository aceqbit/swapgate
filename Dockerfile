# One container: PostgreSQL for the forks, and the web app. Data is demo data and is rebuilt on
# every start, so nothing needs to survive a restart.
FROM python:3.13-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends postgresql-17 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY bench/results ./bench/results
COPY deploy/start.sh /start.sh
RUN chmod +x /start.sh && mkdir -p /pg && chown -R postgres /pg /app
USER postgres
ENV PORT=8000 SWAPGATE_RESULTS=/app/bench/results
EXPOSE 8000
CMD ["/start.sh"]
