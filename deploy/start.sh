#!/bin/sh
# Start a private PostgreSQL tuned for throwaway forks, then the web app.
set -e
BIN=$(ls -d /usr/lib/postgresql/*/bin | tail -1)
rm -rf /pg/data
"$BIN/initdb" -D /pg/data -A trust -U swapgate >/dev/null
"$BIN/pg_ctl" -D /pg/data -w -l /pg/log start -o "-p 5544 -k /pg -c listen_addresses=localhost \
  -c fsync=off -c synchronous_commit=off -c full_page_writes=off \
  -c shared_buffers=32MB -c max_connections=40 -c autovacuum=off" >/dev/null
exec swapgate serve --host 0.0.0.0 --port "$PORT"
