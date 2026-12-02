#!/usr/bin/env bash
# MicroScan AI - Safe Daily SQLite & Persistent Volume Backup Script
#
# Uses Python's sqlite3.Connection.backup() inside the running backend container
# to guarantee a lock-consistent snapshot, then verifies PRAGMA integrity_check.
#
# Example host cron (daily at 02:30 UTC):
#   30 2 * * * /opt/microscan/deploy/backup_sqlite.sh >> /var/log/microscan-backup.log 2>&1

set -euo pipefail

CONTAINER_NAME="${CONTAINER_NAME:-microscan-backend}"
BACKUP_ROOT="${BACKUP_ROOT:-/var/backups/microscan}"
RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-14}"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST_DIR="${BACKUP_ROOT}/${TIMESTAMP}"
DB_CONTAINER_PATH="${DB_CONTAINER_PATH:-/app/data/microscan.db}"

mkdir -p "${DEST_DIR}"

echo "[$(date -u +%FT%TZ)] Starting MicroScan SQLite hot backup..."

# 1. Perform lock-safe SQLite online backup inside container to /tmp and copy out
TMP_BACKUP="/tmp/microscan_${TIMESTAMP}.db"
docker exec "${CONTAINER_NAME}" python -c "
import sqlite3
src = sqlite3.connect('${DB_CONTAINER_PATH}')
dst = sqlite3.connect('${TMP_BACKUP}')
with dst:
    src.backup(dst)
dst.close()
src.close()
"

docker cp "${CONTAINER_NAME}:${TMP_BACKUP}" "${DEST_DIR}/microscan.db"
docker exec "${CONTAINER_NAME}" rm -f "${TMP_BACKUP}"

# 2. Verify SQLite integrity locally (or inside container if sqlite3 not on host)
INTEGRITY=$(docker run --rm -v "${DEST_DIR}:/backup:ro" python:3.10-slim python -c "
import sqlite3
conn = sqlite3.connect('/backup/microscan.db')
res = conn.execute('PRAGMA integrity_check;').fetchone()[0]
conn.close()
print(res)
")

if [ "${INTEGRITY}" != "ok" ]; then
  echo "[ERROR] Backup integrity check failed: ${INTEGRITY}" >&2
  exit 1
fi

sha256sum "${DEST_DIR}/microscan.db" > "${DEST_DIR}/SHA256SUMS.txt"

# 3. Optional compressed archive of persistent results and uploads volumes
if [ "${BACKUP_MEDIA:-true}" = "true" ]; then
  docker run --rm \
    -v microscan_persistent_results:/results:ro \
    -v microscan_persistent_uploads:/uploads:ro \
    -v "${DEST_DIR}:/backup" \
    alpine:3.20 tar -czf /backup/media_volumes.tar.gz -C / results uploads
  sha256sum "${DEST_DIR}/media_volumes.tar.gz" >> "${DEST_DIR}/SHA256SUMS.txt"
fi

# 4. Prune old backup directories
find "${BACKUP_ROOT}" -mindepth 1 -maxdepth 1 -type d -mtime +"${RETENTION_DAYS}" -exec rm -rf {} +

echo "[$(date -u +%FT%TZ)] Backup completed and verified at ${DEST_DIR}"
