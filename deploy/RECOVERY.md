# MicroScan AI - Backup, Retention & Disaster Recovery Runbook

## 1. Persistent Data Inventory

| Docker Volume | Container Mount | Contents | Criticality |
|---|---|---|---|
| `microscan_persistent_database` | `/app/data/microscan.db` | Analysis history, particle sessions, calibration profiles, human review audits | Critical |
| `microscan_persistent_results` | `/app/results` | Generated Grad-CAM heatmaps and annotated detection overlays | Medium (Retention-pruned) |
| `microscan_persistent_uploads` | `/app/uploads` | Submitted microscopy images | Medium (Retention-pruned) |
| `microscan_caddy_data` | `/data` | Let's Encrypt TLS certificates (HTTPS deployments) | Low (Auto-reissued) |

> Model checkpoints (`models/particle_detector/*.pt`, `ml/saved_models/best_model.pt`) are mounted read-only (`:ro`) from the host filesystem and can always be re-downloaded and checksum-verified from GitHub Release `v1.0.0`.

---

## 2. Automated Daily Backups

`deploy/backup_sqlite.sh` performs a lock-safe online snapshot using Python's `sqlite3.Connection.backup()`, verifies `PRAGMA integrity_check`, computes `SHA256SUMS.txt`, archives `results` + `uploads`, and prunes snapshots older than 14 days.

Example host `crontab -e` schedule on Oracle Linux / Ubuntu ARM64 VM:

```cron
# Daily backup at 02:30 UTC
30 2 * * * /opt/microscan/deploy/backup_sqlite.sh >> /var/log/microscan-backup.log 2>&1

# Weekly retention prune for files older than 30 days inside persistent volumes
0 3 * * 0 docker exec microscan-backend python /app/scripts/cleanup_storage.py --days 30 >> /var/log/microscan-retention.log 2>&1
```

---

## 3. Restore Procedure

1. Verify backup checksums and integrity before stopping production:
   ```bash
   cd /var/backups/microscan/<TIMESTAMP>
   sha256sum -c SHA256SUMS.txt
   ```
2. Stop only the backend container cleanly:
   ```bash
   docker compose -f docker-compose.production.yml stop backend
   ```
3. Restore `microscan.db` into `microscan_persistent_database`:
   ```bash
   docker run --rm \
     -v microscan_persistent_database:/data \
     -v /var/backups/microscan/<TIMESTAMP>:/backup:ro \
     alpine:3.20 cp /backup/microscan.db /data/microscan.db
   ```
4. Optionally restore `results` and `uploads`:
   ```bash
   docker run --rm \
     -v microscan_persistent_results:/results \
     -v microscan_persistent_uploads:/uploads \
     -v /var/backups/microscan/<TIMESTAMP>:/backup:ro \
     alpine:3.20 tar -xzf /backup/media_volumes.tar.gz -C /
   ```
5. Start services and verify health:
   ```bash
   docker compose -f docker-compose.production.yml up -d
   curl -fsS http://127.0.0.1:8000/api/health
   ```

---

## 4. Health & Rollback Verification

- `docker compose -f docker-compose.production.yml ps` must report `microscan-backend` as `(healthy)`.
- Backend container restart policy is `unless-stopped`, automatically recovering from process crashes or VM reboots.
- Log rotation caps container logs at `10m` x `5` files (`backend`) and `10m` x `3` files (`frontend` / `caddy`).
