# Oracle Cloud Deployment Guide (12 GB Always-Free VM)

This runbook deploys the slim Predictive Maintenance stack onto your Oracle Cloud Infrastructure (OCI) VM alongside your already-hosted personal website, exposing **only the FastAPI/Portal and Grafana over HTTPS**.

---

## 1. Pre-Flight Check on the Oracle Server

SSH into your Oracle Cloud VM and run:

```bash
uname -m          # Expected: aarch64 (Ampere ARM) or x86_64
free -h           # Check ~12 GB total RAM and current free memory
ss -tlnp          # Check what web server/reverse proxy your website uses (Nginx/Caddy/Apache)
docker --version && docker compose version
```

### Multi-Arch Compatibility (`amd64` + `arm64`)
All images in [`docker-compose.yml`](../docker-compose.yml) support both `linux/amd64` and `linux/arm64`:
- `eclipse-mosquitto:2`
- `apache/kafka:3.7.0` (KRaft mode — no Zookeeper)
- `timescale/timescaledb:latest-pg15`
- `prom/prometheus:latest`
- `grafana/grafana:11.0.0`
- `python:3.10-slim` (PyTorch `>=2.2.0` + `scipy` + `scikit-learn` install prebuilt `aarch64` wheels on Python 3.10)

*(Training stays offline on your local RTX 3070 Ti PC; only the compact exported `.pt` and `.joblib` artifacts in `artifacts/` are deployed.)*

---

## 2. Memory Budget (`docker-compose.prod.yml`)

Total `mem_limit` ceiling across all 10 containers is **~3.88 GB** (`~2.0–2.5 GB` typical steady-state RSS), leaving **> 7 GB** free for your existing personal website and OS:

| Container | `mem_limit` | Exposed to Host? |
|---|---:|---|
| `mosquitto` | 96 MB | Internal only |
| `kafka` (KRaft, `-Xmx384M`) | 768 MB | Internal only |
| `timescaledb` | 768 MB | Internal only |
| `mqtt-bridge` | 192 MB | Internal only |
| `mqtt-publisher` | 192 MB | Internal only |
| `stream-processor` | 384 MB | Internal only |
| `inference-api` (+ `/portal` + alert proxy) | 896 MB | `127.0.0.1:8100` only |
| `alert-engine` | 192 MB | Internal only |
| `prometheus` | 192 MB | Internal only |
| `grafana` | 384 MB | `127.0.0.1:3100` only |

---

## 3. Configure `.env` on the Server

Clone the repo on the Oracle VM and create `.env`:

```bash
cp .env.example .env
```

Edit `.env` with strong passwords and your domain (e.g. `pm.yourdomain.com`):

```env
DB_PASSWORD=<strong-db-password>
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=<strong-grafana-password>
TENANT_KEYS=<basic-key>:acme-factory:basic,<pro-key>:beta-plant:pro,<ent-key>:mega-corp:enterprise
ADMIN_API_KEYS=<strong-admin-key>

# Single-domain HTTPS setup (Portal at /portal, Grafana at /grafana/)
CORS_ORIGINS=https://pm.yourdomain.com
GRAFANA_PUBLIC_URL=/grafana
GF_SERVER_ROOT_URL=https://pm.yourdomain.com/grafana/
GF_SERVER_SERVE_FROM_SUB_PATH=true
GF_AUTH_ANONYMOUS_ENABLED=false
```

---

## 4. Launch Production Containers

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
```

---

## 5. Expose Behind HTTPS Alongside Your Existing Website

1. Point a DNS `A` record (`pm.yourdomain.com`) to your Oracle VM public IP.
2. Confirm OCI VCN **Security List** + host firewall (`iptables`/`ufw`) allow **only TCP 80 & 443** (plus SSH 22); keep ports `1883`, `5432`, `5433`, `8000`, `8001`, `8002`, `9090`, `29092`, `3000` closed publicly.
3. Add the reverse-proxy block from [`infra/cloud/Caddyfile.example`](../infra/cloud/Caddyfile.example) or [`infra/cloud/nginx.conf.example`](../infra/cloud/nginx.conf.example) alongside your existing website config and reload Caddy/Nginx (`sudo certbot --nginx -d pm.yourdomain.com` if using Nginx).

---

## 6. Post-Deploy Checks

```bash
curl -fsS https://pm.yourdomain.com/health
curl -fsS https://pm.yourdomain.com/tenant/usage -H "X-API-Key: <basic-key>"
```
Open:
- `https://pm.yourdomain.com/portal` (Control Portal + ML Proof + Tier Switcher + Embedded Grafana)
- `https://pm.yourdomain.com/docs` (FastAPI Swagger)
- `https://pm.yourdomain.com/grafana/` (Grafana Dashboards & Alert Rules)
