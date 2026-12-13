"""
API Key authentication and PaaS tenant/tier quota enforcement.

Supports:
  - ``TENANT_KEYS``: comma-separated ``key:tenant_id:tier`` entries (or JSON mapping
    ``{"key": {"tenant_id": "...", "tier": "basic|pro|enterprise"}}``).
  - ``API_KEYS``: legacy comma-separated keys (assigned ``pro`` tier).
  - ``ADMIN_API_KEYS``: comma-separated admin keys (assigned ``enterprise`` tier + admin access).

Public paths (``/``, ``/health``, ``/metrics``, ``/docs``, ``/redoc``, ``/openapi.json``)
are exempt from authentication. When no keys are configured at all, the API runs in
open dev mode (anonymous ``enterprise`` context).
"""

from collections import deque
from dataclasses import dataclass
import json
import logging
import os
import threading
import time
from typing import Deque, Dict, Iterable, Optional, Set, Tuple

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader

logger = logging.getLogger(__name__)

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

PUBLIC_PATHS = frozenset(
    {
        "/",
        "/portal",
        "/demo/samples",
        "/demo/alerts",
        "/demo/overview",
        "/health",
        "/metrics",
        "/docs",
        "/redoc",
        "/openapi.json",
    }
)

ADMIN_PATHS = frozenset(
    {
        "/models/reload",
        "/train",
    }
)


@dataclass(frozen=True)
class TierLimits:
    """Quota and feature limits for a PaaS subscription tier."""

    name: str
    rate_limit_per_minute: int
    max_machines: Optional[int]  # None = unlimited
    batch_allowed: bool
    allowed_subsets: Tuple[str, ...]


TIER_LIMITS: Dict[str, TierLimits] = {
    "basic": TierLimits(
        name="basic",
        rate_limit_per_minute=30,
        max_machines=5,
        batch_allowed=False,
        allowed_subsets=("FD001",),
    ),
    "pro": TierLimits(
        name="pro",
        rate_limit_per_minute=120,
        max_machines=50,
        batch_allowed=True,
        allowed_subsets=("FD001", "FD002", "FD003", "FD004"),
    ),
    "enterprise": TierLimits(
        name="enterprise",
        rate_limit_per_minute=1000,
        max_machines=None,
        batch_allowed=True,
        allowed_subsets=("FD001", "FD002", "FD003", "FD004"),
    ),
}


@dataclass(frozen=True)
class TenantContext:
    """Resolved tenant identity and subscription limits for the current request."""

    tenant_id: str
    tier: str
    api_key: str
    is_admin: bool
    limits: TierLimits


class TenantQuotaManager:
    """Tracks per-tenant request rate and monitored machine count in memory."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._request_times: Dict[str, Deque[float]] = {}
        self._machines: Dict[str, Set[str]] = {}

    def reset(self) -> None:
        """Clear all tracked rate and machine counters (primarily for tests)."""
        with self._lock:
            self._request_times.clear()
            self._machines.clear()

    def check_rate_limit(self, tenant: TenantContext) -> None:
        """Enforce sliding 60-second request rate limit for the tenant."""
        limit = tenant.limits.rate_limit_per_minute
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._request_times.setdefault(tenant.tenant_id, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Rate limit exceeded for tier '{tenant.tier}' "
                        f"({limit} requests/minute). Upgrade plan for higher throughput."
                    ),
                )
            q.append(now)

    def check_machine_quota(
        self, tenant: TenantContext, equipment_ids: Iterable[str]
    ) -> None:
        """Enforce maximum distinct monitored machines for the tenant's tier."""
        max_machines = tenant.limits.max_machines
        ids = {eid for eid in equipment_ids if eid}
        with self._lock:
            tracked = self._machines.setdefault(tenant.tenant_id, set())
            projected = tracked | ids
            if max_machines is not None and len(projected) > max_machines:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Machine quota exceeded for tier '{tenant.tier}': "
                        f"limit is {max_machines} equipment ID(s), "
                        f"requested total would be {len(projected)}."
                    ),
                )
            tracked.update(ids)

    @staticmethod
    def check_batch_access(tenant: TenantContext) -> None:
        """Reject batch prediction requests on tiers where batch is disabled."""
        if not tenant.limits.batch_allowed:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Batch inference is not included in the '{tenant.tier}' tier. "
                    "Upgrade to 'pro' or 'enterprise'."
                ),
            )

    @staticmethod
    def check_subset_access(tenant: TenantContext, subset: str) -> None:
        """Reject multi-regime/advanced C-MAPSS subsets if excluded from tier."""
        if subset not in tenant.limits.allowed_subsets:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Model subset '{subset}' is not available on tier '{tenant.tier}'. "
                    f"Allowed subsets: {list(tenant.limits.allowed_subsets)}."
                ),
            )

    def get_usage(self, tenant: TenantContext) -> Dict[str, object]:
        """Return live quota consumption snapshot for a tenant."""
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._request_times.get(tenant.tenant_id, deque())
            while q and q[0] < cutoff:
                q.popleft()
            req_count = len(q)
            machines = sorted(self._machines.get(tenant.tenant_id, set()))

        return {
            "tenant_id": tenant.tenant_id,
            "tier": tenant.tier,
            "is_admin": tenant.is_admin,
            "requests_last_minute": req_count,
            "rate_limit_per_minute": tenant.limits.rate_limit_per_minute,
            "monitored_machines_count": len(machines),
            "monitored_machines": machines,
            "max_machines": tenant.limits.max_machines,
            "batch_allowed": tenant.limits.batch_allowed,
            "allowed_subsets": list(tenant.limits.allowed_subsets),
        }


quota_manager = TenantQuotaManager()

_TENANT_REGISTRY: Optional[Dict[str, TenantContext]] = None


def _build_tenant(key: str, tenant_id: str, tier: str, is_admin: bool = False) -> TenantContext:
    norm_tier = tier.lower().strip()
    if norm_tier not in TIER_LIMITS:
        logger.warning("Unknown tier '%s' for tenant '%s'; defaulting to 'basic'", tier, tenant_id)
        norm_tier = "basic"
    return TenantContext(
        tenant_id=tenant_id,
        tier=norm_tier,
        api_key=key,
        is_admin=is_admin,
        limits=TIER_LIMITS[norm_tier],
    )


def reload_keys() -> Dict[str, TenantContext]:
    """Load tenant, legacy API, and admin API keys from environment variables."""
    global _TENANT_REGISTRY
    registry: Dict[str, TenantContext] = {}

    raw_tenants = os.environ.get("TENANT_KEYS", "").strip()
    if raw_tenants:
        if raw_tenants.startswith("{"):
            parsed = json.loads(raw_tenants)
            for key, info in parsed.items():
                registry[key] = _build_tenant(
                    key=key,
                    tenant_id=info.get("tenant_id", key[:8]),
                    tier=info.get("tier", "basic"),
                    is_admin=bool(info.get("is_admin", False)),
                )
        else:
            for item in raw_tenants.split(","):
                item = item.strip()
                if not item:
                    continue
                parts = [p.strip() for p in item.split(":")]
                if len(parts) == 3:
                    key, tenant_id, tier = parts
                elif len(parts) == 2:
                    key, tier = parts
                    tenant_id = f"tenant-{tier}"
                else:
                    key = parts[0]
                    tenant_id = f"tenant-{key[:6]}"
                    tier = "basic"
                registry[key] = _build_tenant(key=key, tenant_id=tenant_id, tier=tier)

    raw_api = os.environ.get("API_KEYS", "").strip()
    if raw_api:
        for idx, key in enumerate(k.strip() for k in raw_api.split(",") if k.strip()):
            registry.setdefault(
                key, _build_tenant(key=key, tenant_id=f"legacy-{idx + 1}", tier="pro")
            )

    raw_admin = os.environ.get("ADMIN_API_KEYS", "").strip()
    if raw_admin:
        for idx, key in enumerate(k.strip() for k in raw_admin.split(",") if k.strip()):
            existing = registry.get(key)
            tenant_id = existing.tenant_id if existing else f"admin-{idx + 1}"
            registry[key] = _build_tenant(
                key=key, tenant_id=tenant_id, tier="enterprise", is_admin=True
            )

    _TENANT_REGISTRY = registry
    if registry:
        logger.info("API authentication enabled (%d tenant key(s))", len(registry))
    else:
        logger.warning(
            "No API_KEYS or TENANT_KEYS set – authentication is DISABLED (dev mode)."
        )
    return registry


def _registry() -> Dict[str, TenantContext]:
    if _TENANT_REGISTRY is None:
        return reload_keys()
    return _TENANT_REGISTRY


async def verify_api_key(
    request: Request,
    api_key: Optional[str] = Security(API_KEY_HEADER),
) -> TenantContext:
    """
    FastAPI dependency that validates ``X-API-Key`` and enforces per-tier rate limits.
    """
    path = request.url.path.rstrip("/") or "/"
    if path in PUBLIC_PATHS:
        return _build_tenant(key="public", tenant_id="public", tier="enterprise")

    reg = _registry()
    if not reg:
        dev_ctx = _build_tenant(key="dev-mode", tenant_id="dev", tier="enterprise", is_admin=True)
        request.state.tenant = dev_ctx
        return dev_ctx

    if not api_key or api_key not in reg:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    tenant = reg[api_key]
    if path in ADMIN_PATHS and not tenant.is_admin:
        raise HTTPException(
            status_code=403,
            detail="Admin API key required for this endpoint",
        )

    quota_manager.check_rate_limit(tenant)
    request.state.tenant = tenant
    return tenant
