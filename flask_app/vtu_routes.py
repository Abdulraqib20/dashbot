import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query, Header, status
from pydantic import BaseModel, Field, validator

from src.services.db import Database
from src.services.vtunaija_vtu_service import (
    VTUAPIException,
    VTUnaijaVTUService,
    normalize_phone_number,
    validate_phone_number,
)
from src.services.transaction_guard import DuplicateInProgressError, TransactionGuard
from src.services.transaction_store import TransactionStore
from src.services.vtu_plans_cache import DataPlan, VTUPlansCache

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/vtu", tags=["VTU"])

service = VTUnaijaVTUService()
plansCache = VTUPlansCache(redis_client=None, vtu_service=service)
redisUrl = (
    os.getenv("REDIS_CLOUD_URL")
    if os.getenv("ENVIRONMENT", "local").strip() == "production"
    else os.getenv("REDIS_URL")
)

# Lazy-init database and transaction store for API routes
_db: Optional[Database] = None
_store: Optional[TransactionStore] = None
_store_init_attempted = False
_guard: Optional[TransactionGuard] = None
_guard_store_bound = False


async def _get_store() -> Optional[TransactionStore]:
    global _db, _store, _store_init_attempted
    if _store is not None:
        return _store
    if _store_init_attempted:
        return None
    _store_init_attempted = True
    try:
        _db = Database()
        await _db.init()
        _store = TransactionStore(_db)
        return _store
    except Exception as exc:
        logger.warning("Failed to init transaction store for API routes: %s", exc)
        return None


async def _get_guard() -> TransactionGuard:
    global _guard, _guard_store_bound
    if _guard is None:
        _guard = TransactionGuard(redis_url=redisUrl)
    if not _guard_store_bound:
        store = await _get_store()
        if store:
            _guard.store = store
            _guard_store_bound = True
    return _guard

networkAliases = {
    "mtn": "mtn",
    "glo": "glo",
    "airtel": "airtel",
    "9mobile": "9mobile",
    "etisalat": "9mobile",
}


class AirtimePurchaseRequest(BaseModel):
    mobile_number: str = Field(..., description="Phone number (08012345678 or +2348012345678)")
    amount: float = Field(..., ge=50, le=50000, description="Airtime amount in Naira")
    network: str = Field(..., description="Network: MTN, GLO, Airtel, 9mobile")

    @validator("mobile_number")
    def validatePhone(cls, value: str) -> str:
        normalized = normalize_phone_number(value)
        if not validate_phone_number(normalized):
            raise ValueError("Invalid phone number format")
        return normalized

    @validator("network")
    def validateNetwork(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in networkAliases:
            raise ValueError("Unsupported network. Use MTN, GLO, Airtel, or 9mobile.")
        return networkAliases[normalized]


class DataPurchaseRequest(BaseModel):
    mobile_number: str = Field(..., description="Phone number (08012345678 or +2348012345678)")
    network: Optional[str] = Field(None, description="Network: MTN, GLO, Airtel, 9mobile")
    plan_code: Optional[str] = Field(None, description="Peyflex plan code")
    network_identifier: Optional[str] = Field(None, description="Peyflex network identifier")
    data_size_mb: Optional[int] = Field(
        None,
        ge=50,
        le=100000,
        description="Preferred data size in MB (used for auto-plan selection)",
    )

    @validator("mobile_number")
    def validatePhone(cls, value: str) -> str:
        normalized = normalize_phone_number(value)
        if not validate_phone_number(normalized):
            raise ValueError("Invalid phone number format")
        return normalized

    @validator("network")
    def validateNetwork(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = value.strip().lower()
        if normalized not in networkAliases:
            raise ValueError("Unsupported network. Use MTN, GLO, Airtel, or 9mobile.")
        return networkAliases[normalized]


def selectBestPlan(plans: List[DataPlan], targetMb: int) -> Optional[DataPlan]:
    candidates = [p for p in plans if p.data_amount_mb > 0]
    if not candidates:
        return None
    candidates.sort(
        key=lambda p: (
            p.data_amount_mb < targetMb,
            abs(p.data_amount_mb - targetMb),
            p.amount,
        )
    )
    return candidates[0]


async def resolveDataPlan(request: DataPurchaseRequest) -> Tuple[str, str, Optional[DataPlan]]:
    explicitPlanProvided = bool(request.plan_code and request.network_identifier)
    autoSelectProvided = bool(request.data_size_mb and request.network)

    if not explicitPlanProvided and not autoSelectProvided:
        raise HTTPException(
            status_code=400,
            detail="Provide either (plan_code + network_identifier) or (network + data_size_mb).",
        )

    if request.plan_code and request.network_identifier:
        return request.plan_code, request.network_identifier, None

    plans = await plansCache.get_all_plans(network=request.network)
    if not plans:
        raise HTTPException(
            status_code=503,
            detail=(
                f"No data plans cached for {request.network}. "
                "Retry shortly or provide plan_code and network_identifier directly."
            ),
        )

    selected = selectBestPlan(plans, int(request.data_size_mb or 0))
    if not selected:
        raise HTTPException(status_code=400, detail="Unable to match request to an available data plan.")

    return selected.plan_code, selected.network_identifier, selected


@router.post("/airtime/purchase", status_code=status.HTTP_200_OK)
async def purchaseAirtime(
    request: AirtimePurchaseRequest,
    idempotencyKey: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> Dict[str, Any]:
    try:
        guard = await _get_guard()
        payloadSignature = {
            "mobile_number": request.mobile_number,
            "amount": request.amount,
            "network": request.network,
        }
        resolvedKey = idempotencyKey or TransactionGuard.build_idempotency_key(
            namespace="api",
            operation="airtime",
            payload=payloadSignature,
        )
        result = await guard.run(
            operation="airtime_purchase",
            idempotency_key=resolvedKey,
            context={"channel": "api", **payloadSignature},
            executor=lambda: service.purchase_airtime(
                mobile_number=request.mobile_number,
                amount=request.amount,
                network=request.network,
            ),
        )
        return {
            "success": True,
            "timestamp": datetime.utcnow().isoformat(),
            "idempotency_key": resolvedKey,
            "result": result,
        }
    except DuplicateInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except VTUAPIException as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Airtime purchase failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Airtime purchase failed due to a system error.")


@router.post("/data/purchase", status_code=status.HTTP_200_OK)
async def purchaseData(
    request: DataPurchaseRequest,
    idempotencyKey: Optional[str] = Header(default=None, alias="Idempotency-Key"),
) -> Dict[str, Any]:
    try:
        guard = await _get_guard()
        planCode, networkIdentifier, selectedPlan = await resolveDataPlan(request)
        payloadSignature = {
            "mobile_number": request.mobile_number,
            "plan_code": planCode,
            "network_identifier": networkIdentifier,
        }
        resolvedKey = idempotencyKey or TransactionGuard.build_idempotency_key(
            namespace="api",
            operation="data",
            payload=payloadSignature,
        )
        result = await guard.run(
            operation="data_purchase",
            idempotency_key=resolvedKey,
            context={"channel": "api", **payloadSignature},
            executor=lambda: service.purchase_data(
                mobile_number=request.mobile_number,
                plan_code=planCode,
                network_identifier=networkIdentifier,
            ),
        )
        return {
            "success": True,
            "timestamp": datetime.utcnow().isoformat(),
            "idempotency_key": resolvedKey,
            "selected_plan": selectedPlan.to_dict() if selectedPlan else None,
            "result": result,
        }
    except DuplicateInProgressError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except VTUAPIException as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Data purchase failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Data purchase failed due to a system error.")


@router.get("/airtime/networks")
async def getAirtimeNetworks() -> Dict[str, List[Dict[str, Any]]]:
    try:
        networks = await service.get_airtime_networks()
        return {"networks": networks}
    except Exception as exc:
        logger.error("Failed to fetch airtime networks: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to fetch airtime networks")


@router.get("/data/networks")
async def getDataNetworks() -> Dict[str, List[Dict[str, Any]]]:
    try:
        networks = await service.get_data_networks()
        return {"networks": networks}
    except Exception as exc:
        logger.error("Failed to fetch data networks: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to fetch data networks")


@router.get("/data/plans/{network_identifier}")
async def getDataPlans(network_identifier: str) -> Dict[str, Any]:
    try:
        plans = await service.get_data_plans(network_identifier)
        return {"network_identifier": network_identifier, "plans": plans}
    except Exception as exc:
        logger.error("Failed to fetch data plans for %s: %s", network_identifier, exc)
        raise HTTPException(status_code=500, detail=f"Failed to fetch data plans for {network_identifier}")


@router.get("/data/plans")
async def getCachedDataPlans(
    network: Optional[str] = Query(default=None, description="mtn|glo|airtel|9mobile"),
    refresh: bool = Query(default=False),
) -> Dict[str, Any]:
    normalizedNetwork = None
    if network is not None:
        key = network.strip().lower()
        if key not in networkAliases:
            raise HTTPException(status_code=400, detail="Unsupported network filter.")
        normalizedNetwork = networkAliases[key]

    plans = await plansCache.get_all_plans(network=normalizedNetwork, force_refresh=refresh)
    return {
        "network": normalizedNetwork,
        "count": len(plans),
        "plans": [plan.to_dict() for plan in plans],
    }


@router.get("/balance")
async def getServiceBalance() -> Dict[str, Any]:
    try:
        return await service.get_balance()
    except VTUAPIException as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to fetch provider balance: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to fetch provider balance")


@router.get("/audit/events")
async def getAuditEvents(limit: int = Query(default=50, ge=1, le=500)) -> Dict[str, Any]:
    guard = await _get_guard()
    events = await guard.get_recent_audit_events(limit=limit)
    return {"count": len(events), "events": events}


@router.get("/health")
async def healthCheck() -> Dict[str, Any]:
    return {
        "status": "healthy",
        "service": "VTU API",
        "timestamp": datetime.utcnow().isoformat(),
        "checks": {
            "peyflex_token_configured": bool(service.api_token),
            "plans_cache_warmed": bool(plansCache._cache_timestamp),
        },
    }


@router.get("/transactions")
async def getTransactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    channel: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    store = await _get_store()
    if not store:
        raise HTTPException(status_code=503, detail="Transaction store unavailable")
    transactions = await store.get_recent(
        limit=limit, offset=offset,
        status_filter=status_filter, channel_filter=channel,
    )
    return {"count": len(transactions), "offset": offset, "transactions": transactions}


@router.get("/transactions/stats")
async def getTransactionStats() -> Dict[str, Any]:
    store = await _get_store()
    if not store:
        raise HTTPException(status_code=503, detail="Transaction store unavailable")
    return await store.get_stats()
