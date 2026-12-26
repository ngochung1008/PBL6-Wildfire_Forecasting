"""services/api/routers/assets.py
--------------------------------
REST API SaaS quản lý Tài sản Giám sát (GeoJSON), Hotspot Near Real-Time 10 phút,
và Nhật ký Cảnh báo Đa kênh.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from services.api.core.database import get_db, write_session
from services.api.core.security import get_current_user, legacy_saas_area
from services.api.models.db_models import MonitoredAsset, User
from services.api.repositories.saas_repository import (
    acknowledge_alert_log,
    create_monitored_asset,
    get_monitored_asset,
    list_alert_logs,
    list_monitored_assets,
    list_realtime_hotspots,
    soft_delete_asset,
    update_asset_channels,
)
from services.api.schemas.saas import (
    AlertLogSchema,
    AssetChannelsUpdateRequest,
    AssetCreateRequest,
    MonitoredAssetSchema,
    RealtimeHotspotSchema,
    RealtimeHotspotsResponse,
)
from services.api.services.forecast.service import get_forecast_service

router = APIRouter(prefix="/api/v1", tags=["SaaS Assets, Realtime Hotspots & Alerts"], dependencies=[Depends(legacy_saas_area)])


def _to_asset_schema(asset: MonitoredAsset) -> MonitoredAssetSchema:
    return MonitoredAssetSchema(
        id=asset.id,
        org_id=asset.org_id,
        name=asset.name,
        asset_type=asset.asset_type,
        geojson=json.loads(asset.geojson_raw),
        area_ha=asset.area_ha,
        province=asset.province,
        ecoregion=asset.ecoregion,
        alert_threshold=asset.alert_threshold,
        alert_channels=json.loads(asset.alert_channels_json or "{}"),
        created_at=asset.created_at.isoformat() if asset.created_at else "",
    )


@router.get("/assets", response_model=List[MonitoredAssetSchema])
def get_org_assets(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[MonitoredAssetSchema]:
    org_scope = None if user.role == "admin" else user.org_id
    return [_to_asset_schema(a) for a in list_monitored_assets(db, org_id=org_scope)]


@router.post("/assets", response_model=MonitoredAssetSchema, status_code=status.HTTP_201_CREATED)
def create_org_asset(
    payload: AssetCreateRequest,
    user: User = Depends(get_current_user),
) -> MonitoredAssetSchema:
    try:
        with write_session() as db:
            asset = create_monitored_asset(
                db,
                org_id=user.org_id,
                name=payload.name.strip(),
                geojson_obj=payload.geojson,
                asset_type=payload.asset_type,
                province=payload.province.strip(),
                ecoregion=payload.ecoregion.strip(),
                alert_threshold=payload.alert_threshold,
                alert_channels=payload.alert_channels.model_dump(),
            )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_asset_schema(asset)


@router.get("/assets/{asset_id}/risk")
def get_asset_risk_assessment(
    asset_id: int,
    date: Optional[str] = Query(None),
    live: bool = Query(False),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    org_scope = None if user.role == "admin" else user.org_id
    asset = get_monitored_asset(db, asset_id, org_id=org_scope)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy tài sản giám sát.")

    geojson_obj = json.loads(asset.geojson_raw)
    service = get_forecast_service()
    risk = service.intersect_asset(
        geojson_obj=geojson_obj,
        requested_date=date,
        asset_name=asset.name,
        live=live,
    )
    return {
        "asset": _to_asset_schema(asset).model_dump(),
        "forecast_risk": {
            "issue_date": risk["issue_date"],
            "target_date": risk["target_date"],
            "highest_risk_tier": risk["highest_risk_tier"],
            "max_core_probability": risk["max_core_probability"],
            "max_buffer_probability": risk["max_buffer_probability"],
            "alert_triggered": risk["max_core_probability"] >= asset.alert_threshold or risk["alert_triggered"],
            "core_cell_count": risk["core_cell_count"],
            "buffer_30km_cell_count": risk["buffer_30km_cell_count"],
        },
    }


@router.patch("/assets/{asset_id}/channels", response_model=MonitoredAssetSchema)
def update_org_asset_channels(
    asset_id: int,
    payload: AssetChannelsUpdateRequest,
    user: User = Depends(get_current_user),
) -> MonitoredAssetSchema:
    org_scope = None if user.role == "admin" else user.org_id
    with write_session() as db:
        asset = get_monitored_asset(db, asset_id, org_id=org_scope)
        if asset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy tài sản giám sát.")
        updated = update_asset_channels(
            db,
            asset,
            alert_threshold=payload.alert_threshold,
            alert_channels=payload.alert_channels.model_dump(exclude_unset=True) if payload.alert_channels else None,
        )
    return _to_asset_schema(updated)


@router.delete("/assets/{asset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_org_asset(
    asset_id: int,
    user: User = Depends(get_current_user),
) -> None:
    org_scope = None if user.role == "admin" else user.org_id
    with write_session() as db:
        asset = get_monitored_asset(db, asset_id, org_id=org_scope)
        if asset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy tài sản giám sát.")
        soft_delete_asset(db, asset)


@router.get("/hotspots/realtime", response_model=RealtimeHotspotsResponse)
def get_realtime_hotspots(
    limit: int = Query(150, ge=1, le=500),
    include_noise: bool = Query(True),
    db: Session = Depends(get_db),
) -> RealtimeHotspotsResponse:
    rows = list_realtime_hotspots(db, limit=limit, include_noise=include_noise)
    items = [
        RealtimeHotspotSchema(
            id=r.id,
            source=r.source,
            slot_utc=r.slot_utc,
            lat=r.lat,
            lon=r.lon,
            grid_id=r.grid_id,
            brightness_k=r.brightness_k,
            frp_mw=r.frp_mw,
            confidence=r.confidence,
            persistence_count=r.persistence_count,
            is_industrial_noise=r.is_industrial_noise,
            noise_source_id=r.noise_source_id,
            status=r.status,  # type: ignore[arg-type]
            created_at=r.created_at.isoformat() if r.created_at else "",
        )
        for r in rows
    ]
    verified_cnt = sum(1 for x in items if x.status == "verified_multi_frame")
    noise_cnt = sum(1 for x in items if x.is_industrial_noise)
    return RealtimeHotspotsResponse(
        total=len(items),
        verified_count=verified_cnt,
        filtered_noise_count=noise_cnt,
        items=items,
    )


@router.get("/alerts", response_model=List[AlertLogSchema])
def get_org_alerts(
    limit: int = Query(50, ge=1, le=200),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[AlertLogSchema]:
    org_scope = None if user.role == "admin" else user.org_id
    rows = list_alert_logs(db, org_id=org_scope, limit=limit)
    return [
        AlertLogSchema(
            id=r.id,
            org_id=r.org_id,
            asset_id=r.asset_id,
            hotspot_id=r.hotspot_id,
            severity=r.severity,
            channel=r.channel,
            recipient=r.recipient,
            payload=json.loads(r.payload_json or "{}"),
            status=r.status,
            created_at=r.created_at.isoformat() if r.created_at else "",
        )
        for r in rows
    ]


@router.post("/alerts/{alert_id}/ack", response_model=AlertLogSchema)
def acknowledge_alert(
    alert_id: int,
    user: User = Depends(get_current_user),
) -> AlertLogSchema:
    org_scope = None if user.role == "admin" else user.org_id
    with write_session() as db:
        row = acknowledge_alert_log(db, alert_id=alert_id, user_id=user.id, org_id=org_scope)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy cảnh báo.")
    return AlertLogSchema(
        id=row.id,
        org_id=row.org_id,
        asset_id=row.asset_id,
        hotspot_id=row.hotspot_id,
        severity=row.severity,
        channel=row.channel,
        recipient=row.recipient,
        payload=json.loads(row.payload_json or "{}"),
        status=row.status,
        created_at=row.created_at.isoformat() if row.created_at else "",
    )
