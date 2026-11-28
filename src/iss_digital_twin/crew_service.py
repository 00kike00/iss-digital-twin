from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional, TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LL2_ISS_URL = "https://ll.thespacedevs.com/2.2.0/spacestation/4/?format=json"
DEFAULT_CACHE_PATH = Path(".cache/iss_crew.json")
CACHE_TTL_SECONDS = 6 * 3600  # 6 horas (máx. 4 req/día frente al límite de 15/hora)


class CrewMember(TypedDict):
    id: int
    name: str
    role: str
    agency: str
    expedition: str
    priority: int


class CrewState(TypedDict):
    count: int
    expeditions: List[str]
    crew: List[CrewMember]
    updated_at: str
    stale: bool


def _parse_station_payload(raw: dict) -> CrewState:
    expeditions: List[str] = []
    seen_ids: set[int] = set()
    members: List[CrewMember] = []

    for exp in raw.get("active_expeditions", []):
        exp_name = exp.get("name", "ISS Expedition")
        if exp_name not in expeditions:
            expeditions.append(exp_name)

        for entry in exp.get("crew", []):
            astro = entry.get("astronaut") or {}
            astro_id = astro.get("id")
            if astro_id is not None and astro_id in seen_ids:
                continue
            if astro_id is not None:
                seen_ids.add(astro_id)

            role_data = entry.get("role") or {}
            if isinstance(role_data, dict):
                role_name = role_data.get("role", "Flight Engineer")
                priority = int(role_data.get("priority", 99))
            else:
                role_name = str(role_data)
                priority = 99

            agency_data = astro.get("agency") or {}
            agency = (
                agency_data.get("abbrev")
                or agency_data.get("name")
                or "N/A"
            )

            members.append(
                {
                    "id": astro_id or 0,
                    "name": astro.get("name", "Unknown"),
                    "role": role_name,
                    "agency": agency,
                    "expedition": exp_name,
                    "priority": priority,
                }
            )

    # Ordena por jerarquía: Commander -> Pilot -> Flight Engineer
    members.sort(key=lambda m: (m["priority"], m["name"]))

    return {
        "count": len(members),
        "expeditions": expeditions,
        "crew": members,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "stale": False,
    }


def _read_cache(cache_path: Path) -> Optional[CrewState]:
    if not cache_path.exists():
        return None
    try:
        data: CrewState = json.loads(cache_path.read_text(encoding="utf-8"))
        return data
    except (json.JSONDecodeError, OSError):
        return None


def _is_fresh(cached: CrewState, ttl_seconds: int) -> bool:
    try:
        fetched = datetime.fromisoformat(cached["updated_at"])
        age = (datetime.now(timezone.utc) - fetched).total_seconds()
        return age < ttl_seconds
    except (KeyError, ValueError, TypeError):
        return False


def get_iss_crew(
    cache_path: Path = DEFAULT_CACHE_PATH,
    ttl_seconds: int = CACHE_TTL_SECONDS,
    force_refresh: bool = False,
) -> CrewState:
    cached = _read_cache(cache_path)

    if cached and not force_refresh and _is_fresh(cached, ttl_seconds):
        return cached

    req = Request(
        LL2_ISS_URL,
        headers={
            "User-Agent": "ISS-Digital-Twin/1.0 (telemetry-client)",
            "Accept": "application/json",
        },
    )

    try:
        with urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        state = _parse_station_payload(raw)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return state

    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        if cached:
            cached["stale"] = True
            return cached
        return {
            "count": 0,
            "expeditions": [],
            "crew": [],
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "stale": True,
        }