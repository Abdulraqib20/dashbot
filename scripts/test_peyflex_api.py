"""
Live Peyflex API Integration Test — uses PeyflexVTUService directly.
"""

import asyncio
import os
import sys
import json
from pathlib import Path

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.services.peyflex_vtu_service import PeyflexVTUService
from src.services.curl_client import curl_get


def pp(label, data):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    if isinstance(data, (dict, list)):
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))
    else:
        print(data)


async def main():
    print("\n" + "🎂" * 30)
    print("  PEYFLEX API LIVE INTEGRATION TEST")
    print("🎂" * 30)

    svc = PeyflexVTUService()
    print(f"\n  Base URL : {svc.base_url}")
    print(f"  Token    : {svc.api_token[:8]}...{svc.api_token[-4:]}" if svc.api_token and len(svc.api_token) > 12 else "  Token    : NOT SET")
    print(f"  Transport: curl (IPv4)")
    print()

    results = {}

    # 1. Balance
    print("Testing wallet balance...")
    try:
        balance = await svc.get_balance()
        pp("💰 Wallet Balance", balance)
        results["balance"] = True
    except Exception as e:
        print(f"\n❌ Balance: {type(e).__name__}: {e}")
        results["balance"] = False

    # 2. Airtime networks
    print("Testing airtime networks...")
    try:
        networks = await svc.get_airtime_networks()
        pp(f"📡 Airtime Networks ({len(networks)})", networks)
        results["airtime_networks"] = len(networks) > 0
    except Exception as e:
        print(f"\n❌ Airtime networks: {type(e).__name__}: {e}")
        results["airtime_networks"] = False

    # 3. Data networks
    print("Testing data networks...")
    try:
        data_networks = await svc.get_data_networks()
        pp(f"📡 Data Networks ({len(data_networks)})", data_networks)
        results["data_networks"] = len(data_networks) > 0
    except Exception as e:
        print(f"\n❌ Data networks: {type(e).__name__}: {e}")
        results["data_networks"] = False
        data_networks = []

    # 4. Data plans for each network
    for net in data_networks:
        nid = net.get("identifier", "")
        if not nid:
            continue
        print(f"Testing data plans for {nid}...")
        try:
            plans = await svc.get_data_plans(nid)
            headers = [f"  {p.get('plan_code','?')} | ₦{p.get('amount','?')} | {p.get('label','?')}" for p in plans[:5]]
            pp(f"📋 Plans: {nid} ({len(plans)} plans)", "\n".join(headers) if headers else "No plans")
            results[f"plans:{nid}"] = len(plans) > 0
        except Exception as e:
            print(f"\n⚠️ Plans {nid}: {type(e).__name__}: {e}")
            results[f"plans:{nid}"] = False

    # 5. User profile (via curl_get directly)
    print("Testing user profile...")
    try:
        r = await curl_get(
            f"{svc.base_url}/api/user/profile/",
            headers=svc.headers,
            timeout=svc.timeout,
        )
        if r["ok"]:
            pp("👤 User Profile", r["json"])
            results["profile"] = True
        else:
            pp(f"👤 Profile Error (HTTP {r['status_code']})", r["json"] or r["body"][:200])
            results["profile"] = False
    except Exception as e:
        print(f"\n❌ Profile: {type(e).__name__}: {e}")
        results["profile"] = False

    # Summary
    print("\n" + "=" * 60)
    print("  📊 RESULTS SUMMARY")
    print("=" * 60)
    for test, passed in results.items():
        print(f"  {'✅' if passed else '❌'}  {test}")

    total = len(results)
    passed = sum(1 for v in results.values() if v)
    print(f"\n  {passed}/{total} tests passed")
    print()


if __name__ == "__main__":
    asyncio.run(main())
