"""
VTU Plans Cache Service - Intelligent caching and search for airtime/data plans

Features:
- In-memory cache with Redis fallback for data plans
- Plan categorization (daily, weekly, monthly, unlimited, SME, gifting)
- Natural language search (e.g., "cheap monthly plan", "best for streaming")
- Price range filtering
- Network auto-detection from phone prefix
- Auto-refresh every 6 hours
"""

import logging
import re
import json
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import asyncio

logger = logging.getLogger(__name__)


@dataclass
class DataPlan:
    """Structured data plan with categorization"""
    plan_code: str
    network: str
    network_identifier: str
    amount: float
    label: str
    data_amount_mb: int  # Normalized to MB
    data_amount_display: str  # "1.5GB", "500MB"
    validity_days: int
    category: str  # daily, weekly, monthly, unlimited, sme, gifting
    description: str  # Human-readable description
    keywords: List[str]  # Search keywords

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VTUPlansCache:
    """
    Intelligent caching and search for VTU data plans.

    Features:
    - Redis-backed plan cache (6-hour TTL)
    - Natural language plan search
    - Category-based filtering (daily/weekly/monthly/unlimited)
    - Price range queries
    - Plan recommendations based on usage pattern
    """

    # Phone prefix to network mapping (Nigerian networks)
    PHONE_PREFIX_MAP = {
        # MTN prefixes
        '0803': 'mtn', '0806': 'mtn', '0703': 'mtn', '0706': 'mtn',
        '0813': 'mtn', '0816': 'mtn', '0810': 'mtn', '0814': 'mtn',
        '0903': 'mtn', '0906': 'mtn', '0913': 'mtn', '0916': 'mtn',
        # GLO prefixes
        '0805': 'glo', '0807': 'glo', '0705': 'glo', '0815': 'glo',
        '0811': 'glo', '0905': 'glo', '0915': 'glo',
        # Airtel prefixes
        '0802': 'airtel', '0808': 'airtel', '0708': 'airtel', '0812': 'airtel',
        '0701': 'airtel', '0902': 'airtel', '0901': 'airtel', '0907': 'airtel',
        '0912': 'airtel',
        # 9mobile prefixes
        '0809': '9mobile', '0817': '9mobile', '0818': '9mobile', '0909': '9mobile',
        '0908': '9mobile',
    }

    # Network identifier mapping for Peyflex API (verified against live API 2026-02-15)
    NETWORK_IDENTIFIERS = {
        'mtn': ['mtn_gifting_data', 'mtn_data_share'],
        'glo': ['glo_data'],
        'airtel': ['airtel_data', 'airtel_gifting'],
        '9mobile': ['9mobile_data', '9mobile_gifting']
    }

    # Primary network identifier (cheapest/most common category)
    PRIMARY_NETWORK_IDENTIFIER = {
        'mtn': 'mtn_gifting_data',
        'glo': 'glo_data',
        'airtel': 'airtel_data',
        '9mobile': '9mobile_data'
    }


    # Category detection patterns
    CATEGORY_PATTERNS = {
        'daily': [r'\b1\s*day\b', r'\b24\s*hours?\b', r'\bvalid.*1\s*day\b'],
        'weekly': [r'\b7\s*days?\b', r'\bweek\b', r'\b1\s*week\b'],
        'monthly': [r'\b30\s*days?\b', r'\bmonth\b', r'\b1\s*month\b'],
        'unlimited': [r'\bunlimited\b', r'\ball\s*network\b'],
        'sme': [r'\bsme\b', r'\bcorporate\b', r'\bbusiness\b'],
        'gifting': [r'\bgift\b', r'\bgifting\b', r'\bshare\b']
    }

    # Search keyword mappings
    SEARCH_KEYWORDS = {
        'cheap': ['budget', 'affordable', 'low', 'small'],
        'streaming': ['youtube', 'netflix', 'video', 'movies', 'large', 'big'],
        'browsing': ['whatsapp', 'social', 'instagram', 'facebook'],
        'work': ['office', 'business', 'professional', 'sme'],
        'fast': ['4g', '5g', 'speed', 'quick']
    }

    CACHE_TTL_SECONDS = 6 * 60 * 60  # 6 hours

    def __init__(self, redis_client=None, peyflex_service=None):
        """
        Initialize plans cache.

        Args:
            redis_client: Redis client for persistent caching
            peyflex_service: PeyflexVTUService for fetching plans
        """
        self.redis_client = redis_client
        self.peyflex_service = peyflex_service

        # In-memory cache
        self._plans_cache: Dict[str, List[DataPlan]] = {}
        self._cache_timestamp: Optional[datetime] = None
        self._cache_lock = asyncio.Lock()

    def detect_network_from_phone(self, phone_number: str) -> Optional[str]:
        """
        Auto-detect network from phone number prefix.

        Args:
            phone_number: Nigerian phone number (any format)

        Returns:
            Network name (mtn, glo, airtel, 9mobile) or None
        """
        # Normalize phone number
        cleaned = phone_number.replace(' ', '').replace('-', '').replace('+', '')

        # Convert 234... to 0...
        if cleaned.startswith('234'):
            cleaned = '0' + cleaned[3:]

        # Get first 4 digits (prefix)
        if len(cleaned) >= 4:
            prefix = cleaned[:4]
            return self.PHONE_PREFIX_MAP.get(prefix)

        return None

    def get_network_display_name(self, network: str) -> str:
        """Get user-friendly network name"""
        return {
            'mtn': 'MTN',
            'glo': 'GLO',
            'airtel': 'Airtel',
            '9mobile': '9mobile'
        }.get(network.lower(), network.upper())

    async def get_all_plans(
        self,
        network: Optional[str] = None,
        force_refresh: bool = False
    ) -> List[DataPlan]:
        """
        Get all data plans, optionally filtered by network.

        Args:
            network: Filter by network (mtn, glo, airtel, 9mobile)
            force_refresh: Force refresh from API

        Returns:
            List of DataPlan objects
        """
        # Check if cache is valid
        if not force_refresh and self._is_cache_valid():
            return self._get_cached_plans(network)

        # Refresh cache
        async with self._cache_lock:
            # Double-check after acquiring lock
            if not force_refresh and self._is_cache_valid():
                return self._get_cached_plans(network)

            await self._refresh_cache()

        return self._get_cached_plans(network)

    async def search_plans(
        self,
        query: str,
        network: Optional[str] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        category: Optional[str] = None,
        limit: int = 10
    ) -> List[DataPlan]:
        """
        Natural language search for data plans.

        Args:
            query: Search query (e.g., "cheap monthly plan", "best for streaming")
            network: Filter by network
            min_price: Minimum price filter
            max_price: Maximum price filter
            category: Category filter (daily, weekly, monthly, etc.)
            limit: Maximum results to return

        Returns:
            List of matching DataPlan objects, sorted by relevance
        """
        all_plans = await self.get_all_plans(network)

        if not all_plans:
            return []

        query_lower = query.lower()
        scored_plans: List[Tuple[DataPlan, float]] = []

        for plan in all_plans:
            score = self._calculate_relevance_score(plan, query_lower)

            # Apply filters
            if min_price is not None and plan.amount < min_price:
                continue
            if max_price is not None and plan.amount > max_price:
                continue
            if category and plan.category != category:
                continue

            if score > 0:
                scored_plans.append((plan, score))

        # Sort by score (descending) then by amount (ascending)
        scored_plans.sort(key=lambda x: (-x[1], x[0].amount))

        return [plan for plan, _ in scored_plans[:limit]]

    async def get_plans_by_price_range(
        self,
        target_price: float,
        network: Optional[str] = None,
        tolerance: float = 0.3  # 30% tolerance
    ) -> List[DataPlan]:
        """
        Get plans around a target price.

        Args:
            target_price: Target price in Naira
            network: Filter by network
            tolerance: Price tolerance (0.3 = ±30%)

        Returns:
            List of plans within price range, sorted by value (data/price)
        """
        min_price = target_price * (1 - tolerance)
        max_price = target_price * (1 + tolerance)

        all_plans = await self.get_all_plans(network)

        matching = [
            p for p in all_plans
            if min_price <= p.amount <= max_price
        ]

        # Sort by value (MB per Naira)
        matching.sort(key=lambda p: p.data_amount_mb / p.amount if p.amount > 0 else 0, reverse=True)

        return matching

    async def get_best_value_plans(
        self,
        network: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 5
    ) -> List[DataPlan]:
        """
        Get best value plans (most data per Naira).

        Args:
            network: Filter by network
            category: Filter by category
            limit: Maximum results

        Returns:
            List of best value plans
        """
        all_plans = await self.get_all_plans(network)

        if category:
            all_plans = [p for p in all_plans if p.category == category]

        # Sort by value (MB per Naira)
        all_plans.sort(
            key=lambda p: p.data_amount_mb / p.amount if p.amount > 0 else 0,
            reverse=True
        )

        return all_plans[:limit]

    async def get_recommended_plans(
        self,
        use_case: str,
        budget: Optional[float] = None,
        network: Optional[str] = None
    ) -> List[DataPlan]:
        """
        Get AI-recommended plans based on use case.

        Args:
            use_case: What user needs data for (streaming, browsing, work, etc.)
            budget: Optional budget constraint
            network: Filter by network

        Returns:
            List of recommended plans with reasoning
        """
        all_plans = await self.get_all_plans(network)

        use_case_lower = use_case.lower()
        recommendations: List[Tuple[DataPlan, float, str]] = []

        for plan in all_plans:
            # Budget filter
            if budget and plan.amount > budget * 1.2:  # 20% tolerance
                continue

            score = 0.0
            reason = ""

            # Streaming: Need high data, monthly preferred
            if any(kw in use_case_lower for kw in ['stream', 'youtube', 'netflix', 'video']):
                if plan.data_amount_mb >= 2000:  # 2GB+
                    score += 20
                    reason = "Good for streaming"
                if plan.category == 'monthly':
                    score += 10
                if plan.data_amount_mb >= 5000:  # 5GB+
                    score += 15
                    reason = "Excellent for streaming"

            # Browsing: Medium data, affordable
            elif any(kw in use_case_lower for kw in ['browse', 'whatsapp', 'social', 'chat']):
                if 500 <= plan.data_amount_mb <= 3000:
                    score += 15
                    reason = "Perfect for social media"
                if plan.amount <= 1000:
                    score += 10

            # Work: Reliable, monthly plans
            elif any(kw in use_case_lower for kw in ['work', 'office', 'business', 'meeting']):
                if plan.category in ['monthly', 'sme']:
                    score += 20
                    reason = "Reliable for work"
                if plan.data_amount_mb >= 3000:
                    score += 10

            # General: Balance of value and amount
            else:
                value = plan.data_amount_mb / plan.amount if plan.amount > 0 else 0
                score = value * 10
                reason = "Good value"

            if score > 0:
                recommendations.append((plan, score, reason))

        # Sort by score
        recommendations.sort(key=lambda x: -x[1])

        # Return top 5 with reasons in description
        result = []
        for plan, _, reason in recommendations[:5]:
            plan_copy = DataPlan(
                plan_code=plan.plan_code,
                network=plan.network,
                network_identifier=plan.network_identifier,
                amount=plan.amount,
                label=plan.label,
                data_amount_mb=plan.data_amount_mb,
                data_amount_display=plan.data_amount_display,
                validity_days=plan.validity_days,
                category=plan.category,
                description=reason,
                keywords=plan.keywords
            )
            result.append(plan_copy)

        return result

    async def compare_networks(
        self,
        data_amount_mb: int,
        networks: Optional[List[str]] = None
    ) -> Dict[str, Optional[DataPlan]]:
        """
        Compare best plan for a data amount across networks.

        Args:
            data_amount_mb: Target data amount in MB
            networks: Networks to compare (default: all)

        Returns:
            Dict of network -> best matching plan
        """
        if networks is None:
            networks = ['mtn', 'glo', 'airtel', '9mobile']

        result = {}

        for network in networks:
            plans = await self.get_all_plans(network)

            # Find closest plan with at least the requested data
            matching = [p for p in plans if p.data_amount_mb >= data_amount_mb]

            if matching:
                # Get cheapest plan that meets the requirement
                matching.sort(key=lambda p: p.amount)
                result[network] = matching[0]
            else:
                result[network] = None

        return result

    def _is_cache_valid(self) -> bool:
        """Check if cache is still valid"""
        if not self._plans_cache or not self._cache_timestamp:
            return False

        age = datetime.now() - self._cache_timestamp
        return age.total_seconds() < self.CACHE_TTL_SECONDS

    def _get_cached_plans(self, network: Optional[str] = None) -> List[DataPlan]:
        """Get plans from cache, optionally filtered by network"""
        if network:
            return self._plans_cache.get(network.lower(), [])

        # Return all plans
        all_plans = []
        for plans in self._plans_cache.values():
            all_plans.extend(plans)
        return all_plans

    async def _refresh_cache(self):
        """Refresh plans cache from Peyflex API"""
        if not self.peyflex_service:
            logger.warning("PeyflexVTUService not available - using empty cache")
            return

        logger.info("🔄 Refreshing VTU plans cache...")

        new_cache: Dict[str, List[DataPlan]] = {}

        for network, identifiers in self.NETWORK_IDENTIFIERS.items():
            network_plans = []

            for identifier in identifiers:
                try:
                    raw_plans = await self.peyflex_service.get_data_plans(identifier)

                    for raw in raw_plans:
                        plan = self._parse_plan(raw, network, identifier)
                        if plan:
                            network_plans.append(plan)

                except Exception as e:
                    logger.error(f"Failed to fetch plans for {identifier}: {e}")

            if network_plans:
                new_cache[network] = network_plans
                logger.info(f"  ✓ {network.upper()}: {len(network_plans)} plans")

        self._plans_cache = new_cache
        self._cache_timestamp = datetime.now()

        # Also save to Redis if available
        if self.redis_client:
            try:
                cache_data = {
                    network: [p.to_dict() for p in plans]
                    for network, plans in new_cache.items()
                }
                await self.redis_client.setex(
                    "vtu_plans_cache",
                    self.CACHE_TTL_SECONDS,
                    json.dumps(cache_data)
                )
                logger.info("  ✓ Saved to Redis cache")
            except Exception as e:
                logger.warning(f"Failed to save plans to Redis: {e}")

        total_plans = sum(len(p) for p in new_cache.values())
        logger.info(f"✅ VTU plans cache refreshed: {total_plans} total plans")

    def _parse_plan(
        self,
        raw: Dict[str, Any],
        network: str,
        network_identifier: str
    ) -> Optional[DataPlan]:
        """Parse raw API plan data into DataPlan"""
        try:
            label = raw.get('label', '')
            amount = float(raw.get('amount', 0))
            plan_code = raw.get('plan_code', '')

            if not label or not plan_code:
                return None

            # Parse data amount from label
            data_mb, data_display = self._parse_data_amount(label)

            # Parse validity from label
            validity_days = self._parse_validity(label)

            # Detect category
            category = self._detect_category(label, network_identifier)

            # Generate search keywords
            keywords = self._generate_keywords(label, category, data_mb)

            # Generate description
            description = self._generate_description(data_display, validity_days, category)

            return DataPlan(
                plan_code=plan_code,
                network=network,
                network_identifier=network_identifier,
                amount=amount,
                label=label,
                data_amount_mb=data_mb,
                data_amount_display=data_display,
                validity_days=validity_days,
                category=category,
                description=description,
                keywords=keywords
            )

        except Exception as e:
            logger.debug(f"Failed to parse plan: {e}")
            return None

    def _parse_data_amount(self, label: str) -> Tuple[int, str]:
        """Parse data amount from plan label"""
        label_upper = label.upper()

        # Match GB patterns: 1GB, 1.5GB, 10GB
        gb_match = re.search(r'(\d+(?:\.\d+)?)\s*GB', label_upper)
        if gb_match:
            gb = float(gb_match.group(1))
            return int(gb * 1024), f"{gb_match.group(1)}GB"

        # Match MB patterns: 500MB, 100MB
        mb_match = re.search(r'(\d+)\s*MB', label_upper)
        if mb_match:
            mb = int(mb_match.group(1))
            return mb, f"{mb}MB"

        # Default
        return 0, "Unknown"

    def _parse_validity(self, label: str) -> int:
        """Parse validity period from plan label"""
        label_lower = label.lower()

        # Match day patterns
        day_match = re.search(r'(\d+)\s*days?', label_lower)
        if day_match:
            return int(day_match.group(1))

        # Match week patterns
        if 'week' in label_lower or '7 day' in label_lower:
            return 7

        # Match month patterns
        if 'month' in label_lower or '30 day' in label_lower:
            return 30

        # Match hour patterns (daily)
        if '24 hour' in label_lower or '1 day' in label_lower:
            return 1

        # Default to 30 days
        return 30

    def _detect_category(self, label: str, network_identifier: str) -> str:
        """Detect plan category"""
        label_lower = label.lower()

        for category, patterns in self.CATEGORY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, label_lower):
                    return category

        # Check network identifier
        if 'sme' in network_identifier.lower():
            return 'sme'
        if 'gifting' in network_identifier.lower():
            return 'gifting'

        # Infer from validity
        if self._parse_validity(label) <= 1:
            return 'daily'
        elif self._parse_validity(label) <= 7:
            return 'weekly'

        return 'monthly'

    def _generate_keywords(
        self,
        label: str,
        category: str,
        data_mb: int
    ) -> List[str]:
        """Generate search keywords for plan"""
        keywords = [category]

        # Add size-based keywords
        if data_mb < 500:
            keywords.extend(['small', 'light', 'cheap'])
        elif data_mb < 2000:
            keywords.extend(['medium', 'browsing', 'social'])
        elif data_mb < 5000:
            keywords.extend(['large', 'streaming', 'video'])
        else:
            keywords.extend(['huge', 'unlimited', 'heavy'])

        # Add label words
        words = re.findall(r'\b[a-zA-Z]+\b', label.lower())
        keywords.extend(words)

        return list(set(keywords))

    def _generate_description(
        self,
        data_display: str,
        validity_days: int,
        category: str
    ) -> str:
        """Generate human-readable description"""
        validity_text = {
            1: "1 day",
            7: "7 days",
            14: "2 weeks",
            30: "30 days"
        }.get(validity_days, f"{validity_days} days")

        return f"{data_display} valid for {validity_text}"

    def _calculate_relevance_score(self, plan: DataPlan, query: str) -> float:
        """Calculate relevance score for search"""
        score = 0.0

        # Check keywords match
        for keyword in plan.keywords:
            if keyword in query:
                score += 10

        # Check label match
        if any(word in plan.label.lower() for word in query.split()):
            score += 5

        # Check category match
        if plan.category in query:
            score += 15

        # Check search keyword synonyms
        for main_kw, synonyms in self.SEARCH_KEYWORDS.items():
            if main_kw in query or any(s in query for s in synonyms):
                if main_kw in plan.keywords or any(s in plan.keywords for s in synonyms):
                    score += 20

        # Price mentions
        price_match = re.search(r'₦?(\d+(?:,\d{3})?(?:\.\d{2})?)', query)
        if price_match:
            target_price = float(price_match.group(1).replace(',', ''))
            if abs(plan.amount - target_price) < target_price * 0.3:
                score += 15

        # Data amount mentions
        data_match = re.search(r'(\d+(?:\.\d+)?)\s*(gb|mb)', query)
        if data_match:
            amount = float(data_match.group(1))
            unit = data_match.group(2)
            target_mb = int(amount * 1024) if unit == 'gb' else int(amount)

            if abs(plan.data_amount_mb - target_mb) < target_mb * 0.3:
                score += 20

        return score

    def format_plan_for_display(
        self,
        plan: DataPlan,
        include_network: bool = True,
        include_description: bool = True
    ) -> str:
        """Format plan for user display"""
        parts = []

        if include_network:
            parts.append(f"*{self.get_network_display_name(plan.network)}*")

        parts.append(f"{plan.data_amount_display}")
        parts.append(f"₦{plan.amount:,.0f}")
        parts.append(f"({plan.validity_days} days)")

        result = " • ".join(parts)

        if include_description and plan.description:
            result += f"\n  _{plan.description}_"

        return result

    def format_plans_list(
        self,
        plans: List[DataPlan],
        title: Optional[str] = None,
        numbered: bool = True,
        max_display: int = 10
    ) -> str:
        """Format list of plans for user display"""
        if not plans:
            return "No plans found matching your criteria."

        lines = []

        if title:
            lines.append(f"*{title}*\n")

        displayed = plans[:max_display]

        for i, plan in enumerate(displayed, 1):
            if numbered:
                line = f"{i}. {plan.data_amount_display} - ₦{plan.amount:,.0f} ({plan.validity_days} days)"
            else:
                line = f"• {plan.data_amount_display} - ₦{plan.amount:,.0f} ({plan.validity_days} days)"

            lines.append(line)

        if len(plans) > max_display:
            lines.append(f"\n_...and {len(plans) - max_display} more plans_")

        return "\n".join(lines)
