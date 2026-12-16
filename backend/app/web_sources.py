"""Retrieve external evidence for claim verification.

The retrieval layer intentionally uses narrow, documented APIs and treats
retrieved text as evidence rather than as a verdict. The verification LLM must
still evaluate whether each source supports or contradicts the claim.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import requests


WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
GOOGLE_FACT_CHECK_URL = (
    "https://factchecktools.googleapis.com/v1alpha1/claims:search"
)
USER_AGENT = (
    "ReelVerifier/0.1 "
    "(https://github.com/JustCodebyHK/reel-verify; deployment project)"
)


@dataclass(frozen=True)
class EvidenceSource:
    title: str
    url: str
    snippet: str
    publisher: str
    credibility_score: float
    rating: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _timeout_seconds() -> float:
    try:
        return max(2.0, float(os.getenv("WEB_SOURCE_TIMEOUT", "8")))
    except ValueError:
        return 8.0


def _request_json(
    url: str,
    params: Dict[str, Any],
    extra_headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    headers.update(extra_headers or {})
    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=_timeout_seconds(),
    )
    response.raise_for_status()
    payload = response.json()
    return payload if isinstance(payload, dict) else {}


def _google_fact_check_sources(query: str, limit: int) -> List[EvidenceSource]:
    api_key = os.getenv("GOOGLE_FACTCHECK_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        payload = _request_json(
            GOOGLE_FACT_CHECK_URL,
            {"query": query, "pageSize": max(limit, 5)},
            {"X-Goog-Api-Key": api_key},
        )
    except requests.RequestException as exc:
        status = getattr(exc.response, "status_code", None)
        print(
            "[WebSources] Google Fact Check lookup failed "
            f"(type={type(exc).__name__}, status={status})"
        )
        return []
    except ValueError as exc:
        print(
            "[WebSources] Google Fact Check returned invalid JSON "
            f"(type={type(exc).__name__})"
        )
        return []

    sources: List[EvidenceSource] = []
    for item in payload.get("claims", []):
        if not isinstance(item, dict):
            continue
        review = item.get("claimReview")
        if not isinstance(review, dict):
            continue

        publisher = review.get("publisher") or {}
        rating = review.get("reviewRating") or {}
        claim_reviewed = review.get("claimReviewed") or {}
        title = (
            review.get("title")
            or claim_reviewed.get("text")
            or "Fact-check review"
        )
        url = review.get("url")
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            continue

        textual_rating = rating.get("textualRating") or rating.get("rating")
        publisher_name = publisher.get("name") if isinstance(publisher, dict) else None
        snippet = (
            f"Fact-check publisher: {publisher_name or 'Unknown'}. "
            f"Rating: {textual_rating or 'Not stated'}. "
            f"Reviewed claim: {claim_reviewed.get('text') or query}"
        )
        sources.append(
            EvidenceSource(
                title=str(title),
                url=url,
                snippet=snippet[:1000],
                publisher=str(publisher_name or "Fact-check publisher"),
                credibility_score=0.85,
                rating=str(textual_rating) if textual_rating else None,
            )
        )
        if len(sources) >= limit:
            break
    return sources


def _wikipedia_sources(query: str, limit: int) -> List[EvidenceSource]:
    try:
        payload = _request_json(
            WIKIPEDIA_API_URL,
            {
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": max(limit, 3),
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "inprop": "url",
                "redirects": 1,
                "format": "json",
                "utf8": 1,
            },
        )
    except (requests.RequestException, ValueError) as exc:
        print(f"[WebSources] Wikipedia lookup failed: {exc}")
        return []

    pages = payload.get("query", {}).get("pages", {})
    if not isinstance(pages, dict):
        return []

    ordered_pages = sorted(
        (page for page in pages.values() if isinstance(page, dict)),
        key=lambda page: page.get("index", 999),
    )
    sources: List[EvidenceSource] = []
    for page in ordered_pages:
        title = str(page.get("title", "")).strip()
        url = page.get("fullurl") or page.get("canonicalurl")
        extract = str(page.get("extract", "")).strip()
        if not title or not isinstance(url, str) or not extract:
            continue
        if "disambiguation" in title.lower():
            continue
        sources.append(
            EvidenceSource(
                title=f"Wikipedia: {title}",
                url=url,
                snippet=extract[:1000],
                publisher="Wikipedia",
                credibility_score=0.65,
            )
        )
        if len(sources) >= limit:
            break
    return sources


def find_evidence(query: str, limit: int = 4) -> List[Dict[str, Any]]:
    """Return de-duplicated external evidence for a claim.

    Provider failures are non-fatal. Callers still receive a model assessment
    with an explicit low-confidence/insufficient-evidence outcome when no
    external evidence can be retrieved.
    """
    query = query.strip()
    if not query:
        return []

    limit = max(1, min(limit, 6))
    with ThreadPoolExecutor(max_workers=2) as executor:
        google_future = executor.submit(_google_fact_check_sources, query, 2)
        wikipedia_future = executor.submit(_wikipedia_sources, query, 3)
        provider_results = []
        for future in (google_future, wikipedia_future):
            try:
                provider_results.append(future.result())
            except Exception as exc:
                print(f"[WebSources] Evidence provider failed: {exc}")
                provider_results.append([])

    sources: List[EvidenceSource] = []
    seen_urls = set()
    for provider_sources in provider_results:
        for source in provider_sources:
            if source.url in seen_urls:
                continue
            seen_urls.add(source.url)
            sources.append(source)
            if len(sources) >= limit:
                return [source.as_dict() for source in sources]
    return [source.as_dict() for source in sources]
