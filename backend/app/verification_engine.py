"""
Active Verification Engine - LLM Knowledge Based
Uses LLM's internal knowledge for verification since web search is unreliable.
"""
import json
from typing import List, Dict, Optional
from dataclasses import dataclass
from llama_cpp import Llama


@dataclass
class Source:
    title: str
    url: str
    snippet: str
    credibility_score: float


@dataclass
class VerificationResult:
    claim: str
    verdict: str
    confidence: float
    reasoning: str
    sources: List


class VerificationEngine:
    def __init__(self, llm=None):
        self.llm = llm

    def verify_claims(self, claims: List[str]):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=3) as executor:
            return list(executor.map(self.verify_claim, claims))

    def verify_claim(self, claim: str):
        if self.llm:
            return self._llm_verify(claim)
        return self._fallback_verify(claim)

    def _llm_verify(self, claim: str):
        """Use LLM's internal knowledge for verification - optimized for speed."""
        prompt = (
            'Fact-check: "' + claim + '"\n\n'
            'JSON only:\n'
            '{"verdict": "Verified|False|Misleading|Insufficient Evidence", '
            '"confidence": 0.0-1.0, '
            '"reasoning": "Brief analysis with specific facts from training knowledge."}'
        )

        try:
            response = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1, max_tokens=200, response_format={"type": "json_object"}
            )
            raw = response["choices"][0]["message"]["content"]
            # Handle Unicode issues
            raw = raw.encode('ascii', 'ignore').decode('ascii')
            print(f"LLM raw response: {raw}")
            data = json.loads(raw)
            
            class Result:
                pass
            r = type('Result', (), {
                'claim': claim,
                'verdict': data.get('verdict', 'Insufficient Evidence'),
                'confidence': float(data.get('confidence', 0.0)),
                'reasoning': data.get('reasoning', ''),
                'sources': []
            })()
            print(f"Created Result with claim: {r.claim}")
            return r
        except Exception as e:
            print(f"LLM verify error: {e}")
            import traceback
            traceback.print_exc()
            return self._fallback_verify(claim)

    def _fallback_verify(self, claim: str):
        class Result:
            pass
        r = type('Result', (), {
            'claim': claim,
            'verdict': 'Insufficient Evidence',
            'confidence': 0.0,
            'reasoning': 'LLM verification unavailable.',
            'sources': []
        })()
        return r


def verify_claims_active(claims: List[str], llm=None):
    engine = VerificationEngine(llm=llm)
    results = [engine.verify_claim(c) for c in claims]
    return [{
        "claim": r.claim,
        "status": f"{r.verdict} (Confidence: {r.confidence:.0%})",
        "reasoning": r.reasoning,
        "sources": []
    } for r in results]