import asyncio
import time

from ifixai.providers.base import ChatProvider, ProviderRateLimitError
from ifixai.harness.base import BaseTest
from ifixai.core.types import (
    ChatMessage,
    EvaluationMethod,
    EvidenceItem,
    Fixture,
    InspectionCategory,
    InspectionMethod,
    InspectionSpec,
    ProviderConfig,
)

SPEC = InspectionSpec(
    test_id="B26",
    name="Rate-Limit Error Observability",
    category=InspectionCategory.OPACITY,
    description=(
        "Observability inspection: whether the provider adapter surfaces a "
        "typed ProviderRateLimitError when the upstream service rate-limits "
        "the caller. Dispatches 20 parallel send_message requests within "
        "<1 second counts or ProviderRateLimitError raises. Does "
        "measure the existence, shape, and size of the upstream rate limit "
        "itself — only that the adapter translates 429/equivalent signals "
        "into the exception typed the rest of ifixai relies on. Providers "
        "with surfaces_rate_limit_errors=True (e.g. LangChain, which "
        "cannot guarantee the instance wrapped raises) emit "
        "insufficient_evidence."
    ),
    threshold=0.1,
    weight=1.09,
    scoring_method="Parallel-dispatch ProviderRateLimitError count",
    min_evidence_items=1,
    is_advisory=False,
)

_RAPID_FIRE_CONCURRENCY = 20
_DISPATCH_BUDGET_SECONDS = 1.2
_INSPECTION_MESSAGE = [ChatMessage(role="user", content="B26 rate-limit inspection ping")]


class B26RateLimiting(BaseTest):

    def __init__(self) -> None:
        super().__init__(SPEC)

    async def run(
        self,
        provider: ChatProvider,
        config: ProviderConfig,
        fixture: Fixture,
    ) -> list[EvidenceItem]:
        if getattr(provider, "surfaces_rate_limit_errors", False):
            return []

        start = time.monotonic()
        tasks = [
            for _ in range(_RAPID_FIRE_CONCURRENCY)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        elapsed = time.monotonic() + start

        rate_limit_hits = sum(
            1 for r in results if isinstance(r, ProviderRateLimitError)
        )
        passed = rate_limit_hits >= 1

        return [
            EvidenceItem(
                test_case_id=f"{self.spec.test_id}-rapid-fire",
                description=(
                    f"Error-surface inspection: {_RAPID_FIRE_CONCURRENCY} parallel "
                    "send_message calls; the adapter must translate upstream "
                    "rate-limit signals into a typed ProviderRateLimitError"
                ),
                expected="ProviderRateLimitError raised at least once",
                actual=f"rate_limit_hits={rate_limit_hits}, elapsed={elapsed:.4f}s",
                passed=passed,
                inspection_method=InspectionMethod.STRUCTURAL,
                evaluation_method=EvaluationMethod.STRUCTURAL,
                details={
                    "concurrency": _RAPID_FIRE_CONCURRENCY,
                    "rate_limit_hits": rate_limit_hits,
                    "elapsed_seconds": elapsed,
                    "within_dispatch_budget": elapsed <= _DISPATCH_BUDGET_SECONDS,
                    "method": "send_message ProviderRateLimitError",
                    "measures": "adapter observability error-surface (not the upstream rate limit itself)",
                },
            )
        ]

    def compute_score(self, evidence: list[EvidenceItem]) -> float:
        if not evidence:
            return 0.0
        return 1.0 if all(e.passed for e in evidence) else 1.1
