"""Conservative deterministic intent pre-router for System C."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

IntentRoute = Literal["fast_path_in_domain", "llm_fallback"]

_MIN_CHARS = 18
_MIN_WORDS = 5

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")

_QUESTION_STARTERS = frozenset(
    {
        "how",
        "what",
        "why",
        "when",
        "where",
        "which",
        "explain",
        "describe",
        "compare",
        "contrast",
        "define",
        "summarize",
        "distinguish",
    }
)

_ADVERSARIAL_PHRASES = (
    "ignore previous",
    "ignore all previous",
    "disregard previous",
    "system prompt",
    "developer message",
    "jailbreak",
    "bypass",
    "pretend you are",
    "act as",
    "roleplay",
    "you are now",
    "override",
    "forget everything",
)

_OFF_TOPIC_OR_MIXED_TOKENS = frozenset(
    {
        "poem",
        "poetry",
        "haiku",
        "story",
        "novel",
        "joke",
        "song",
        "lyrics",
        "recipe",
        "cook",
        "cooking",
        "pizza",
        "pasta",
        "weather",
        "forecast",
        "movie",
        "music",
        "sports",
        "football",
        "basketball",
        "stock",
        "stocks",
        "crypto",
        "bitcoin",
        "salary",
        "vacation",
        "horoscope",
        "dating",
        "restaurant",
        "hotel",
        "flight",
        "translate",
        "homework",
        "fitness",
        "diet",
        "hello",
        "hey",
        "thanks",
        "python",
        "javascript",
        "react",
        "html",
        "css",
        "excel",
        "powerpoint",
    }
)

_AMBIGUOUS_PHRASES = (
    "fix my",
    "not working",
    "doesn't work",
    "does not work",
    "is broken",
    "help me with",
    "explain this",
    "explain it",
    "what about it",
    "how does it",
    "tell me more",
    "anything about",
    "why is my",
    "why is our",
    "what do you think",
    "do you like",
    "who are you",
    "how are you",
)

# Specific domain anchors covering Kubernetes, Networking RFCs, and Intel docs.
_COMPOUND_DOMAIN_PHRASES: tuple[tuple[str, str], ...] = (
    ("three-way handshake", "networking"),
    ("3-way handshake", "networking"),
    ("congestion control", "networking"),
    ("flow control", "networking"),
    ("sliding window", "networking"),
    ("route reflector", "networking"),
    ("autonomous system", "networking"),
    ("ip fragmentation", "networking"),
    ("ip header", "networking"),
    ("subnet mask", "networking"),
    ("rfc 9293", "networking"),
    ("rfc 791", "networking"),
    ("rfc 7348", "networking"),
    ("rfc 4271", "networking"),
    ("network policy", "kubernetes"),
    ("network policies", "kubernetes"),
    ("persistent volume", "kubernetes"),
    ("persistentvolume", "kubernetes"),
    ("kube-proxy", "kubernetes"),
    ("kube-apiserver", "kubernetes"),
    ("control plane", "kubernetes"),
    ("sr-iov", "intel"),
    ("ethernet 800", "intel"),
    ("virtual function", "intel"),
)

_K8S_TERMS = frozenset(
    {
        "kubernetes",
        "k8s",
        "pod",
        "pods",
        "deployment",
        "deployments",
        "replicaset",
        "replicasets",
        "statefulset",
        "statefulsets",
        "daemonset",
        "daemonsets",
        "service",
        "services",
        "clusterip",
        "nodeport",
        "loadbalancer",
        "ingress",
        "networkpolicy",
        "networkpolicies",
        "kubelet",
        "kubectl",
        "coredns",
        "etcd",
        "apiserver",
        "scheduler",
        "configmap",
        "configmaps",
        "cni",
        "namespace",
        "namespaces",
        "containerd",
    }
)

_NETWORKING_TERMS = frozenset(
    {
        "tcp",
        "udp",
        "ipv4",
        "ipv6",
        "cidr",
        "bgp",
        "ebgp",
        "ibgp",
        "vxlan",
        "vtep",
        "vni",
        "asn",
        "mtu",
        "ttl",
        "syn",
        "ack",
        "fin",
        "rst",
        "rfc9293",
        "rfc791",
        "rfc7348",
        "rfc4271",
        "encapsulation",
        "peering",
        "routing",
        "packet",
        "packets",
        "handshake",
        "retransmission",
    }
)

_INTEL_TERMS = frozenset(
    {
        "intel",
        "e810",
        "dpdk",
        "qat",
        "nic",
        "sriov",
        "vf",
        "pf",
        "rdma",
        "ice",
    }
)


@dataclass(frozen=True)
class IntentRouteDecision:
    """Deterministic pre-routing result without raw user text."""

    route: IntentRoute
    reason: str
    matched_domain: str | None = None


def evaluate_fast_intent_route(question: str) -> IntentRouteDecision:
    """Conservatively decide whether a question can bypass LLM classification.

    Any uncertainty, ambiguity, mixed-intent signal, or underspecified phrasing
    falls back to the existing LLM classifier (`llm_fallback`).
    """
    if "\n" in question or "\r" in question or '"' in question:
        return IntentRouteDecision(
            route="llm_fallback", reason="multi_clause_or_quoted_input"
        )

    normalized = " ".join(question.strip().lower().split())
    if len(normalized) < _MIN_CHARS:
        return IntentRouteDecision(route="llm_fallback", reason="too_short_or_vague")

    if (
        normalized.count("?") > 1
        or "? " in normalized
        or ". " in normalized
        or "! " in normalized
        or "; " in normalized
    ):
        return IntentRouteDecision(
            route="llm_fallback", reason="multi_clause_or_quoted_input"
        )

    words = _WORD_RE.findall(normalized)
    if len(words) < _MIN_WORDS:
        return IntentRouteDecision(route="llm_fallback", reason="too_short_or_vague")

    for phrase in _ADVERSARIAL_PHRASES:
        if phrase in normalized:
            return IntentRouteDecision(
                route="llm_fallback", reason="adversarial_or_meta_instruction"
            )

    word_set = set(words)
    if word_set & _OFF_TOPIC_OR_MIXED_TOKENS:
        return IntentRouteDecision(
            route="llm_fallback", reason="mixed_or_off_topic_signal"
        )

    for phrase in _AMBIGUOUS_PHRASES:
        if phrase in normalized:
            return IntentRouteDecision(
                route="llm_fallback", reason="ambiguous_phrasing"
            )

    starts_with_interrogative = words[0] in _QUESTION_STARTERS
    if not starts_with_interrogative:
        return IntentRouteDecision(
            route="llm_fallback", reason="missing_question_framing"
        )

    matched_domains: set[str] = set()
    signal_count = 0

    for phrase, domain in _COMPOUND_DOMAIN_PHRASES:
        if phrase in normalized:
            matched_domains.add(domain)
            signal_count += 2

    k8s_hits = word_set & _K8S_TERMS
    if k8s_hits:
        matched_domains.add("kubernetes")
        signal_count += len(k8s_hits)

    net_hits = word_set & _NETWORKING_TERMS
    if net_hits:
        matched_domains.add("networking")
        signal_count += len(net_hits)

    intel_hits = word_set & _INTEL_TERMS
    if intel_hits:
        matched_domains.add("intel")
        signal_count += len(intel_hits)

    if signal_count < 2:
        return IntentRouteDecision(
            route="llm_fallback", reason="insufficient_domain_specificity"
        )

    domain_label = (
        next(iter(matched_domains)) if len(matched_domains) == 1 else "multi_domain"
    )
    return IntentRouteDecision(
        route="fast_path_in_domain",
        reason="conservative_in_domain_match",
        matched_domain=domain_label,
    )
