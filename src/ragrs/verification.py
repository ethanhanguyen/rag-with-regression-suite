"""Deterministic claim-to-citation verification.

The cheap, honest half of hallucination detection: every verifiable atom in a
generated answer — numbers, percentages, money, quoted spans — must actually
appear in the passage(s) the answer cites for that sentence. If a sentence
contains atoms but cites nothing, that is an uncited claim. If an atom is
absent from the cited passages, that is an ungrounded claim.

Why deterministic: it is reproducible, offline, and CI-gateable. An LLM judge
scores meaning; this layer scores *provenance* — and provenance is a set
membership check, not a vibe. The two layers disagree usefully (see the eval
runner's agreement stats).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")
_CITE = re.compile(r"\[(\d{1,2})\]")
_NUMBER = re.compile(
    r"""
    (?:
        \$\s?\d[\d,]*(?:\.\d+)?          # money: $1,000.50
      | \d+(?:\.\d+)?\s*(?:%|percent)    # percent: 99.9% / 99.9 percent
      | \b\d+(?:\.\d+)?\b                # bare number: 30, 2.5
    )
    """,
    re.VERBOSE,
)
_QUOTED = re.compile(r"[\"“]([^\"”]{4,})[\"”]")
_META = re.compile(r"^(sure|here|based on|according to|as requested|note:|summary:)\b", re.IGNORECASE)
_TOKEN = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "of", "to", "for", "and", "or", "in", "on", "is", "are",
    "be", "by", "with", "as", "at", "that", "this", "it", "from", "any", "all",
}
_ABSTAIN = "NOT IN CONTEXT"


def _norm(text: str) -> str:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    s = re.sub(r"(\d(?:\.\d+)?)\s+percent\b", r"\1%", s)  # 99.9 percent -> 99.9% (not "percentage")
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # 1,000 -> 1000
    s = s.replace("$", "")
    return s


def _norm_number(atom: str) -> str:
    """Canonical form so '$1,000', '1000' and '1,000' match the same source span."""
    s = atom.lower().replace(",", "").replace("$", "").strip()
    s = s.replace("percent", "%").replace(" ", "")
    s = re.sub(r"(\.\d*?)0+$", r"\1", s)  # 99.90 -> 99.9
    return s


@dataclass
class ClaimCheck:
    sentence: str
    cited: list[int]
    atoms: list[tuple[str, str]]
    violations: list[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    checks: list[ClaimCheck] = field(default_factory=list)

    @property
    def violations(self) -> list[ClaimCheck]:
        return [c for c in self.checks if c.violations]

    @property
    def clean(self) -> bool:
        return not self.violations

    @property
    def violation_rate(self) -> float:
        return len(self.violations) / len(self.checks) if self.checks else 0.0

    def summary(self) -> dict:
        return {
            "sentences_checked": len(self.checks),
            "violations": len(self.violations),
            "violation_rate": round(self.violation_rate, 4),
            "clean": self.clean,
        }


def verify_citations(answer: str, sources: list[str]) -> VerificationReport:
    """Check an answer's verifiable atoms against the passages it cites.

    ``sources`` is the numbered context list: sources[0] backs citations [1], etc.
    Returns a report; empty report (no sentences with atoms) counts as clean.
    """
    report = VerificationReport()
    normalized_sources = [_norm(s) for s in sources]

    for sentence in _SENTENCE_SPLIT.split(answer):
        sentence = sentence.strip()
        if not sentence or _ABSTAIN in sentence.upper() or _META.match(sentence):
            continue

        cited = sorted({int(m) for m in _CITE.findall(sentence)})
        atoms = _extract_atoms(sentence)
        check = ClaimCheck(sentence=sentence, cited=cited, atoms=atoms)

        if atoms and not cited:
            check.violations.append("uncited: sentence contains facts but cites no passage")
        elif atoms:
            grounded = " ".join(normalized_sources[n - 1] for n in cited if 1 <= n <= len(normalized_sources))
            for atom, needle in atoms:
                if atom.startswith('"'):
                    ok = _quote_in(needle, grounded)
                else:
                    ok = needle in grounded
                if not ok:
                    check.violations.append(f"ungrounded: {atom!r} not in cited passage(s) {cited}")
        report.checks.append(check)
    return report


def _quote_in(quote_norm: str, grounded: str) -> bool:
    """Quoted span match: exact substring, or prefix-token subsequence.

    Exact match first. Otherwise every content token of the quote must appear
    in the passage in order, compared on a 5-char prefix so 'termination' and
    'terminate' match while 'termination fee' and 'termination notice' still
    differ by their tokens. Deterministic and explainable — no embeddings.
    """
    if quote_norm in grounded:
        return True
    q_tokens = [t for t in _TOKEN.findall(quote_norm) if t not in _STOPWORDS]
    if not q_tokens:
        return False
    g_tokens = [t[:5] for t in _TOKEN.findall(grounded)]
    q_prefixes = [t[:5] for t in q_tokens]
    it = iter(g_tokens)
    return all(any(tok == g for g in it) for tok in q_prefixes)


def _extract_atoms(sentence: str) -> list[tuple[str, str]]:
    """(display, normalized needle) pairs for every verifiable atom in the sentence.

    Citation markers ([1]) are stripped first — their digits are pointers, not facts.
    """
    atoms: list[tuple[str, str]] = []
    sentence = _CITE.sub(" ", sentence)
    for match in _NUMBER.finditer(sentence):
        atom = match.group(0)
        atoms.append((atom, _norm_number(atom)))
    for match in _QUOTED.finditer(sentence):
        quote = match.group(1)
        atoms.append((f'"{quote}"', _norm(quote)))
    seen: set[str] = set()
    unique = [(a, n) for a, n in atoms if not (n in seen or seen.add(n))]
    return unique
