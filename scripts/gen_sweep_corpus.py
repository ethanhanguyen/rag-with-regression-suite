#!/usr/bin/env python3
"""Generate a deterministic sweep corpus: legal-style docs with sections of
varying size (including sections far larger than any sane chunk), each section
uniquely addressable (numbered title + subject), so chunk-size experiments
actually exercise the splitting path and have retrievable ground truth.

Deterministic: seeded RNG, same output every run. Writes fixtures_sweep/ plus
evals/data/golden_sweep.yaml with one present-case per sampled section.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

SUBJECTS = ["liability", "termination", "payment", "confidentiality", "indemnification",
            "service levels", "data protection", "insurance", "assignment", "notices",
            "dispute resolution", "force majeure", "compliance", "warranty", "audit rights"]
OBLIGATIONS = [
    "shall maintain records for a period of {n} years following the termination date",
    "shall provide written notice within {n} business days of discovering the breach",
    "shall not exceed the liability cap of ${n},000 per occurrence",
    "shall complete remediation within {n} hours of escalation",
    "shall renew certifications at least {n} days before expiry",
    "shall process data subject requests within {n} days",
]
BOILER = (
    "The obligations set forth in this section survive any expiration or termination of this "
    "agreement to the extent necessary for their stated purpose. No waiver of any provision "
    "shall be deemed a further or continuing waiver of such provision or any other provision. "
    "If any provision of this section is held invalid, the remainder continues in full force. "
)


def gen_doc(seed: int, articles: int) -> tuple[str, list[dict]]:
    """Returns (markdown, [(doc_section_ref, question)]) for golden cases."""
    rng = random.Random(seed)
    out = ["# Sweep Service Agreement\n", "Preamble. This agreement is generated for chunking experiments.\n"]
    cases: list[dict] = []
    for a in range(1, articles + 1):
        subject = SUBJECTS[(seed + a) % len(SUBJECTS)]
        out.append(f"ARTICLE {chr(64 + a)} - {subject.upper()}\n")
        for s in range(1, 1 + rng.randint(2, 4)):
            paras = rng.randint(1, 12)  # some sections balloon past any chunk size
            for p in range(1, paras + 1):
                n = rng.randint(5, 45)
                obligation = rng.choice(OBLIGATIONS).format(n=n)
                title = f"SECTION {a}.{s}.{p} {subject} obligations"
                body = (
                    f"{title}. The Provider {obligation}. " + BOILER * rng.randint(1, 6)
                )
                out.append(body + "\n")
                # golden candidates: only substantial sections make the cut
                if len(body) > 800 and len(cases) < 8:
                    cases.append(
                        {
                            "question": f"What does section {a}.{s}.{p} require regarding {subject}?",
                            "section": f"SECTION {a}.{s}.{p}",
                            "n": n,
                            "obligation": obligation,
                        }
                    )
    return "\n".join(out), cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="fixtures_sweep")
    parser.add_argument("--golden", default="src/ragrs/evals/data/golden_sweep.yaml")
    args = parser.parse_args()
    root = Path(args.out)
    root.mkdir(exist_ok=True)
    doc_names = []
    all_cases = []
    for i, seed in enumerate((7, 11, 13), start=1):
        name = f"sweep_agreement_{i}"
        doc_names.append(name)
        text, cases = gen_doc(seed, articles=6)
        (root / f"{name}.md").write_text(text)
        for c in cases:
            all_cases.append({**c, "doc": name})

    golden = ["# Sweep corpus golden set — section-addressed present-cases only.",
              "# FPR/absent cases need crafted lure docs; the shipped legal set covers those.",
              "cases:"]
    for c in all_cases:
        golden.append(
            f'  - question: "{c["question"]}"\n    doc: {c["doc"]}\n    section: "{c["section"]}"\n'
        )
    Path(args.golden).parent.mkdir(parents=True, exist_ok=True)
    Path(args.golden).write_text("\n".join(golden) + "\n")
    sizes = [len(p.read_text()) for p in sorted(root.glob("*.md"))]
    print(f"wrote {len(sizes)} docs to {root}: {sizes} chars; {len(all_cases)} golden cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
