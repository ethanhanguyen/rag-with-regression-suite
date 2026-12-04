# The five metrics on an LLM dashboard, day one

The interview question is "what would you put on the dashboard on day one?" — and the
trap is answering with a list. The real answer is a mapping: **each metric exists
because of a specific incident it would have caught.** Here is the mapping, with the
exact implementation in this repo where one exists.

| # | Metric | The incident it catches | Where it lives here |
|---|---|---|---|
| 1 | **p95 latency** (not average) | One slow retrieval path or provider stall torments 5% of users while the average looks fine. Averages hide tail pain; users live in the tail. | Request timing at the API edge; OTel spans in agent-foundation |
| 2 | **Cost per query** (and tokens per query) | A prompt bloat or a retrieval regression quietly doubles token spend. Cost is the metric non-technical stakeholders actually read — and the one that survives budget review. | `runs.token_usage` in agent-foundation; burnwatch audits the spend offline |
| 3 | **Cache hit rate** | A cache keyed wrong (or invalidated on every deploy) silently pays full price for every repeat question — and nobody notices because responses still come back. | `QueryCache` exposes hit/miss counters; measured in a CI test |
| 4 | **Sampled retrieval quality** (hit@k on a rolling golden sample) | The silent regression: a prompt tweak or model swap degrades retrieval and nothing red-flags it because "the answers look fine." Sampling live traffic against the golden set catches drift between deploys, not just at them. | The golden-set gate (`ragrs eval`) at deploy time; sampled scoring of live runs in speedai |
| 5 | **Grounding / citation rate** (and abstention rate) | Hallucinations with a citation costume: confident answers whose numbers aren't in the cited passages. Abstention rate catches the opposite failure — a retrieval regression so bad the model should have said "not in context" and didn't. | `verification.py` (deterministic claim-to-citation check); abstention via no_answer golden cases |

## The two-line defense of the set

Retrieval and generation quality are probabilistic — so their metrics are *sampled and
gated*, not assumed (metrics 4 and 5). Latency, cost, and cache behavior are
deterministic systems properties — so their metrics are *counted exactly* (1–3).
Day one, that split is the whole dashboard philosophy: **measure the probabilistic
part, count the deterministic part, and gate the build on both.**

## What deliberately does NOT make day one

- **User satisfaction scores** — too sparse to act on in week one; the above five
  predict them better than they predict themselves.
- **Model-internal metrics** (perplexity, token logprobs) — diagnostically interesting,
  operationally unreadable; a dashboard nobody opens is a metric that doesn't exist.
- **Everything else** — a 20-panel dashboard on day one means nobody agrees on what
  "fine" looks like. Five metrics that each name an incident beat fifty that name none.
