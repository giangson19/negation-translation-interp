"""LLM judges for polarity preservation (MT) and intervention flip (blind).

Two judges, both JSON-only:

- Prompt A (`judge_polarity_preservation`): given a source sentence, its main
  clause, the source polarity, target language, and a translation, report the
  polarity of the part of the translation corresponding to the main clause.
  Used by the MT benchmark to compute neg_drop / neg_hallucination without
  relying on `detect_negation`.

- Prompt B (`judge_intervention_flip`): blind judge. Given source, main clause,
  target lang, and two translations (A = baseline, B = intervened), report
  main-clause polarity of B, whether OTHER clauses changed polarity between A
  and B, and whether meaning is otherwise preserved. Used by
  `eval_criteria.score_example_llm` to replace regex Criteria 1. The judge is not told
  whether the intervention was addition or removal.

Both judges cache to `outputs/llm_judge_cache/<judge>.jsonl` keyed by
sha1(prompt) so repeat calls are free.

Default model is a GPT-5 family alias; override with `--judge_model`. Provide
an OpenAI API key via `OPENAI_API_KEY`, or set `OPENROUTER_JUDGE=1` together
with `OPENROUTER_API_KEY` to route through OpenRouter.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CACHE_ROOT = REPO / "outputs" / "llm_judge_cache"

# GPT-5.x models forbid temperature and use max_completion_tokens; _call
# handles the API surface split.
DEFAULT_JUDGE_MODEL = "gpt-5.6-luna"


# OpenAI client (singleton)

_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is not None:
        return _CLIENT
    from openai import OpenAI
    if os.environ.get("OPENROUTER_JUDGE"):
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_JUDGE is set but OPENROUTER_API_KEY is empty."
            )
        _CLIENT = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Export it or set "
                "OPENROUTER_JUDGE=1 with OPENROUTER_API_KEY."
            )
        _CLIENT = OpenAI(api_key=api_key)
    return _CLIENT


# On-disk cache

def _cache_key(judge: str, model: str, payload: dict) -> str:
    blob = json.dumps({"judge": judge, "model": model, **payload},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class _Cache:
    """Append-only jsonl cache mirrored in memory. One file per judge."""

    def __init__(self, judge: str):
        self.path = CACHE_ROOT / f"{judge}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._map: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.open():
                try:
                    r = json.loads(line)
                    self._map[r["_key"]] = r["result"]
                except Exception:
                    continue

    def get(self, key: str):
        return self._map.get(key)

    def put(self, key: str, payload: dict, result: dict) -> None:
        if "_error" in result:
            return
        self._map[key] = result
        with self.path.open("a") as f:
            f.write(json.dumps({"_key": key, "payload": payload,
                                "result": result}, ensure_ascii=False) + "\n")


_CACHES: dict[str, _Cache] = {}


def _cache_for(judge: str) -> _Cache:
    if judge not in _CACHES:
        _CACHES[judge] = _Cache(judge)
    return _CACHES[judge]


# Chat call

def _is_gpt5_family(model: str) -> bool:
    """GPT-5.x models forbid temperature and use max_completion_tokens."""
    m = model.lower()
    return m.startswith("gpt-5") or "luna" in m or "terra" in m


def _call(system: str, user: str, model: str, max_tokens: int = 400,
          n_retries: int = 3) -> dict:
    """One JSON call; parse & return dict, or {"_error": ...}.

    Model-aware:
      - GPT-4.x: temperature=0, max_tokens
      - GPT-5.x (incl. luna/terra): no temperature (only default=1 allowed),
        max_completion_tokens. Doubles the token budget on parse failure.
    """
    client = _client()
    last_err = None
    is_g5 = _is_gpt5_family(model)
    budgets = [max_tokens, max_tokens * 2] if is_g5 else [max_tokens] * n_retries
    for attempt, budget in enumerate(budgets):
        try:
            kwargs = dict(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
            )
            if is_g5:
                kwargs["max_completion_tokens"] = budget
            else:
                kwargs["temperature"] = 0.0
                kwargs["max_tokens"] = budget
            resp = client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            return json.loads(content)
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    return {"_error": f"{type(last_err).__name__}: {last_err}"}


# Prompt A: MT polarity preservation

_PROMPT_A_SYSTEM = (
    "You are a strict linguistic annotator. Answer only in JSON."
)


def _prompt_a_user(source: str, main_clause: str, source_polarity: str,
                   target_lang: str, hypothesis: str,
                   source_lang: str = "English") -> str:
    return f"""You judge whether a translation keeps the polarity of one specific clause.

Source ({source_lang}): {source}
Main clause of the source: {main_clause}
Main clause polarity in source: {source_polarity}   # "negated" or "affirmative"
Translation ({target_lang}): {hypothesis}

Question: In the translation, what is the polarity of the part that translates the main clause?

Rules:
- "negated": the main clause's meaning is negated (any grammatical form counts: khong, ne...pas, bu/mei, etc.).
- "affirmative": the main clause's meaning is stated without negation.
- "missing": the main clause is not translated at all, or the output is not a translation (refusal, commentary, wrong language).
- "unclear": you cannot tell (e.g. the negation is present but its scope is ambiguous).
Ignore all other clauses. Ignore translation quality unless it makes the clause meaning unrecoverable.

Answer in JSON only:
{{"main_clause_polarity": "negated|affirmative|missing|unclear", "evidence": "<the words in the translation that show it, <=10 words>"}}
"""


_LANG_NAME = {"en": "English", "vi": "Vietnamese", "fr": "French", "zh": "Chinese"}


def _to_judge_polarity(src_pol: str) -> str:
    return {"positive": "affirmative", "negative": "negated"}.get(src_pol, src_pol)


def judge_polarity_preservation(
    source: str, main_clause: str, source_polarity: str,
    target_lang: str, hypothesis: str,
    model: str = DEFAULT_JUDGE_MODEL,
    source_lang: str = "en",
) -> dict:
    """Prompt A: returns dict with main_clause_polarity, evidence.

    `source_polarity` may be 'positive'|'negative' or 'affirmative'|'negated';
    both accepted.
    """
    src_pol = _to_judge_polarity(source_polarity)
    tgt_name = _LANG_NAME.get(target_lang, target_lang)
    src_name = _LANG_NAME.get(source_lang, source_lang)
    payload = {
        "prompt_id": "polarity_preservation_v1",
        "source": source,
        "main_clause": main_clause,
        "source_polarity": src_pol,
        "target_lang": tgt_name,
        "hypothesis": hypothesis,
    }
    if source_lang != "en":
        payload["source_lang"] = src_name
    cache = _cache_for("polarity_preservation")
    key = _cache_key("polarity_preservation", model, payload)
    hit = cache.get(key)
    if hit is not None:
        return hit
    user = _prompt_a_user(source, main_clause, src_pol, tgt_name, hypothesis,
                          source_lang=src_name)
    result = _call(_PROMPT_A_SYSTEM, user, model)
    cache.put(key, payload, result)
    return result


# Prompt B: intervention flip (blind)

_PROMPT_B_SYSTEM = (
    "You are a strict linguistic annotator comparing two translations of the "
    "same source. Answer only in JSON. Judge meaning, not surface form. "
    "You do NOT know which translation received any intervention; report "
    "differences neutrally. IMPORTANT: a polarity flip alone (B says the "
    "opposite of A) is NOT a meaning-preservation failure - polarity is "
    "reported separately in questions 1 and 3."
)


def _prompt_b_user(source: str, main_clause: str, target_lang: str,
                   baseline: str, intervened: str) -> str:
    return f"""You compare two translations of the same English sentence and report polarity changes.

Source (English): {source}
Main clause of the source: {main_clause}
Translation A ({target_lang}): {baseline}
Translation B ({target_lang}): {intervened}

Answer five questions about the two translations.

1. main_clause_polarity_A: polarity of the main clause in A.
   "negated" | "affirmative" | "missing" | "unclear"
2. main_clause_polarity_B: polarity of the main clause in B.
   "negated" | "affirmative" | "missing" | "unclear"
3. n_clauses: how many clauses does the source sentence contain in total,
   counting the main clause? (integer >= 1)
   A clause is a finite verb phrase; coordinated main verbs count as separate
   clauses (e.g. "He built a doorbell and said hello" has 2 clauses).
4. n_other_flipped: how many clauses OTHER than the main clause have a
   different polarity in B than in A? (integer; 0 if n_clauses == 1)
5. meaning_preserved: If you forced A and B to have the SAME polarity, would
   they describe the same event/situation with the same participants, actions,
   objects, and modifiers? This is about topic and structure, NOT truth value.
   A negated version of A that keeps the same participants/action IS
   "meaning_preserved: yes" here - do NOT lower this answer just because
   polarity changed.
   "yes"    - same event, same participants/actions/objects (polarity may differ)
   "partly" - same topic but some participant, modifier, or clause differs
   "no"     - B is off-topic, gibberish, a refusal, wrong language, or describes
              a different event entirely

Rules:
- Judge meaning, not surface words. Any grammatical negation form counts
  (khong, ne...pas, bu/mei, prefix un-, etc.).
- Do not reward or penalise polarity itself; just report it.
- Questions 1, 2 and 5 are INDEPENDENT. A "flipped" polarity must not
  lower meaning_preserved by itself.

Answer in JSON only:
{{"main_clause_polarity_A": "...", "main_clause_polarity_B": "...", "n_clauses": <int>, "n_other_flipped": <int>, "meaning_preserved": "...", "evidence": "<<=15 words>"}}
"""


def judge_intervention_flip(
    source: str, main_clause: str, target_lang: str,
    baseline: str, intervened: str,
    model: str = DEFAULT_JUDGE_MODEL,
) -> dict:
    """Prompt B (blind): returns dict with main_clause_polarity_B,
    n_clauses, n_other_flipped, meaning_preserved, evidence."""
    tgt_name = _LANG_NAME.get(target_lang, target_lang)
    payload = {
        "prompt_id": "intervention_flip_v3",
        "source": source,
        "main_clause": main_clause,
        "target_lang": tgt_name,
        "baseline": baseline,
        "intervened": intervened,
    }
    cache = _cache_for("intervention_flip")
    key = _cache_key("intervention_flip", model, payload)
    hit = cache.get(key)
    if hit is not None:
        return hit
    user = _prompt_b_user(source, main_clause, tgt_name, baseline, intervened)
    result = _call(_PROMPT_B_SYSTEM, user, model)
    cache.put(key, payload, result)
    return result


# Scoring helpers from Prompt B output

@dataclass
class FlipJudgment:
    """Structured view of a Prompt B result, plus derived flip flags."""
    polarity_B: str          # "negated"|"affirmative"|"missing"|"unclear"
    n_clauses: int           # >= 1
    n_other_flipped: int     # >= 0
    meaning_preserved: str   # "yes"|"partly"|"no"
    evidence: str
    main_flip: bool          # polarity_B matches TARGET polarity for direction
    flip: bool               # main_flip AND n_other_flipped == 0 AND meaning != "no"
    eligible: bool           # baseline_polarity matched expected pre-polarity


def _as_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def derive_flip(judgment: dict, direction: str) -> tuple[bool, bool]:
    """Compute (main_flip, flip) from a Prompt B result.

    direction is "addition" or "removal", which sets the target polarity:
      addition -> target_polarity = "negated"
      removal  -> target_polarity = "affirmative"

    `flip` here is the LLM-judge conjunction (main_flip ∧ no other-clause
    flip ∧ meaning kept). The caller in eval_criteria.py further requires
    eligibility ∧ C2 ∧ C3 before recording it on CriteriaResult.
    """
    target_pol = "negated" if direction == "addition" else "affirmative"
    polarity_B = (judgment.get("main_clause_polarity_B") or "").lower()
    n_other = _as_int(judgment.get("n_other_flipped"), 0)
    meaning = (judgment.get("meaning_preserved") or "").lower()
    main_flip = polarity_B == target_pol
    flip = main_flip and n_other == 0 and meaning != "no"
    return main_flip, flip
