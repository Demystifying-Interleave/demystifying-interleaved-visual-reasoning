"""Pure text surgery for the VILA-U interleaved eval driver (scripts/eval_vilau_fast.py).

Kept in its own module on purpose: eval_vilau_fast.py imports torch and vila_u and
eval_common.py imports pandas and PIL, so neither can be imported on a machine without
the model environment. These functions decide what text the model is fed and what counts
as its answer -- the part worth unit-testing anywhere, with no dependencies.

Tests: scripts/tests/test_vilau_text.py  (python3 scripts/tests/test_vilau_text.py)
"""

ANSWER_CUE = "\n<answer>"
_OPEN, _CLOSE = "<answer>", "</answer>"


def think_core(text):
    """Thought text without its own <think></think> tags and without any answer: round 1 emits
    the tags as plain text, and _round2 adds them again (before 2026-11-22 round 2 saw
    <think><think>...</think></think>, never seen in training)."""
    t = (text or "").split(_OPEN)[0].strip()
    if t.startswith("<think>"):
        t = t[len("<think>"):]
    t = t.split("</think>")[0]
    return t.strip()


def close_think(text):
    """Close an unbalanced <think>, which is what a max_think_tokens cut-off leaves behind.
    Adds nothing when the model never opened the tag (it answered in prose)."""
    t = (text or "").strip()
    if t.count("<think>") > t.count("</think>"):
        t += "</think>"
    return t


def force_answer_prefix(text, cue=ANSWER_CUE):
    """Text to continue generation from when forcing an answer: the thought, closed, plus the
    <answer> cue -- unless the model already opened the tag itself, in which case continuing
    from it directly avoids a nested <answer><answer>."""
    t = close_think(text)
    if t.lower().endswith(_OPEN):
        return t
    return t + cue


def plan_forced_answer(text):
    """How to get a tagged answer out of `text`, as (action, text):

      "none"     -- it already has </answer>; do not touch it.
      "close"    -- it opened <answer> and wrote something but was cut off before the closing
                    tag; `text` is the repair, no model call needed.
      "generate" -- `text` is the prefix to continue generation from (ends with the cue).

    Why this and not Show-o2's rule (intervene only when the text ends with the image token):
    measured on 2026-11-26, 19.5% of v3 trainfmt and 29.7% of v3 default direct rows lack
    </answer> while only 2.6% / 0.5% hit the token cap -- the model answers in prose
    ("Therefore, the correct answer is (B).") and extraction falls back to a bare-letter
    regex on the last line. Triggering on the missing tag covers that, the cut-off rows, and
    the image-token rows alike.
    """
    t = text or ""
    low = t.lower()
    if _CLOSE in low:
        return "none", t
    i = low.rfind(_OPEN)
    if i >= 0 and t[i + len(_OPEN):].strip():
        return "close", t.rstrip() + _CLOSE
    return "generate", force_answer_prefix(t)


def direct_text_plan(text, force_answer):
    """plan_forced_answer gated on the flag. With force_answer False this is the identity, so
    a run without --force-answer is byte-identical to the pre-2026-11-26 driver (the eval
    sweeps queued on the vast boxes read this file when their workers start)."""
    if not force_answer:
        return "none", text
    return plan_forced_answer(text)
