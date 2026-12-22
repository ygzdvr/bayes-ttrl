"""Canonical answer extraction, symbolic math clustering, grading, and CoT stripping.

Matches standard TTRL/SCRL/TRUER evaluation conventions using `math_verify` + SymPy
for math equivalence and strict option extraction for MCQ benchmarks. Invalid/truncated
rollouts are explicitly labeled `"INVALID"` for censored Bayesian modeling.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

INVALID_ANSWER = "INVALID"

try:
    from math_verify import parse as mv_parse, verify as mv_verify
    HAS_MATH_VERIFY = True
except Exception:
    HAS_MATH_VERIFY = False
    mv_parse = None
    mv_verify = None


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the last balanced \\boxed{...} or \\fbox{...} expression."""
    if not text:
        return None
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx == -1:
        # Handle bare \boxed X (single token without braces)
        m = re.findall(r"\\boxed\s+([^\s\\$.,;]+)", text)
        return m[-1].strip() if m else None
    brace_start = text.find("{", idx)
    if brace_start == -1:
        return None
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : i].strip()
    return None


def strip_final_answer_from_cot(text: str) -> str:
    """Remove \\boxed{...} and trailing final-answer boilerplate so n-gram correlation
    measures *reasoning derivation* redundancy rather than mere final-answer identity.
    """
    if not text:
        return ""
    idx = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if idx != -1:
        # Keep text before the final boxed answer line/sentence
        cut = text[:idx]
        return cut.strip()
    # For MCQ fallback, strip final "The answer is ..." line
    lines = text.strip().splitlines()
    if len(lines) > 1 and re.search(r"(final\s+answer|the\s+answer\s+is|answer\s*:)", lines[-1], re.I):
        return "\n".join(lines[:-1]).strip()
    return text.strip()


def normalize_math_str(ans: str) -> str:
    """Light syntactic canonicalization for fast exact matching prior to symbolic checks."""
    if ans is None:
        return INVALID_ANSWER
    s = ans.strip()
    if not s:
        return INVALID_ANSWER
    # Strip surrounding $ or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"^\\\(|\\\)$", "", s).strip()
    # Strip \text{...}, \mathrm{...}, \textbf{...}
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mathit)\{([^{}]*)\}", r"\1", s)
    # Remove \left, \right, spacing commands
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\%", "%").replace("\\$", "")
    # Remove trailing period
    s = s.rstrip(".").strip()
    # Normalize simple integer formatting like "1,234" -> "1234"
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return INVALID_ANSWER
    return s


def extract_math_answer(text: str, allow_fallback: bool = False) -> str:
    """Extract canonical math answer from model completion.

    By default requires \\boxed{...} (matching Zuo et al. / SCRL / Hwang & Hwang) so
    truncated/unformatted generations are cleanly marked INVALID (censored).
    """
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        norm = normalize_math_str(boxed)
        if norm != INVALID_ANSWER:
            return norm
    if allow_fallback:
        patterns = [
            r"(?:final\s+answer|the\s+answer)\s*(?:is|:)\s*\$?([^\n$]+?)\$?(?:\.|\s*$)",
            r"####\s*([^\n]+)",
        ]
        for pat in patterns:
            matches = re.findall(pat, text, flags=re.IGNORECASE)
            if matches:
                norm = normalize_math_str(matches[-1])
                if norm != INVALID_ANSWER:
                    return norm
    return INVALID_ANSWER


def extract_mcq_answer(text: str, num_choices: int = 10) -> str:
    """Extract single uppercase option letter in A..chr(64+num_choices) or INVALID."""
    if not text:
        return INVALID_ANSWER
    valid_letters = set(chr(ord("A") + i) for i in range(num_choices))
    letter_class = f"A-{chr(ord('A') + num_choices - 1)}"

    # 1. Check inside \boxed{...} first (most reliable)
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        cleaned = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", boxed).strip()
        cleaned = cleaned.strip("()[]$. ")
        if cleaned.upper() in valid_letters:
            return cleaned.upper()
        # Handle \boxed{A) ...} or \boxed{(A)}
        m = re.match(rf"^\(?([{letter_class}])\)?(?:\b|[:.)\s])", cleaned, re.IGNORECASE)
        if m and m.group(1).upper() in valid_letters:
            return m.group(1).upper()

    # 2. Check explicit answer declarations near the end
    tail = text[-600:]
    patterns = [
        rf"(?:final\s+answer|the\s+(?:correct\s+)?answer|answer)\s*(?:is|:)\s*\**\(?([{letter_class}])\)?\**(?:\b|[^A-Za-z])",
        rf"(?:option|choice)\s*\**\(?([{letter_class}])\)?\**\s*(?:is\s+correct)?\.?\s*$",
        rf"\*\*([{letter_class}])\*\*\s*$",
    ]
    for pat in patterns:
        matches = re.findall(pat, tail, flags=re.IGNORECASE)
        if matches:
            cand = matches[-1].upper()
            if cand in valid_letters:
                return cand

    return INVALID_ANSWER


def extract_answer(text: str, task_type: str = "math", num_choices: int = 10) -> str:
    """Unified answer extractor for math and MCQ tasks."""
    if task_type == "mcq":
        return extract_mcq_answer(text, num_choices=num_choices)
    return extract_math_answer(text, allow_fallback=False)


def _is_dangerous_sympy_expr(expr: str) -> bool:
    """Block pathological nested power towers / huge factorials / integrals that hang SymPy evalf,
    while preserving normal polynomials and physics formulas like x^2 + y^2 or a^2/b^2."""
    if len(expr) > 80:
        return True
    # Nested exponent tower: e.g. 2^{11^{13}} or 2^3^4 (but NOT x^2 + y^2)
    if re.search(r"\^\{[^{}]*\^", expr) or re.search(r"\^[0-9a-zA-Z]+\^", expr):
        return True
    # Huge factorial: e.g. 1000!
    if re.search(r"\d{3,}\s*!", expr) or "!!" in expr:
        return True
    if any(tok in expr for tok in ("\\sum", "\\prod", "\\int", "\\lim", "\\binom", "\\choose")):
        return True
    # Huge numeric exponent: e.g. 10^{1000}
    if re.search(r"\^\s*\{?\s*-?\d{3,}", expr):
        return True
    return False


@lru_cache(maxsize=65536)
def _parse_math_cached(expr: str):
    """Cached math_verify parse of a single expression string."""
    if not HAS_MATH_VERIFY or expr == INVALID_ANSWER or _is_dangerous_sympy_expr(expr):
        return None
    try:
        parsed = mv_parse(f"${expr}$", parsing_timeout=1)
        if parsed:
            return parsed
        return mv_parse(expr, parsing_timeout=1)
    except Exception:
        return None


@lru_cache(maxsize=65536)
def _try_numeric_key(expr: str) -> Optional[float]:
    """Fast O(1) numeric evaluation of constant math expressions (e.g. \\frac{1}{2} -> 0.5)."""
    na = normalize_math_str(expr)
    if na == INVALID_ANSWER:
        return None
    try:
        val = float(na)
        if abs(val) < 1e15 and val == val:
            return val
    except Exception:
        pass
    # Handle simple rational a/b or \frac{a}{b}
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", na)
    if m:
        d = float(m.group(2))
        if abs(d) > 1e-12:
            return float(m.group(1)) / d
    m2 = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", na.replace(" ", ""))
    if m2:
        sgn = -1.0 if m2.group(1) == "-" else 1.0
        d = float(m2.group(3))
        if abs(d) > 1e-12:
            return sgn * float(m2.group(2)) / d
    # Try SymPy evalf ONLY if parsed object has no free symbols
    pa = _parse_math_cached(na)
    if pa is not None:
        try:
            obj = pa[0] if isinstance(pa, (list, tuple)) and len(pa) > 0 else pa
            if hasattr(obj, "free_symbols") and len(obj.free_symbols) == 0 and hasattr(obj, "evalf"):
                val = complex(obj.evalf())
                if abs(val.imag) < 1e-9 and abs(val.real) < 1e15 and val.real == val.real:
                    return float(val.real)
        except Exception:
            pass
    return None


def _symbol_signature(expr: str) -> Tuple[str, ...]:
    """Extract sorted alphabetic identifiers (excluding common LaTeX commands) for fast incompatibility check."""
    cleaned = re.sub(r"\\(?:frac|sqrt|pi|sin|cos|tan|log|ln|exp|cdot|times|pm|mp|infty|circ|degree|text|mathrm|left|right)", " ", expr)
    return tuple(sorted(set(re.findall(r"[a-zA-Z]+", cleaned))))


@lru_cache(maxsize=131072)
def math_answers_equivalent(a: str, b: str, allow_sympy_verify: bool = True) -> bool:
    """Check whether two normalized math answers are symbolically equivalent."""
    if a == INVALID_ANSWER or b == INVALID_ANSWER:
        return False
    na = normalize_math_str(a)
    nb = normalize_math_str(b)
    if na == nb:
        return True
    if na.replace(" ", "") == nb.replace(" ", ""):
        return True
    # Fast O(1) numeric check: immediately matches OR rejects any two constant numeric expressions!
    fa = _try_numeric_key(na)
    fb = _try_numeric_key(nb)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= 1e-5 * max(1.0, abs(fa), abs(fb))
    if (fa is not None) != (fb is not None):
        # One is a pure constant, the other has symbols/unparsed structure -> fast reject for clustering
        if not allow_sympy_verify:
            return False

    if not allow_sympy_verify or _is_dangerous_sympy_expr(na) or _is_dangerous_sympy_expr(nb):
        return False

    # Reject obvious symbol mismatch before calling expensive SymPy simplify
    if _symbol_signature(na) != _symbol_signature(nb):
        return False

    if HAS_MATH_VERIFY:
        pa = _parse_math_cached(na)
        pb = _parse_math_cached(nb)
        if pa is not None and pb is not None:
            try:
                return bool(mv_verify(pa, pb, timeout_seconds=1))
            except Exception:
                return False
    return False


def grade_answer(pred: str, gold: str, task_type: str = "math") -> bool:
    """Check whether extracted answer `pred` matches ground-truth `gold`."""
    if pred == INVALID_ANSWER or gold == INVALID_ANSWER or not pred or not gold:
        return False
    if task_type == "mcq":
        return pred.strip().upper() == gold.strip().upper()
    return math_answers_equivalent(pred, gold, allow_sympy_verify=True)


def cluster_answers(
    extracted_answers: Sequence[str],
    task_type: str = "math",
) -> Tuple[List[str], List[int], List[List[int]]]:
    """Cluster valid answers into symbolically equivalent canonical groups in fast O(K) + bounded symbolic checks."""
    n = len(extracted_answers)
    if task_type == "mcq":
        groups: Dict[str, List[int]] = {}
        for idx, ans in enumerate(extracted_answers):
            if ans == INVALID_ANSWER:
                continue
            groups.setdefault(ans, []).append(idx)
        sorted_items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        canonical = [k for k, _ in sorted_items]
        members = [v for _, v in sorted_items]
    else:
        # Step 1: exact-string dedup (O(G))
        exact_groups: Dict[str, List[int]] = {}
        for idx, ans in enumerate(extracted_answers):
            if ans == INVALID_ANSWER:
                continue
            exact_groups.setdefault(ans, []).append(idx)

        unique_strs = sorted(exact_groups.keys(), key=lambda s: (-len(exact_groups[s]), len(s), s))
        reps: List[str] = []
        rep_nums: List[Optional[float]] = []
        rep_syms: List[Tuple[str, ...]] = []
        rep_members: List[List[int]] = []

        # Only run symbolic SymPy verify during clustering if expression is short & shares exact variable signature
        allow_sym = len(unique_strs) <= 16
        for s in unique_strs:
            s_num = _try_numeric_key(s)
            s_sym = _symbol_signature(s)
            matched_idx = -1
            for r_idx, rep in enumerate(reps):
                r_num = rep_nums[r_idx]
                if s_num is not None and r_num is not None:
                    if abs(s_num - r_num) <= 1e-5 * max(1.0, abs(s_num), abs(r_num)):
                        matched_idx = r_idx
                        break
                    continue
                if (s_num is not None) != (r_num is not None):
                    continue
                if s.replace(" ", "") == rep.replace(" ", ""):
                    matched_idx = r_idx
                    break
                if allow_sym and s_sym == rep_syms[r_idx] and len(s) <= 50 and len(rep) <= 50:
                    if math_answers_equivalent(s, rep, allow_sympy_verify=True):
                        matched_idx = r_idx
                        break
            if matched_idx == -1:
                reps.append(s)
                rep_nums.append(s_num)
                rep_syms.append(s_sym)
                rep_members.append(list(exact_groups[s]))
            else:
                rep_members[matched_idx].extend(exact_groups[s])

        order = sorted(range(len(reps)), key=lambda i: (-len(rep_members[i]), reps[i]))
        canonical = [reps[i] for i in order]
        members = [sorted(rep_members[i]) for i in order]

    rollout_to_cluster = [-1] * n
    for cid, idxs in enumerate(members):
        for i in idxs:
            rollout_to_cluster[i] = cid

    return canonical, rollout_to_cluster, members
