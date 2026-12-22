"""Unified benchmark loader and prompt formatter for Bayes-TTRL.

Supports:
  - math500       : HuggingFaceH4/MATH-500 (500 open-ended math)
  - amc23         : math-ai/amc23 or zwhe99/amc23 (40 competition math)
  - aime24        : math-ai/aime24 or Maxwell-Jia/AIME_2024 (30 competition math)
  - aime25        : math-ai/aime25 or opencompass/AIME2025 (30 competition math)
  - minerva       : math-ai/minervamath (272 open-ended physics/math)
  - mmlu_pro_math : TIGER-Lab/MMLU-Pro filtered to math (500 seeded questions with varying numbers of choices)
  - gpqa_diamond  : Idavidrein/gpqa gpqa_diamond (198 4-option science MCQ)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from datasets import load_dataset

from .answer_parser import normalize_math_str


@dataclass
class PromptItem:
    uid: str
    dataset: str
    question: str
    gold_answer: str
    task_type: str  # "math" or "mcq"
    num_choices: int = 0  # 0 for open-ended math; 4 or 10 for MCQ
    level: Optional[str] = None
    subject: Optional[str] = None


MATH_SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
MCQ_SYSTEM_PROMPT = (
    "Please reason step by step, and put the single letter of the correct option "
    "within \\boxed{} (for example, \\boxed{A})."
)


def _format_mcq_question(question: str, options: List[str]) -> str:
    lines = [question.strip(), "", "Options:"]
    for idx, opt in enumerate(options):
        letter = chr(ord("A") + idx)
        lines.append(f"{letter}. {str(opt).strip()}")
    return "\n".join(lines)


def _try_load_dataset(candidates: List[tuple]) -> Any:
    last_err = None
    for spec in candidates:
        name = spec[0]
        config = spec[1] if len(spec) > 1 else None
        split = spec[2] if len(spec) > 2 else "test"
        try:
            if config is not None:
                return load_dataset(name, config, split=split)
            return load_dataset(name, split=split)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to load dataset from candidates {candidates}: {last_err}")


def load_benchmark(
    dataset_name: str,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[PromptItem]:
    """Load standardized PromptItem list for a named benchmark."""
    name = dataset_name.lower().strip()
    items: List[PromptItem] = []

    if name == "math500":
        ds = _try_load_dataset([("HuggingFaceH4/MATH-500", None, "test")])
        for idx, row in enumerate(ds):
            items.append(
                PromptItem(
                    uid=f"math500_{row.get('unique_id', idx)}",
                    dataset="math500",
                    question=row["problem"].strip(),
                    gold_answer=normalize_math_str(str(row["answer"])),
                    task_type="math",
                    num_choices=0,
                    level=str(row.get("level", "")),
                    subject=str(row.get("subject", "")),
                )
            )

    elif name == "amc23":
        ds = _try_load_dataset([
            ("math-ai/amc23", None, "test"),
            ("zwhe99/amc23", None, "test"),
        ])
        for idx, row in enumerate(ds):
            q = row.get("question") or row.get("problem")
            ans = str(row["answer"])
            # Clean float-formatted integers like "42.0" -> "42"
            if ans.endswith(".0"):
                ans = ans[:-2]
            items.append(
                PromptItem(
                    uid=f"amc23_{row.get('id', idx)}",
                    dataset="amc23",
                    question=str(q).strip(),
                    gold_answer=normalize_math_str(ans),
                    task_type="math",
                    num_choices=0,
                )
            )

    elif name == "aime24":
        ds = _try_load_dataset([
            ("math-ai/aime24", None, "test"),
            ("Maxwell-Jia/AIME_2024", None, "train"),
        ])
        for idx, row in enumerate(ds):
            q = row.get("problem") or row.get("Problem") or row.get("question")
            ans = str(row.get("solution") if "answer" not in row and "Answer" not in row else row.get("answer", row.get("Answer")))
            if ans.startswith("\\boxed{") and ans.endswith("}"):
                ans = ans[7:-1]
            items.append(
                PromptItem(
                    uid=f"aime24_{row.get('id', row.get('ID', idx))}",
                    dataset="aime24",
                    question=str(q).strip(),
                    gold_answer=normalize_math_str(ans),
                    task_type="math",
                    num_choices=0,
                )
            )

    elif name == "aime25":
        # opencompass/AIME2025 has configs AIME2025-I and AIME2025-II; math-ai/aime25 has all 30 in test
        try:
            ds = load_dataset("math-ai/aime25", split="test")
            rows = list(ds)
        except Exception:
            ds1 = load_dataset("opencompass/AIME2025", "AIME2025-I", split="test")
            ds2 = load_dataset("opencompass/AIME2025", "AIME2025-II", split="test")
            rows = list(ds1) + list(ds2)
        for idx, row in enumerate(rows):
            q = row.get("problem") or row.get("question")
            ans = str(row["answer"]).strip()
            items.append(
                PromptItem(
                    uid=f"aime25_{row.get('id', idx)}",
                    dataset="aime25",
                    question=str(q).strip(),
                    gold_answer=normalize_math_str(ans),
                    task_type="math",
                    num_choices=0,
                )
            )

    elif name == "minerva":
        ds = _try_load_dataset([("math-ai/minervamath", None, "test")])
        for idx, row in enumerate(ds):
            q = row.get("question") or row.get("problem")
            ans = str(row["answer"]).strip()
            items.append(
                PromptItem(
                    uid=f"minerva_{idx}",
                    dataset="minerva",
                    question=str(q).strip(),
                    gold_answer=normalize_math_str(ans),
                    task_type="math",
                    num_choices=0,
                )
            )

    elif name == "mmlu_pro_math":
        ds = _try_load_dataset([("TIGER-Lab/MMLU-Pro", None, "test")])
        math_rows = [row for row in ds if str(row.get("category", "")).lower() == "math"]
        # Deterministic subsample to 500 prompts (matching Wang et al. / standard subset size)
        rng = random.Random(seed)
        if len(math_rows) > 500:
            indices = list(range(len(math_rows)))
            rng.shuffle(indices)
            indices = sorted(indices[:500])
            math_rows = [math_rows[i] for i in indices]
        for idx, row in enumerate(math_rows):
            options = list(row["options"])
            gold = str(row["answer"]).strip().upper()
            items.append(
                PromptItem(
                    uid=f"mmlu_pro_math_{row.get('question_id', idx)}",
                    dataset="mmlu_pro_math",
                    question=_format_mcq_question(row["question"], options),
                    gold_answer=gold,
                    task_type="mcq",
                    num_choices=len(options),
                    subject=str(row.get("src", "math")),
                )
            )

    elif name == "gpqa_diamond":
        ds = _try_load_dataset([
            ("Idavidrein/gpqa", "gpqa_diamond", "train"),
            ("fingertap/GPQA-Diamond", None, "test"),
        ])
        for idx, row in enumerate(ds):
            if "Correct Answer" in row:
                # Deterministic option permutation per question
                rng = random.Random(seed * 10007 + idx)
                choices = [
                    (str(row["Correct Answer"]).strip(), True),
                    (str(row["Incorrect Answer 1"]).strip(), False),
                    (str(row["Incorrect Answer 2"]).strip(), False),
                    (str(row["Incorrect Answer 3"]).strip(), False),
                ]
                rng.shuffle(choices)
                options = [c[0] for c in choices]
                gold_idx = next(i for i, c in enumerate(choices) if c[1])
                gold = chr(ord("A") + gold_idx)
                q_text = _format_mcq_question(row["Question"], options)
                subj = str(row.get("High-level domain", row.get("Subdomain", "science")))
            else:
                q_text = str(row["question"]).strip()
                gold = str(row["answer"]).strip().upper()
                subj = "science"
            items.append(
                PromptItem(
                    uid=f"gpqa_d_{idx}",
                    dataset="gpqa_diamond",
                    question=q_text,
                    gold_answer=gold,
                    task_type="mcq",
                    num_choices=4,
                    subject=subj,
                )
            )

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if max_samples is not None and max_samples < len(items):
        rng = random.Random(seed)
        indices = list(range(len(items)))
        rng.shuffle(indices)
        indices = sorted(indices[:max_samples])
        items = [items[i] for i in indices]

    return items


def format_prompt_for_model(
    item: PromptItem,
    tokenizer: Any,
    model_name: str = "",
) -> str:
    """Format a PromptItem into the model's exact input prompt string."""
    sys_prompt = MCQ_SYSTEM_PROMPT if item.task_type == "mcq" else MATH_SYSTEM_PROMPT
    user_content = item.question
    if item.task_type == "mcq":
        user_content = (
            f"{item.question}\n\n"
            f"Solve this carefully step by step, then put only the final option letter in \\boxed{{}}."
        )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    model_l = model_name.lower()
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        # For Qwen3 models, disable unbounded <think> mode unless explicitly requested
        if "qwen3" in model_l:
            kwargs["enable_thinking"] = False
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(messages, **kwargs)

    # Clean fallback for raw base models without chat_template
    return f"{sys_prompt}\n\nProblem:\n{user_content}\n\nSolution:\n"
