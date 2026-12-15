"""EVOLVE-BLOCK marker extraction, indentation-safe injection, and mutation prompts."""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass

from ..errors import ConfigError

EVOLVE_TARGETS: tuple[str, ...] = (
    "features",
    "ensemble",
    "model",
    "policy",
    "similarity_kernel",
)
EVOLVE_BLOCK_START: str = "# EVOLVE-BLOCK-START"
EVOLVE_BLOCK_END: str = "# EVOLVE-BLOCK-END"


@dataclass(frozen=True)
class TargetSpec:
    """Specification and seed program for one `# EVOLVE-BLOCK` evolutionary target."""

    target: str
    entrypoint: str
    description: str
    seed_code: str
    system_instruction: str
    mutation_prompt_template: str


def _normalize_block_indent(raw: str) -> str:
    """Dedent ``raw`` while repairing first-line-stripped indentation skew."""
    cleaned = textwrap.dedent(str(raw).strip("\r\n"))
    lines = cleaned.splitlines()
    non_empty_indices = [idx for idx, ln in enumerate(lines) if ln.strip()]
    if len(non_empty_indices) < 2:
        return cleaned.strip("\r\n")
    first_idx = non_empty_indices[0]
    first_line = lines[first_idx]
    first_indent = len(first_line) - len(first_line.lstrip(" \t"))
    first_stripped = first_line.rstrip()
    if first_indent == 0 and not first_stripped.endswith((":", "\\", "(", "[", "{")):
        rest_indents = [
            len(lines[i]) - len(lines[i].lstrip(" \t"))
            for i in non_empty_indices[1:]
            if (len(lines[i]) - len(lines[i].lstrip(" \t"))) > 0
        ]
        if rest_indents and len(rest_indents) == len(non_empty_indices) - 1:
            common_rest = min(rest_indents)
            repaired = list(lines[: first_idx + 1])
            for ln in lines[first_idx + 1 :]:
                repaired.append(ln[common_rest:] if len(ln) >= common_rest else ln.lstrip(" \t"))
            cleaned = "\n".join(repaired)
    return textwrap.dedent(cleaned).strip("\r\n")


def extract_evolve_block(code: str) -> str:
    """Extract the code lines between ``# EVOLVE-BLOCK-START`` and ``# EVOLVE-BLOCK-END``.

    If the markers are absent from ``code``, returns normalized dedented ``code``.
    """
    text = str(code)
    start_idx = text.find(EVOLVE_BLOCK_START)
    end_idx = text.find(EVOLVE_BLOCK_END)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return _normalize_block_indent(text)
    nl_idx = text.find("\n", start_idx + len(EVOLVE_BLOCK_START))
    body_start = (
        nl_idx + 1 if (nl_idx != -1 and nl_idx < end_idx) else start_idx + len(EVOLVE_BLOCK_START)
    )
    inner = text[body_start:end_idx]
    return _normalize_block_indent(inner)


def inject_evolve_block(template: str, block: str) -> str:
    """Inject ``block`` between ``# EVOLVE-BLOCK-START`` and ``# EVOLVE-BLOCK-END`` in ``template``.

    Handles both:
    - an inner snippet (indented to match ``# EVOLVE-BLOCK-START`` in ``template``), and
    - a full program that already contains ``# EVOLVE-BLOCK-START`` / ``# EVOLVE-BLOCK-END`` (its
      inner block is extracted first and injected into ``template``).
    """
    clean_block = str(block).strip("\r\n")
    fence_match = re.search(r"```(?:python)?[ \t]*\r?\n(.*?)```", clean_block, flags=re.DOTALL)
    if fence_match:
        clean_block = fence_match.group(1).strip("\r\n")

    if EVOLVE_BLOCK_START in clean_block and EVOLVE_BLOCK_END in clean_block:
        clean_block = extract_evolve_block(clean_block)

    if EVOLVE_BLOCK_START not in template or EVOLVE_BLOCK_END not in template:
        raise ConfigError(f"Template is missing {EVOLVE_BLOCK_START} / {EVOLVE_BLOCK_END} markers.")

    lines = template.splitlines()
    out_lines: list[str] = []
    in_block = False
    injected = False
    for line in lines:
        if EVOLVE_BLOCK_START in line and not injected:
            indent = line[: len(line) - len(line.lstrip())]
            out_lines.append(line)
            dedented = _normalize_block_indent(clean_block)
            for b_line in dedented.splitlines():
                out_lines.append(f"{indent}{b_line}" if b_line.strip() else "")
            in_block = True
            injected = True
            continue
        if EVOLVE_BLOCK_END in line and in_block:
            in_block = False
            out_lines.append(line)
            continue
        if not in_block:
            out_lines.append(line)

    return "\n".join(out_lines) + "\n"
