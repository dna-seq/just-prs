"""AGENTS.md and CLAUDE.md are one document under two names.

`.githooks/pre-commit` copies whichever was edited onto the other, but only in a
clone whose `core.hooksPath` is `.githooks`; a clone with another pre-commit hook
never runs it, and the two files drift apart unseen. This test catches the drift
in every clone.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_agents_md_and_claude_md_are_identical() -> None:
    agents = (REPO_ROOT / "AGENTS.md").read_bytes()
    claude = (REPO_ROOT / "CLAUDE.md").read_bytes()
    assert agents == claude, (
        "AGENTS.md and CLAUDE.md differ: copy the edited one onto the other "
        "(.githooks/pre-commit does it when core.hooksPath is .githooks)"
    )
