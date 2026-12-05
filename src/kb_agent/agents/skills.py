"""Instruction-only skills (#43): SKILL.md texts the agent may load into its context.

A skill directory holds one SKILL.md: a front matter with ``name`` and ``description``,
then the instructions. Only that file is read; nothing in the directory runs, and other
files are never opened (scripted skills belong to K9, behind a sandbox). Loaded text is
guidance for the planner, never evidence.
"""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

BUILTIN = Path(__file__).resolve().parents[1] / "skills"
NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+){0,7}")
MAX_SKILLS = 8
MAX_DESCRIPTION = 300
MAX_INSTRUCTIONS = 6000
MAX_FILE_BYTES = 32 * 1024


class SkillError(ValueError):
    pass


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    instructions: str
    sha256: str  # Of the SKILL.md bytes, for run records.


def parse_skill(raw, name):
    """One SKILL.md; the front matter may hold only ``name`` and ``description``."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise SkillError("SKILL_INVALID") from None
    lines = text.replace("\r\n", "\n").split("\n")
    if not lines or lines[0] != "---" or "---" not in lines[1:]:
        raise SkillError("SKILL_INVALID")
    end = lines.index("---", 1)
    fields = {}
    for line in lines[1:end]:
        key, colon, value = line.partition(":")
        if not colon or key not in {"name", "description"} or key in fields:
            raise SkillError("SKILL_INVALID")
        fields[key] = value.strip()
    instructions = "\n".join(lines[end + 1 :]).strip()
    if (
        set(fields) != {"name", "description"}
        or fields["name"] != name
        or NAME.fullmatch(name) is None
        or not 1 <= len(fields["description"]) <= MAX_DESCRIPTION
        or not 1 <= len(instructions) <= MAX_INSTRUCTIONS
    ):
        raise SkillError("SKILL_INVALID")
    return Skill(name, fields["description"], instructions, hashlib.sha256(raw).hexdigest())


def load_skills(directory=BUILTIN):
    """Every ``<name>/SKILL.md`` under ``directory``, by name; any invalid one fails all."""
    directory = Path(directory)
    skills = []
    for child in sorted(directory.iterdir(), key=lambda path: path.name):
        if not child.is_dir():
            continue
        path = child / "SKILL.md"
        if child.is_symlink() or path.is_symlink() or not path.is_file():
            raise SkillError("SKILL_INVALID")
        raw = path.read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            raise SkillError("SKILL_INVALID")
        skills.append(parse_skill(raw, child.name))
    if not 1 <= len(skills) <= MAX_SKILLS:
        raise SkillError("SKILL_INVALID")
    return tuple(skills)
