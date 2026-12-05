"""Local source path checks, independent of document permissions."""

from pathlib import Path

from kb_agent.config import local_path


def normalized(path):
    return local_path(path, Path.cwd())


def linked(path):
    return any(p.is_symlink() or p.is_junction() for p in (path, *path.parents))


def checked_source(path):
    path = normalized(path)
    if linked(path) or any(
        part.casefold() == ".env" or part.casefold().startswith(".env.") for part in path.parts
    ):
        raise ValueError("SOURCE_PATH_INVALID")
    return path
