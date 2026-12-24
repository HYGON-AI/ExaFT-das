"""Identify the middleware in Linux memory maps and saved run records."""

from pathlib import Path

MIDDLEWARE_NAMES = ("libexaft_midware.so", "libftccl_midware.so")


def is_middleware(path):
    return Path(path).name in MIDDLEWARE_NAMES


def mapped_libraries(maps, *prefixes):
    libraries = set()
    for line in maps.splitlines():
        columns = line.split(maxsplit=5)
        if len(columns) == 6:
            path = columns[5].removesuffix(" (deleted)")
            if is_middleware(path) or Path(path).name.startswith(prefixes):
                libraries.add(path)
    return sorted(libraries)
