# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

"""Mirror the public headers into a Doxygen-friendly staging tree.

Doxygen determines the language of a file from its extension. CUDAManagedHeap's
public umbrella header is intentionally named ``memory``, so this step copies
it with an additional ``.hpp`` suffix before Doxygen parses the headers. The
generated tree is only a documentation input; it is not part of the public
include interface.
"""

from pathlib import Path
import shutil


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    target = root / "build" / "docs" / "doxygen-input" / "cu_managed"

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    for source_root in [root / "include" / "cu_managed",
                        root / "application_include" / "cu_managed"]:
        for source_file in sorted(source_root.rglob("*")):
            if not source_file.is_file():
                continue
            relative = source_file.relative_to(source_root)
            destination = target / relative
            if not source_file.suffix:
                destination = destination.with_name(destination.name + ".hpp")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, destination)


if __name__ == "__main__":
    main()
