# Contributing to CUDAManagedHeap

Thank you for considering a contribution. CUDAManagedHeap is distributed under
the MIT-style license in [LICENSE](LICENSE). By making a contribution, you agree
that your contribution is licensed under those terms. No separate contributor
license agreement is required.

## Developer Certificate of Origin 1.1

Every commit you author must carry a sign-off certifying the following text.
The text below is the Developer Certificate of Origin 1.1, used verbatim.

```text
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

The canonical text is available at <https://developercertificate.org/>.

## Signing off

Add a sign-off line to every commit you author:

```text
Signed-off-by: Your Name <your.email@example.com>
```

Use your real name and a valid email address, and use the same identity as the
commit author. The easiest way is:

```bash
git commit -s
```

The sign-off must be a separate line in the commit message. If you have
already committed, you can amend the commit with:

```bash
git commit --amend -s --no-edit
```

Each new commit in a pull request is checked for a `Signed-off-by:` line by the
repository's DCO workflow. Pull requests with unsigned commits may be rejected.
If you contribute on behalf of an employer or other organization, make sure you
have the authority to submit the contribution under the project's license.

Contributors retain copyright in their contributions. If you cannot certify the
DCO statements for a contribution, do not submit it.

## Copyright notices

New C++, CUDA, CMake, test, and example files authored for CUDAManagedHeap begin
with:

```cpp
// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner
```

CMake files use `#` comments for the same header. Files incorporating original
ScatterAlloc code retain the original copyright notices and list later
modifications with `SPDX-FileContributor`; they must not replace or remove the
upstream attribution. Markdown guides remain covered by the project-level
[LICENSE](LICENSE) and attribution in the README.

## Documentation

The published documentation is built from the Markdown guides in `docs/` and
Doxygen comments in the public headers under `include/cu_managed/`. Public API
changes should add or update Doxygen comments for the affected classes and
functions.

The documentation workflow builds the site on pull requests and uploads the
HTML as the `docs-html` artifact. It deploys the `master` branch to GitHub Pages
when the repository plan supports Pages and the
`CUDAMANAGEDHEAP_DEPLOY_PAGES` Actions variable is `true`. To build locally:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r docs/requirements.txt
python docs/prepare_doxygen_input.py
doxygen docs/Doxyfile
sphinx-build -W --keep-going -b html docs build/docs/html
```

Open `build/docs/html/index.html` to inspect the result.
