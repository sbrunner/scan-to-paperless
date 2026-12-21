# Copyright (c) 2026 Stéphane Brunner

import re
from pathlib import Path

# Locally the tests are run from the repository root, but inside the tests image the tests
# are run from /tests (bind mounted) and the repository is copied to /opt, so the Dockerfile
# is found from its known locations.
_DOCKERFILE_CANDIDATES = (
    Path(__file__).parents[1] / "Dockerfile",
    Path("/opt/Dockerfile"),
)


def test_dockerfile_last_user_is_not_root():
    # The Trivy rule DS-0002 checks the last USER instruction of the Dockerfile
    candidates = [candidate for candidate in _DOCKERFILE_CANDIDATES if candidate.is_file()]
    assert candidates, "The Dockerfile is not reachable from the tests"
    users = re.findall(
        r"(?mi)^[ \t]*USER[ \t]+(\S+)",
        candidates[0].read_text(encoding="utf-8"),
    )
    assert users
    assert users[-1].lower() not in ("root", "0")
