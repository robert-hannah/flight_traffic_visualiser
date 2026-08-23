from pathlib import Path

from setuptools import find_packages, setup

ROOT = Path(__file__).parent


# In requirements.txt because a development checkout needs them, but not things
# the library itself imports - so they must not become install_requires and be
# imposed on everyone who installs globe-vis. pytest is offered as an extra
# instead; setuptools is what builds the package and is never a runtime need.
NOT_RUNTIME_DEPENDENCIES = ("pytest", "setuptools")


def read_requirements() -> list[str]:
    """Runtime dependencies, taken from requirements.txt so there is one list."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirements = [
        line.strip() for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return [
        item for item in requirements
        if not item.lower().startswith(NOT_RUNTIME_DEPENDENCIES)
    ]


setup(
    name="globe-vis",
    version="0.1.0",
    description="Commercial-airliner monitoring over a textured WGS84 globe",
    long_description=(ROOT / "README.md").read_text(encoding="utf-8"),
    long_description_content_type="text/markdown",
    # Only the library. `main.py` is the composition root and stays a top-level
    # script, as does the test suite.
    packages=find_packages(include=["globe_vis", "globe_vis.*"]),
    python_requires=">=3.12",
    install_requires=read_requirements(),
    extras_require={"test": ["pytest>=9.1"]},
    zip_safe=False,
)
