#!/usr/bin/env bash
set -euo pipefail

# JFrog uses the version in the wheel metadata, so stamp it before building.
sed -i -E "s/^version = \"[^\"]*\"$/version = \"${PACKAGE_VERSION}\"/" pyproject.toml
grep -Fxq "version = \"${PACKAGE_VERSION}\"" pyproject.toml
python -m build --outdir output
