#!/usr/bin/env bash
# One version command for the CLI release: bump every manifest, update the
# changelog, verify they agree, commit and create the release tag. Pushing the
# tag (`--push`) triggers the existing Woodpecker publish pipeline.
#
# Usage:
#   bash scripts/release.sh 0.5.0 [--notes "summary"] [--push]
#                            [--no-commit] [--no-tag] [--allow-dirty] [--dry-run]
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}

version="${1:-}"
shift || true
[ -n "$version" ] || usage
version="${version#v}"
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must be X.Y.Z (got '$version')" >&2; exit 2; }

notes=""
push=0
commit=1
tag=1
allow_dirty=0
dry_run=0
while [ $# -gt 0 ]; do
  case "$1" in
    --notes) shift; notes="${1:-}"; [ -n "$notes" ] || { echo "--notes needs a value" >&2; exit 2; } ;;
    --push) push=1 ;;
    --no-commit) commit=0; tag=0 ;;
    --no-tag) tag=0 ;;
    --allow-dirty) allow_dirty=1 ;;
    --dry-run) dry_run=1 ;;
    *) usage ;;
  esac
  shift
done

if [ "$allow_dirty" -eq 0 ] && [ "$dry_run" -eq 0 ]; then
  if [ -n "$(git status --porcelain)" ]; then
    echo "working tree is dirty; commit/stash first (or pass --allow-dirty)" >&2
    exit 1
  fi
fi

if [ -n "$(git tag --list "v$version")" ]; then
  echo "tag v$version already exists" >&2
  exit 1
fi

if [ "$dry_run" -eq 1 ]; then
  echo "[dry-run] klava-cli release v$version"
  echo "  - update Cargo.toml [package], pyproject.toml and npm/package.json to $version"
  echo "  - insert CHANGELOG.md section for $version"
  echo "  - run scripts/check-version.sh"
  if [ "$commit" -eq 1 ]; then
    echo "  - git commit -m 'release: klava $version'"
  fi
  if [ "$tag" -eq 1 ]; then
    echo "  - git tag v$version"
  fi
  if [ "$push" -eq 1 ]; then
    echo "  - git push origin HEAD + v$version"
  fi
  exit 0
fi

VERSION="$version" NOTES="${notes:-Release v$version.}" python3 - <<'PY'
import datetime, json, os, re
from pathlib import Path
version = os.environ["VERSION"]
notes = os.environ["NOTES"]

# Cargo.toml: only [package] version, never [workspace.package].
cargo = Path("Cargo.toml")
text = cargo.read_text()
m = re.search(r"(?ms)^\[package\]\n(.*?)(?=^\[|\Z)", text)
assert m, "Cargo.toml has no [package] section"
block = m.group(0)
new_block, n = re.subn(r'(?m)^(version\s*=\s*")[^"]+(")', rf'\g<1>{version}\g<2>', block, count=1)
assert n == 1, "Cargo.toml [package] version not found"
cargo.write_text(text[:m.start()] + new_block + text[m.end():])

# pyproject.toml: first top-level version line.
py = Path("pyproject.toml")
text = py.read_text()
new_text, n = re.subn(r'(?m)^(version\s*=\s*")[^"]+(")', rf'\g<1>{version}\g<2>', text, count=1)
assert n == 1, "pyproject.toml version not found"
py.write_text(new_text)

# npm/package.json: only the top-level version field, preserving formatting.
npm = Path("npm/package.json")
text = npm.read_text()
data = json.loads(text)
old = data["version"]
new_text, n = re.subn(r'(?m)^(\s*"version"\s*:\s*")' + re.escape(old) + r'(")', rf'\g<1>{version}\g<2>', text, count=1)
assert n == 1, "npm/package.json version not found"
npm.write_text(new_text)

# Cargo.lock: the root package version is part of the lockfile; --locked
# builds (maturin/CI) require it to match Cargo.toml.
lock = Path("Cargo.lock")
text = lock.read_text()
new_text, n = re.subn(
    r'(?ms)(\[\[package\]\]\nname = "klava"\nversion = ")[^"]+(")',
    rf'\g<1>{version}\g<2>', text, count=1)
assert n == 1, "Cargo.lock root klava package not found"
lock.write_text(new_text)

# CHANGELOG.md: idempotent; insert a new section under the title.
cl = Path("CHANGELOG.md")
text = cl.read_text()
if not re.search(rf'(?m)^## \[{re.escape(version)}\]', text):
    today = datetime.date.today().isoformat()
    section = f"## [{version}] - {today}\n\n### Changed\n\n- {notes}\n\n"
    m = re.search(r'(?m)^## \[', text)
    if m:
        text = text[:m.start()] + section + text[m.start():]
    else:
        text = text.rstrip() + "\n\n" + section
    cl.write_text(text)
PY

bash scripts/check-version.sh

if [ "$commit" -eq 1 ]; then
  git add Cargo.toml Cargo.lock pyproject.toml npm/package.json CHANGELOG.md
  git commit -m "release: klava $version"
  if [ "$tag" -eq 1 ]; then
    git tag -a "v$version" -m "klava $version"
  fi
fi

if [ "$push" -eq 1 ]; then
  [ "$commit" -eq 1 ] || { echo "--push requires a commit/tag" >&2; exit 2; }
  git push origin HEAD
  [ "$tag" -eq 1 ] && git push origin "v$version"
  echo "pushed; Woodpecker tag pipeline will publish crates.io, PyPI and npm"
fi
echo "klava-cli v$version ready"
