#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <release-tag> [--push]" >&2
  exit 1
fi

TAG_NAME="$1"
VERSION_NO_V="${TAG_NAME#v}"
PUSH="${2:-}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GH_BIN="${GH_BIN:-$(command -v gh || echo /home/linuxbrew/.linuxbrew/bin/gh)}"
REPO="${GMIND_REPO:-wakamex/gmind}"
TAP_REPO="${HOMEBREW_TAP_REPO:-wakamex/homebrew-tap}"
BUCKET_REPO="${SCOOP_BUCKET_REPO:-wakamex/scoop-bucket}"

actual_tag="$(git -C "$HERE" describe --exact-match --tags)"
if [[ "$actual_tag" != "$TAG_NAME" ]]; then
  echo "Error: current checkout is at '$actual_tag', expected tag '$TAG_NAME'" >&2
  exit 1
fi

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

"$GH_BIN" release download "$TAG_NAME" \
  --repo "$REPO" \
  --pattern "SHA256SUMS" \
  --dir "$tmpdir"

linux_sha256="$(awk -v f="gmind-${TAG_NAME}-x86_64-unknown-linux-gnu.tar.gz" '$2 == f || $2 == "*"f {print $1}' "$tmpdir/SHA256SUMS")"
macos_sha256="$(awk -v f="gmind-${TAG_NAME}-aarch64-apple-darwin.tar.gz" '$2 == f || $2 == "*"f {print $1}' "$tmpdir/SHA256SUMS")"
windows_sha256="$(awk -v f="gmind-${TAG_NAME}-x86_64-pc-windows-msvc.zip" '$2 == f || $2 == "*"f {print $1}' "$tmpdir/SHA256SUMS")"

test -n "$linux_sha256"
test -n "$macos_sha256"
test -n "$windows_sha256"

sed \
  -e "s/@TAG@/$TAG_NAME/g" \
  -e "s/@VERSION@/$VERSION_NO_V/g" \
  -e "s/@LINUX_X64_SHA256@/$linux_sha256/g" \
  -e "s/@MACOS_ARM64_SHA256@/$macos_sha256/g" \
  < "$HERE/packaging/homebrew/gmind.rb.template" \
  > "$tmpdir/gmind.rb"

sed \
  -e "s/@TAG@/$TAG_NAME/g" \
  -e "s/@VERSION@/$VERSION_NO_V/g" \
  -e "s/@WINDOWS_X64_SHA256@/$windows_sha256/g" \
  < "$HERE/packaging/scoop/gmind.json.template" \
  > "$tmpdir/gmind.json"

echo "Generated manifests in $tmpdir:"
echo "  Version:        $VERSION_NO_V ($TAG_NAME)"
echo "  Linux SHA-256:  $linux_sha256"
echo "  macOS SHA-256:  $macos_sha256"
echo "  Windows SHA-256:$windows_sha256"

if [[ "$PUSH" == "--push" ]]; then
  git_name="$(git -C "$HERE" config user.name || echo wakamex)"
  git_email="$(git -C "$HERE" config user.email || echo wakamex@users.noreply.github.com)"

  "$GH_BIN" repo clone "$TAP_REPO" "$tmpdir/homebrew-tap"
  git -C "$tmpdir/homebrew-tap" config user.name "$git_name"
  git -C "$tmpdir/homebrew-tap" config user.email "$git_email"
  mkdir -p "$tmpdir/homebrew-tap/Formula"
  cp "$tmpdir/gmind.rb" "$tmpdir/homebrew-tap/Formula/gmind.rb"
  git -C "$tmpdir/homebrew-tap" add Formula/gmind.rb
  if ! git -C "$tmpdir/homebrew-tap" diff --cached --quiet; then
    git -C "$tmpdir/homebrew-tap" commit -m "Update gmind to $TAG_NAME"
    git -C "$tmpdir/homebrew-tap" push origin HEAD
  fi

  "$GH_BIN" repo clone "$BUCKET_REPO" "$tmpdir/scoop-bucket"
  git -C "$tmpdir/scoop-bucket" config user.name "$git_name"
  git -C "$tmpdir/scoop-bucket" config user.email "$git_email"
  mkdir -p "$tmpdir/scoop-bucket/bucket"
  cp "$tmpdir/gmind.json" "$tmpdir/scoop-bucket/bucket/gmind.json"
  git -C "$tmpdir/scoop-bucket" add bucket/gmind.json
  if ! git -C "$tmpdir/scoop-bucket" diff --cached --quiet; then
    git -C "$tmpdir/scoop-bucket" commit -m "Update gmind to $TAG_NAME"
    git -C "$tmpdir/scoop-bucket" push origin HEAD
  fi
fi
