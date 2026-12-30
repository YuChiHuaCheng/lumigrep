#!/usr/bin/env sh
# LumiGrep one-line installer for macOS (Apple Silicon) and Linux (x86_64)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/YuChiHuaCheng/lumigrep/main/install.sh | sh
# Options (via env vars):
#   LUMIGREP_PACK=pro|lite|none   Model pack to install automatically (default: pro)
#   LUMIGREP_INSTALL_DIR=<path>   Install directory (default: ~/.local/bin)
#   LUMIGREP_MIRROR=<prefix>      Optional GitHub mirror prefix (e.g. https://gh-proxy.com)
#   LUMIGREP_VERSION=v0.1.0       Release tag to install (default: v0.1.0)

set -eu

REPO="YuChiHuaCheng/lumigrep"
VERSION="${LUMIGREP_VERSION:-v0.1.0}"
PACK="${LUMIGREP_PACK:-pro}"
INSTALL_DIR="${LUMIGREP_INSTALL_DIR:-$HOME/.local/bin}"
MIRROR="${LUMIGREP_MIRROR:-}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|aarch64) ASSET="lumigrep-macos-arm64.tar.gz" ;;
      *)
        echo "error: Intel macOS ($ARCH) is not supported yet (Apple Silicon arm64 required)." >&2
        exit 1
        ;;
    esac
    ;;
  Linux)
    case "$ARCH" in
      x86_64|amd64) ASSET="lumigrep-linux-x64.tar.gz" ;;
      *)
        echo "error: unsupported Linux architecture: $ARCH (x86_64 required)." >&2
        exit 1
        ;;
    esac
    ;;
  *)
    echo "error: unsupported OS: $OS. On Windows, use install.ps1 in PowerShell." >&2
    exit 1
    ;;
esac

RAW_URL="https://github.com/${REPO}/releases/download/${VERSION}/${ASSET}"
if [ -n "$MIRROR" ]; then
  PREFIX="$(printf '%s' "$MIRROR" | sed 's:/*$::')"
  URL="${PREFIX}/${RAW_URL}"
else
  URL="$RAW_URL"
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/lumigrep-install.XXXXXX")"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT INT TERM

echo "Installing LumiGrep ${VERSION} (${ASSET}) ..."
curl -fL --retry 3 --progress-bar "$URL" -o "${TMP_DIR}/${ASSET}"

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" -C "$TMP_DIR"
cp "${TMP_DIR}/lumigrep" "${INSTALL_DIR}/lumigrep"
chmod +x "${INSTALL_DIR}/lumigrep"

# Copy bundled shared libraries if any exist alongside binary
for lib in "${TMP_DIR}"/*.dylib "${TMP_DIR}"/*.so*; do
  if [ -f "$lib" ]; then
    cp "$lib" "$INSTALL_DIR/"
  fi
done

if [ "$OS" = "Darwin" ] && command -v xattr >/dev/null 2>&1; then
  xattr -dr com.apple.quarantine "${INSTALL_DIR}/lumigrep" 2>/dev/null || true
fi

echo "Installed binary -> ${INSTALL_DIR}/lumigrep"

if [ "$PACK" != "none" ]; then
  echo ""
  echo "Downloading offline model pack '${PACK}' (set LUMIGREP_PACK=lite for 90 MB, or none to skip) ..."
  if [ -n "$MIRROR" ]; then
    "${INSTALL_DIR}/lumigrep" models download --pack "$PACK" --mirror "$MIRROR"
  else
    "${INSTALL_DIR}/lumigrep" models download --pack "$PACK"
  fi
fi

echo ""
case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo "NOTE: Add ${INSTALL_DIR} to your PATH to run 'lumigrep' directly:"
    echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
    echo ""
    ;;
esac

echo "Done! Try searching a photo folder:"
echo "  lumigrep \"交换戒指特写\" --dir ./photos --top 6"
