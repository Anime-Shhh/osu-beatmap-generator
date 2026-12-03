#!/usr/bin/env bash
# osu-gen (v3 beta), an osu! beatmap generator, for Linux and macOS.
# The first run installs everything into this folder; later runs just start. To uninstall, delete this folder.
set -euo pipefail

install_torch() {
  if [ "$(uname -s)" = Darwin ]; then
    tools/uv pip install --python .venv/bin/python "torch==$TORCH_VERSION"
  else
    local index=https://download.pytorch.org/whl/cpu
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then index=https://download.pytorch.org/whl/cu128; fi
    echo "Installing PyTorch from $index"
    tools/uv pip install --python .venv/bin/python "torch==$TORCH_VERSION" --index-url "$index"
  fi
  echo "$TORCH_VERSION" > .venv/torch.installed
}

# Everything runs inside main, which bash reads in full before running it, so an update can replace this file.
main() {
  local self
  self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
  cd "$(dirname "$self")"
  if [ -f update/staged.json ] && [ -x .venv/bin/python ]; then
    .venv/bin/python -m src.v3.app.update apply || true      # install an update downloaded in the app,
    exec bash "$self" "$@"                                   # then start again from the new launcher
  fi
  UV_VERSION=0.13.9
  TORCH_VERSION=2.10.0
  export UV_PYTHON_INSTALL_DIR="$PWD/tools/python" UV_CACHE_DIR="$PWD/tools/cache"
  export PYTHONUNBUFFERED=1
  export UV_HTTP_TIMEOUT=60 UV_HTTP_RETRIES=5   # a stalled connection fails and retries instead of hanging
  if [ ! -f .venv/installed.ok ]; then
    echo "First run: installing Python, PyTorch and the app into this folder. This takes a few minutes."
    if [ ! -x tools/uv ]; then
      local asset sum got
      case "$(uname -s)-$(uname -m)" in
        Linux-x86_64)  asset=uv-x86_64-unknown-linux-gnu;  sum=a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5 ;;
        Darwin-arm64)  asset=uv-aarch64-apple-darwin;      sum=5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca ;;
        Darwin-x86_64) asset=uv-x86_64-apple-darwin;       sum=617a3211261b0fc739562f0071aa34e9739797c510208ede8e2977c30903d041 ;;
        *) echo "Unsupported platform $(uname -s)-$(uname -m)"; exit 1 ;;
      esac
      mkdir -p tools
      curl -fsSL -o tools/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$asset.tar.gz"
      got=$( (command -v sha256sum >/dev/null && sha256sum tools/uv.tar.gz || shasum -a 256 tools/uv.tar.gz) | cut -d' ' -f1)
      [ "$got" = "$sum" ] || { echo "uv download failed its checksum"; rm -f tools/uv.tar.gz; exit 1; }
      tar -xzf tools/uv.tar.gz -C tools --strip-components=1
      rm tools/uv.tar.gz
    fi
    rm -rf .venv
    tools/uv venv --managed-python --python 3.12 .venv
    install_torch
    tools/uv pip install --python .venv/bin/python -r requirements-app.txt
    cp requirements-app.txt .venv/requirements.installed
    touch .venv/installed.ok
  else
    # after an update: install what the new version needs (another PyTorch is rare; other packages are quick)
    [ -f .venv/torch.installed ] || echo "$TORCH_VERSION" > .venv/torch.installed
    if [ "$(cat .venv/torch.installed)" != "$TORCH_VERSION" ]; then
      echo "This version of osu-gen needs PyTorch $TORCH_VERSION. Downloading it once..."
      install_torch
    fi
    if ! cmp -s requirements-app.txt .venv/requirements.installed; then
      echo "Updating the app's packages..."
      tools/uv pip install --python .venv/bin/python -r requirements-app.txt
      cp requirements-app.txt .venv/requirements.installed
    fi
  fi
  exec .venv/bin/python -m src.v3.app "$@"
}
main "$@"
