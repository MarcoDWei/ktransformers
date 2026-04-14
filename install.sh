#!/usr/bin/env bash
set -euo pipefail

# Resolve the repository root (directory containing this script)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<EOF
Usage: $0 [SUBCOMMAND] [OPTIONS]

Installer for ktransformers (sglang + sgl-kernel + kt-kernel).
Can run all-in-one or step-by-step.

SUBCOMMANDS:
  all               Full install: sglang → sgl-kernel → ktransformers (default)
  sglang            Step 1: Install sglang python package
  sgl-kernel        Step 2: Build (Docker) and install sgl-kernel
  ktransformers     Step 3: Install kt-kernel + ktransformers
  -h, --help        Show this help message

OPTIONS:
  --editable        Install in editable/dev mode (-e) where applicable
  --skip-build      For sgl-kernel: skip Docker build, install existing wheel
  --manual          For ktransformers: manual CPU config (pass to kt-kernel)
  --no-clean        For ktransformers: skip build clean (pass to kt-kernel)

EXAMPLES:
  # Full install (recommended)
  $0

  # Step-by-step install
  $0 sglang
  $0 sgl-kernel
  $0 ktransformers

  # Full install, editable mode
  $0 all --editable

  # sgl-kernel already built, just install the wheel
  $0 sgl-kernel --skip-build

  # Only rebuild ktransformers with manual CPU config
  $0 ktransformers --manual

EOF
  exit 0
}

# ─── Helpers ───────────────────────────────────────────────────────────────────

log_step()  { echo ""; echo "=========================================="; echo "  $1"; echo "=========================================="; echo ""; }
log_info()  { echo "[INFO] $1"; }
log_warn()  { echo "[WARN] $1"; }
log_error() { echo "[ERROR] $1" >&2; }

# ─── Submodule init ────────────────────────────────────────────────────────────

init_submodules() {
  log_step "Initializing git submodules"
  if [ ! -d "$REPO_ROOT/.git" ]; then
    log_warn "Not a git repository. Skipping submodule init."
    return 0
  fi
  cd "$REPO_ROOT"
  git submodule update --init --recursive
  log_info "Submodules initialized successfully."
}

# ─── Step 1: sglang ───────────────────────────────────────────────────────────

do_install_sglang() {
  local editable="${1:-0}"
  local sglang_dir="$REPO_ROOT/third_party/sglang"

  log_step "Step 1: Installing sglang"

  if [ ! -f "$sglang_dir/python/pyproject.toml" ]; then
    log_error "sglang source not found at $sglang_dir/python/"
    log_error "Run 'git submodule update --init --recursive' first."
    exit 1
  fi

  cd "$sglang_dir"

  # Apply patches before install
  local patch_dir="$REPO_ROOT/patches"
  if [ -d "$patch_dir" ]; then
    for patch in "$patch_dir"/sglang-*.patch; do
      [ -f "$patch" ] || continue
      if git apply --check "$patch" 2>/dev/null; then
        log_info "Applying patch: $(basename "$patch")"
        git apply "$patch"
      else
        log_info "Patch already applied or not applicable: $(basename "$patch")"
      fi
    done
  fi

  if [ "$editable" = "1" ]; then
    log_info "Installing sglang in editable mode..."
    pip install -e "./python[all]"
  else
    log_info "Installing sglang..."
    pip install "./python[all]"
  fi
  log_info "sglang installed successfully."
}

# ─── Step 2: sgl-kernel ───────────────────────────────────────────────────────

do_install_sgl_kernel() {
  local skip_build="${1:-0}"
  local sgl_kernel_dir="$REPO_ROOT/third_party/sglang/sgl-kernel"

  log_step "Step 2: sgl-kernel"

  # ── Find or build wheel ──
  local wheel=""
  wheel=$(ls -t "$sgl_kernel_dir/dist/"sgl_kernel*.whl 2>/dev/null | head -1) || true

  if [ "$skip_build" = "1" ]; then
    log_info "Skipping Docker build (--skip-build)."
    if [ -z "$wheel" ]; then
      log_error "No pre-built wheel found in $sgl_kernel_dir/dist/"
      log_error "Run '$0 sgl-kernel' (without --skip-build) first."
      exit 1
    fi
  else
    if [ ! -f "$sgl_kernel_dir/build.sh" ]; then
      log_error "sgl-kernel source not found at $sgl_kernel_dir"
      log_error "Run 'git submodule update --init --recursive' first."
      exit 1
    fi

    log_info "Building sgl-kernel via build.sh (Docker-based)..."
    cd "$sgl_kernel_dir"

    local py_ver cuda_ver
    py_ver=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
    cuda_ver=$(nvcc --version 2>/dev/null | grep -oP 'release \K[0-9]+\.[0-9]+' || echo "12.9")
    log_info "Python: $py_ver, CUDA: $cuda_ver, Arch: $(uname -m)"

    bash build.sh "$py_ver" "$cuda_ver"

    wheel=$(ls -t "$sgl_kernel_dir/dist/"sgl_kernel*.whl 2>/dev/null | head -1) || true
    if [ -z "$wheel" ]; then
      log_error "Build finished but no wheel found in $sgl_kernel_dir/dist/"
      exit 1
    fi
  fi

  # ── Install wheel ──
  log_info "Installing wheel: $wheel"
  pip install "$wheel" --force-reinstall --no-deps
  log_info "sgl-kernel installed successfully."
}

# ─── Step 3: ktransformers (kt-kernel + ktransformers) ────────────────────────

do_install_ktransformers() {
  local editable="${1:-0}"
  shift || true
  local kt_args=("$@")

  # 3a. kt-kernel
  log_step "Step 3a: Installing kt-kernel"
  local kt_install="$REPO_ROOT/kt-kernel/install.sh"
  if [ ! -f "$kt_install" ]; then
    log_error "kt-kernel/install.sh not found"
    exit 1
  fi
  cd "$REPO_ROOT/kt-kernel"
  bash ./install.sh build "${kt_args[@]+"${kt_args[@]}"}"

  # 3b. ktransformers python package
  log_step "Step 3b: Installing ktransformers python package"
  cd "$REPO_ROOT"
  if [ -f "pyproject.toml" ] || [ -f "setup.py" ]; then
    if [ "$editable" = "1" ]; then
      pip install -e .
    else
      pip install .
    fi
    log_info "ktransformers installed successfully."
  else
    log_warn "No pyproject.toml or setup.py in $REPO_ROOT — skipping ktransformers pip install."
  fi
}

# ─── Subcommand: all ──────────────────────────────────────────────────────────

do_install_all() {
  local editable=0
  local skip_build=0
  local kt_args=()

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --editable)    editable=1; shift ;;
      --skip-build)  skip_build=1; shift ;;
      --manual)      kt_args+=("--manual"); shift ;;
      --no-clean)    kt_args+=("--no-clean"); shift ;;
      -h|--help)     usage ;;
      *)             log_error "Unknown option: $1"; usage ;;
    esac
  done

  init_submodules

  do_install_sglang "$editable"
  do_install_sgl_kernel "$skip_build"
  do_install_ktransformers "$editable" "${kt_args[@]+"${kt_args[@]}"}"

  log_step "All done!"
  echo "  Verify: python -c 'import sglang; import sgl_kernel; print(\"OK\")'"
  echo ""
}

# ─── Dispatcher ───────────────────────────────────────────────────────────────

SUBCMD="all"
if [[ $# -gt 0 ]]; then
  case "$1" in
    all|sglang|sgl-kernel|ktransformers) SUBCMD="$1"; shift ;;
    -h|--help) usage ;;
    -*)        SUBCMD="all" ;;
    *)         log_error "Unknown subcommand: $1"; usage ;;
  esac
fi

case "$SUBCMD" in
  all)
    do_install_all "$@"
    ;;
  sglang)
    editable=0
    for arg in "$@"; do
      case "$arg" in --editable) editable=1 ;; -h|--help) usage ;; *) log_error "Unknown option: $arg"; usage ;; esac
    done
    init_submodules
    do_install_sglang "$editable"
    ;;
  sgl-kernel)
    skip_build=0
    for arg in "$@"; do
      case "$arg" in --skip-build) skip_build=1 ;; -h|--help) usage ;; *) log_error "Unknown option: $arg"; usage ;; esac
    done
    init_submodules
    do_install_sgl_kernel "$skip_build"
    ;;
  ktransformers)
    editable=0; kt_args=()
    for arg in "$@"; do
      case "$arg" in --editable) editable=1 ;; --manual) kt_args+=("--manual") ;; --no-clean) kt_args+=("--no-clean") ;; -h|--help) usage ;; *) log_error "Unknown option: $arg"; usage ;; esac
    done
    do_install_ktransformers "$editable" "${kt_args[@]+"${kt_args[@]}"}"
    ;;
esac
