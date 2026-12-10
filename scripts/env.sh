# Source this (from the main checkout or any worktree) before running MrRobo:
#   source scripts/env.sh
# It points every outside dependency at one root, the directory that holds the main checkout
# (override with MRROBO_ROOT); see "What lives outside the repository" in README.md.
_mr_checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
case $_mr_checkout in */.claude/worktrees/*) _mr_repo=${_mr_checkout%/.claude/worktrees/*} ;; *) _mr_repo=$_mr_checkout ;; esac
export MRROBO_ROOT=${MRROBO_ROOT:-$(dirname "$_mr_repo")}
export ARENA_ROOT=${ARENA_ROOT:-$MRROBO_ROOT/IsaacLab-Arena}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$MRROBO_ROOT/python}   # base CPython for new venvs
export PYTHONPATH=$_mr_checkout                                              # this checkout's mrrobo, for workers too
export HF_HOME=$_mr_repo/.scratch/hf HF_HUB_OFFLINE=1                       # pinned Qwen weights, no downloads
export XDG_CACHE_HOME=$_mr_repo/.scratch/learner-cache                       # vLLM, Triton, torch; object layouts
export TMPDIR=$_mr_repo/.scratch/tmp
export MRROBO_WORKER_HOME=$_mr_repo/.scratch/arena-home                      # simulators' $HOME (Isaac Sim caches)
export MRROBO_ISAAC_CACHE=$_mr_repo/.scratch/isaac-cache                     # shared by Harbor trials
mkdir -p "$TMPDIR" "$MRROBO_WORKER_HOME" "$MRROBO_ISAAC_CACHE"
unset _mr_checkout _mr_repo
