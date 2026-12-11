#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export RL_SMOKE_PYTHON=/scratch/gilbreth/pham156/math-reasoning-agent/env/rl-plots/bin/python
bash scripts/rl/smoke_python.sh -m scripts.paper.prepare_story_poster
