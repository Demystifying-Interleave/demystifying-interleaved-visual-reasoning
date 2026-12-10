# Environment variables for reproducing evaluations, interventions, and training ablations.
export LUMM_ROOT="${LUMM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/lumm_root}"
export LUMM_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LUMM_MODELS="${LUMM_MODELS:-$LUMM_ROOT/models}"
export LUMM_DATA="${LUMM_DATA:-$LUMM_ROOT/data}"
export LUMM_THIRD_PARTY="${LUMM_THIRD_PARTY:-$LUMM_ROOT/third_party}"
export LMUData="${LMUData:-$LUMM_DATA/LMUData}"
