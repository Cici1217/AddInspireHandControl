#!/usr/bin/env bash
# G1-local decoupled WBC, using the same body directory/network as run_body.sh.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
runtime="$PWD/decoupled"
exec 9>"$PWD/.decoupled_body.lock"
flock -n 9 || { echo 'Another decoupled controller or installation is running.' >&2; exit 1; }

if [[ "${1:-}" == --setup ]]; then
    shift
    exec bash "$runtime/setup.sh" "$@"
fi

python="$runtime/.venv/bin/python"
[[ -x "$python" ]] || { echo 'Run run_decoupled_body.sh --setup first.' >&2; exit 1; }
interface=$(ip -4 -o addr show | awk '$4 ~ /^192\.168\.123\./ {print $2; exit}')
[[ -n "$interface" ]] || { echo 'G1 internal DDS interface (192.168.123.x) not found' >&2; exit 1; }

# Do not compete with 01 even when it was started outside this web console.
case " ${*} " in
    *' --check '*|*' --read-state '*) ;;
    *) exec 8>"$PWD/.body_control.lock"
       flock -n 8 || { echo 'Another body controller (01 or 1.5) is running.' >&2; exit 1; }
       if pgrep -f '[/]g1_deploy_onnx_ref( |$)' >/dev/null; then
           echo '01 SONIC body controller is running; stop it before starting 1.5.' >&2
           exit 1
       fi ;;
esac

export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
export CYCLONEDDS_HOME="$runtime/.cyclonedds"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1
export XDG_CACHE_HOME="$runtime/.cache"
export PYTHONDONTWRITEBYTECODE=1
cd -- "$runtime"
exec "$python" -u -m gear_sonic.scripts.run_decoupled_wbc --mode real --interface "$interface" "$@"
