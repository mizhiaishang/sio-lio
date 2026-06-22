#!/usr/bin/env bash
set -u

NAME="process"
LOG_FILE=""
RESTART_DELAY_SEC="${RESPAWN_DELAY_SEC:-1}"

usage() {
  echo "Usage: $0 --name NAME --log LOG_FILE [--restart-delay SEC] -- command [args...]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name)
      NAME="$2"
      shift 2
      ;;
    --log)
      LOG_FILE="$2"
      shift 2
      ;;
    --restart-delay)
      RESTART_DELAY_SEC="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    *)
      usage
      exit 2
      ;;
  esac
done

if [[ -z "${LOG_FILE}" || $# -eq 0 ]]; then
  usage
  exit 2
fi

mkdir -p "$(dirname "${LOG_FILE}")"

timestamp() {
  date '+%F %T'
}

while true; do
  printf '[%s] [%s] starting: %s\n' "$(timestamp)" "${NAME}" "$*" >>"${LOG_FILE}"
  "$@" >>"${LOG_FILE}" 2>&1
  status=$?
  printf '[%s] [%s] exited with status %d; restarting in %ss\n' \
    "$(timestamp)" "${NAME}" "${status}" "${RESTART_DELAY_SEC}" >>"${LOG_FILE}"
  sleep "${RESTART_DELAY_SEC}"
done
