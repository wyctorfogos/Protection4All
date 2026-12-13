#!/usr/bin/env bash
# Derruba o ambiente k8s local.
# Uso: scripts/k8s-down.sh           desliga, guardando tudo (cache dos modelos incluído)
#      scripts/k8s-down.sh --delete  apaga o cluster e a rede; a próxima subida baixa os modelos de novo
set -euo pipefail

CLUSTER=p4a-dev
NETWORK=p4a-kind

case "${1:-}" in
  "")
    docker stop "$CLUSTER-control-plane" >/dev/null
    echo "Cluster $CLUSTER desligado. Para religar: scripts/k8s-up.sh"
    ;;
  --delete)
    kind delete cluster --name "$CLUSTER"
    docker network rm "$NETWORK" >/dev/null 2>&1 || true
    echo "Cluster $CLUSTER e rede $NETWORK apagados."
    ;;
  *)
    echo "Uso: $0 [--delete]" >&2; exit 1 ;;
esac
