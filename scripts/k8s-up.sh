#!/usr/bin/env bash
# Sobe o ambiente k8s local (kind). Na primeira vez cria tudo; depois só religa o cluster parado.
# Uso: scripts/k8s-up.sh   (rodar da raiz do repositório)
set -euo pipefail
cd "$(dirname "$0")/.."

CLUSTER=p4a-dev
NODE=$CLUSTER-control-plane
NETWORK=p4a-kind
IMAGE=protection4all-api:dev
CTX=kind-$CLUSTER

for cmd in docker kind kubectl helm; do
  command -v "$cmd" >/dev/null || { echo "Falta instalar: $cmd" >&2; exit 1; }
done
[ -f docker/.env ] || { echo "Falta docker/.env (copie de docker/.env.example)" >&2; exit 1; }

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "==> Cluster $CLUSTER já existe, religando"
  docker start "$NODE" >/dev/null
  until kubectl --context "$CTX" get nodes 2>/dev/null | grep -q ' Ready'; do sleep 3; done
else
  echo "==> Criando o cluster $CLUSTER"
  # Rede só IPv4: aqui localhost resolve para ::1 e, com IPv6 na rede, o Docker repassa por IPv6 e o k8s não atende
  docker network inspect "$NETWORK" >/dev/null 2>&1 || docker network create "$NETWORK" >/dev/null
  KIND_EXPERIMENTAL_DOCKER_NETWORK=$NETWORK kind create cluster --name "$CLUSTER" --config cluster/kind-config.yaml
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "==> Construindo a imagem $IMAGE"
  docker compose -f docker/docker-compose.yml build api
fi
echo "==> Carregando a imagem no cluster"
kind load docker-image "$IMAGE" --name "$CLUSTER" >/dev/null

if ! kubectl --context "$CTX" get secret protection4all-env >/dev/null 2>&1; then
  echo "==> Criando o Secret a partir de docker/.env"
  kubectl --context "$CTX" create secret generic protection4all-env --from-env-file=docker/.env >/dev/null
fi

echo "==> Traefik (Helm)"
helm repo add traefik https://traefik.github.io/charts >/dev/null 2>&1 || true
helm upgrade --install traefik traefik/traefik --version 43.2.0 --kube-context "$CTX" \
  -n traefik --create-namespace -f cluster/traefik-values.yaml >/dev/null

echo "==> Aplicando os manifestos de k8s/"
kubectl --context "$CTX" apply -R -f k8s/ | grep -v unchanged || true

echo "==> Esperando a API (na primeira vez baixa ~5 GB de modelos)"
kubectl --context "$CTX" rollout status deployment/api --timeout=15m
kubectl --context "$CTX" wait --for=condition=Ready pod --all --timeout=5m >/dev/null
until curl -sf -m 5 localhost:8075/health >/dev/null; do sleep 3; done

cat <<MSG

Pronto:
  API         http://localhost:8075   (docs em /docs)
  Grafana     http://grafana.localhost:8075
  Prometheus  http://localhost:9090
Para desligar: scripts/k8s-down.sh
MSG
