#!/usr/bin/env bash
#
# RDTII-AEGIS init container bootstrap (R12.2).
#
# One-shot job that prepares the topology so `docker compose up` is the only
# command an administrator needs:
#   1. Wait for ollama, neo4j, and postgres to accept connections.
#   2. `ollama pull` the configured open-weight models (local registry only).
#   3. Apply Neo4j uniqueness constraints (idempotent).
#   4. Run PostgreSQL migrations (idempotent).
#
# Model identifiers and connection settings are read from the environment
# (see .env.example) so changing a model needs no code changes (R12.5).

set -euo pipefail

# --- Configuration (defaults mirror .env.example) ---------------------------
OLLAMA_HOST="${OLLAMA_HOST:-http://ollama:11434}"

AEGIS_CLASSIFIER_MODEL="${AEGIS_CLASSIFIER_MODEL:-llama3.1:8b}"
AEGIS_REASONER_MODEL="${AEGIS_REASONER_MODEL:-qwen2.5:14b}"
AEGIS_EMBEDDING_MODEL="${AEGIS_EMBEDDING_MODEL:-bge-m3}"

NEO4J_HOST="${NEO4J_HOST:-neo4j}"
NEO4J_BOLT_PORT="${NEO4J_BOLT_PORT:-7687}"
NEO4J_USER="${NEO4J_USER:-neo4j}"
NEO4J_PASSWORD="${NEO4J_PASSWORD:-changeme}"

POSTGRES_DSN="${POSTGRES_DSN:-postgresql://aegis:changeme@postgres:5432/aegis}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONSTRAINTS_FILE="${SCRIPT_DIR}/neo4j-constraints.cypher"
MIGRATIONS_DIR="${SCRIPT_DIR}/../migrations"

log() { printf '[aegis-init] %s\n' "$*"; }

# --- Generic TCP wait-for ----------------------------------------------------
wait_for_tcp() {
    local host="$1" port="$2" name="$3" attempts="${4:-60}"
    log "Waiting for ${name} at ${host}:${port} ..."
    for ((i = 1; i <= attempts; i++)); do
        if nc -z "$host" "$port" >/dev/null 2>&1; then
            log "${name} is accepting connections."
            return 0
        fi
        sleep 2
    done
    log "ERROR: ${name} did not become ready at ${host}:${port} after ${attempts} attempts."
    return 1
}

# --- HTTP wait-for (Ollama) --------------------------------------------------
wait_for_ollama() {
    log "Waiting for Ollama at ${OLLAMA_HOST} ..."
    for ((i = 1; i <= 60; i++)); do
        if curl -fsS "${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
            log "Ollama is up."
            return 0
        fi
        sleep 2
    done
    log "ERROR: Ollama did not become ready at ${OLLAMA_HOST}."
    return 1
}

# --- 1+2. Pull configured open-weight models (local serving, no paid APIs) ---
pull_model() {
    local model="$1"
    [[ -z "$model" ]] && return 0
    log "Pulling model: ${model}"
    # Use Ollama's HTTP API so we don't need the ollama CLI inside this image.
    curl -fsS "${OLLAMA_HOST}/api/pull" \
        -H 'Content-Type: application/json' \
        -d "{\"name\": \"${model}\", \"stream\": false}" >/dev/null
    log "Pulled model: ${model}"
}

# --- 3. Neo4j constraints ----------------------------------------------------
apply_neo4j_constraints() {
    log "Applying Neo4j constraints from ${CONSTRAINTS_FILE} ..."
    if command -v cypher-shell >/dev/null 2>&1; then
        # Preferred when cypher-shell is available on PATH.
        cypher-shell -a "bolt://${NEO4J_HOST}:${NEO4J_BOLT_PORT}" \
            -u "${NEO4J_USER}" -p "${NEO4J_PASSWORD}" \
            --file "${CONSTRAINTS_FILE}"
    else
        # The slim app image has no cypher-shell, so apply constraints over the
        # Neo4j HTTP transaction endpoint instead.
        apply_neo4j_constraints_http
    fi
    log "Neo4j constraints applied."
}

apply_neo4j_constraints_http() {
    local http_endpoint="http://${NEO4J_HOST}:7474/db/neo4j/tx/commit"
    # Strip comments/blank lines, split on ';', POST each statement.
    local stmt
    while IFS= read -r stmt; do
        [[ -z "${stmt// }" ]] && continue
        curl -fsS "${http_endpoint}" \
            -H 'Content-Type: application/json' \
            -u "${NEO4J_USER}:${NEO4J_PASSWORD}" \
            -d "{\"statements\":[{\"statement\":\"${stmt}\"}]}" >/dev/null
    done < <(grep -v '^[[:space:]]*//' "${CONSTRAINTS_FILE}" | tr '\n' ' ' | tr ';' '\n')
}

# --- 4. PostgreSQL migrations ------------------------------------------------
run_postgres_migrations() {
    log "Running PostgreSQL migrations from ${MIGRATIONS_DIR} ..."
    local file
    for file in "${MIGRATIONS_DIR}"/*.sql; do
        [[ -e "$file" ]] || continue
        log "  applying $(basename "$file")"
        psql "${POSTGRES_DSN}" -v ON_ERROR_STOP=1 -f "$file"
    done
    log "PostgreSQL migrations complete."
}

# --- Orchestration -----------------------------------------------------------
main() {
    log "Starting RDTII-AEGIS init bootstrap."

    wait_for_ollama
    wait_for_tcp "${NEO4J_HOST}" "${NEO4J_BOLT_PORT}" "Neo4j"
    # Parse host/port out of the DSN for the wait-for (best-effort).
    local pg_host pg_port
    pg_host="$(printf '%s' "${POSTGRES_DSN}" | sed -E 's#.*@([^:/]+).*#\1#')"
    pg_port="$(printf '%s' "${POSTGRES_DSN}" | sed -E 's#.*@[^:/]+:([0-9]+).*#\1#')"
    wait_for_tcp "${pg_host:-postgres}" "${pg_port:-5432}" "PostgreSQL"

    pull_model "${AEGIS_CLASSIFIER_MODEL}"
    pull_model "${AEGIS_REASONER_MODEL}"
    pull_model "${AEGIS_EMBEDDING_MODEL}"

    apply_neo4j_constraints
    run_postgres_migrations

    log "Init bootstrap finished successfully. Topology is ready."
}

main "$@"
