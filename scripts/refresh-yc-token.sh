#!/usr/bin/env bash
# Перевыпускает IAM-токен Yandex Cloud, кладёт его в ~/my_token и обновляет .env бэкенда.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_file="${repo_root}/apps/service/backend/.env"
token_file="${HOME}/my_token"

token="$(yc iam create-token)"

umask 077
printf '%s' "${token}" > "${token_file}"
chmod 600 "${token_file}"

python3 - "${env_file}" "${token}" <<'PY'
import pathlib
import sys

env_path = pathlib.Path(sys.argv[1])
line = f"CASE02_YDB_TOKEN={sys.argv[2]}"

lines = env_path.read_text().splitlines() if env_path.exists() else []
for index, current in enumerate(lines):
    if current.startswith("CASE02_YDB_TOKEN="):
        lines[index] = line
        break
else:
    lines.append(line)

env_path.write_text("\n".join(lines) + "\n")
PY

echo "IAM-токен обновлён: ${token_file} и ${env_file}"
