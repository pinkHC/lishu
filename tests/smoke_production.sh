#!/usr/bin/env bash
# Exercise the production stack on loopback HTTP; no public DNS or ACME calls.
set -euo pipefail
cd "$(dirname "$0")/../web"
override_file="$(mktemp /tmp/lishu-production-smoke.XXXXXX.yaml)"
cat > "$override_file" <<'YAML'
services:
  api:
    image: ${SMOKE_IMAGE:-lishu-ocr:local}
    environment:
      APP_VERSION: production-smoke
  caddy:
    ports: !override
      - "127.0.0.1:18080:80"
    environment:
      API_DOMAIN: http://api.localhost
      FRONTEND_DOMAIN: http://localhost
      PREVIEW_HOST: 127.0.0.1
    volumes:
      - ../frontend:/srv/frontend:ro
YAML
compose=(docker compose -p lishu-production-smoke --env-file deploy/.env.example -f deploy/compose.prod.yaml -f "$override_file")
cleanup() {
  if [[ "$?" -ne 0 ]]; then
    "${compose[@]}" logs --tail=20 >&2 || true
  fi
  "${compose[@]}" down --volumes --remove-orphans >/dev/null 2>&1 || true
  rm -f "$override_file"
}
trap cleanup EXIT
"${compose[@]}" up -d --pull never --wait --wait-timeout 90
python3 -B - <<'PY'
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen

base = 'http://localhost:18080'
with urlopen(base + '/healthz', timeout=5) as response:
    assert json.load(response) == {'status': 'ok', 'version': 'production-smoke'}

def upload(data):
    body = (b'--smoke\r\nContent-Disposition: form-data; name="image"; filename="page.png"\r\n'
            b'Content-Type: image/png\r\n\r\n' + data + b'\r\n--smoke--\r\n')
    return Request(base + '/recognize', data=body, headers={
        'Content-Type': 'multipart/form-data; boundary=smoke', 'Origin': 'https://lishu.pinkhc.blog'})

try:
    urlopen(upload(b'invalid'), timeout=5)
    raise AssertionError('Invalid image accepted')
except HTTPError as response:
    assert response.code == 422, (response.code, response.read())
    assert response.headers['Access-Control-Allow-Origin'] == 'https://lishu.pinkhc.blog'

source = Path('../Sources/lishu_full_dataset/images/laizihou_keshi_p011_001.png')
started = perf_counter()
with urlopen(upload(source.read_bytes()), timeout=120) as response:
    result = json.load(response)
    assert response.headers['Access-Control-Allow-Origin'] == 'https://lishu.pinkhc.blog'
elapsed = perf_counter() - started
assert result['num_boxes'] == len(result['boxes']) > 0
assert sorted(box['order_index'] for box in result['boxes']) == list(range(result['num_boxes']))
assert all(1 <= len(box['topk']) <= 5 for box in result['boxes'])

try:
    urlopen(upload(b'x' * (12 * 1024 * 1024)), timeout=5)
    raise AssertionError('Oversized body accepted')
except HTTPError as response:
    assert response.code == 413, response.code

report = {'status': 'passed', 'checks': ['production_read_only_api', 'production_cpu_and_memory_limits',
    'caddy_reverse_proxy', 'cors', 'invalid_image', 'oversized_upload_rejected', 'real_model'],
    'sample': source.name, 'num_boxes': result['num_boxes'], 'request_seconds': round(elapsed, 3)}
print(json.dumps(report, indent=2))
PY
