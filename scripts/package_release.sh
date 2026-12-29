#!/usr/bin/env bash
# Run after local validation. Produces an offline server bundle and frontend ZIP.
set -euo pipefail
cd "$(dirname "$0")/../web"
release_version="${1:-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)}"
if [[ ! "$release_version" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$ ]]; then
  echo "Invalid Docker tag: $release_version" >&2
  exit 1
fi
release_dir="dist/$release_version"
if [[ -e "$release_dir" ]]; then
  echo "Release already exists: $release_dir; choose a new version" >&2
  exit 1
fi
docker compose build api
docker tag lishu-ocr:local "lishu-ocr:$release_version"
staging_dir="$(mktemp -d /tmp/lishu-release.XXXXXX)"
trap 'rm -rf -- "$staging_dir"' EXIT
mkdir -p "$release_dir"
docker image inspect caddy:2-alpine >/dev/null 2>&1 || docker pull caddy:2-alpine
docker tag caddy:2-alpine "lishu-caddy:$release_version"
docker image save "lishu-ocr:$release_version" "lishu-caddy:$release_version" | gzip -1 > "$release_dir/images.tar.gz"
cp deploy/compose.prod.yaml deploy/Caddyfile deploy/README.md "$staging_dir/"
mkdir "$staging_dir/frontend"
cp frontend/index.html frontend/app.js frontend/styles.css frontend/_headers "$staging_dir/frontend/"
cp -R frontend/assets "$staging_dir/frontend/"
python3 -B - "$release_version" "$release_dir" "$staging_dir" <<'PY'
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

version, output, staging = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
env = Path('deploy/.env.example').read_text()
env = env.replace('LISHU_IMAGE=lishu-ocr:20261018', f'LISHU_IMAGE=lishu-ocr:{version}')
env = env.replace('APP_VERSION=20261018', f'APP_VERSION={version}')
env = env.replace('CADDY_IMAGE=caddy:2-alpine', f'CADDY_IMAGE=lishu-caddy:{version}')
(staging / '.env.example').write_text(env)
image_id = subprocess.check_output(['docker', 'image', 'inspect', f'lishu-ocr:{version}', '--format', '{{.Id}}']).decode().strip()
revision = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
dirty = bool(subprocess.check_output(['git', 'status', '--porcelain']))
(staging / 'RELEASE.txt').write_text(f'version={version}\nimage={image_id}\nsource_base_commit={revision}\nsource_has_local_changes={dirty}\nplatform=linux/amd64\n')
with tarfile.open(output / 'server-config.tar.gz', 'w:gz') as archive:
    archive.add(staging, arcname='lishu-deploy')
with zipfile.ZipFile(output / 'frontend.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in ['index.html', 'styles.css', 'app.js', '_headers']:
        archive.write(Path('frontend') / name, arcname=name)
    for asset in sorted(Path('frontend/assets').rglob('*')):
        if asset.is_file():
            archive.write(asset, arcname=asset.relative_to('frontend'))
names = ['images.tar.gz', 'server-config.tar.gz', 'frontend.zip']
with (output / 'SHA256SUMS').open('w') as checksums:
    for name in names:
        digest = hashlib.file_digest((output / name).open('rb'), 'sha256').hexdigest()
        checksums.write(f'{digest}  {name}\n')
print(f'Release ready: {output}')
PY
