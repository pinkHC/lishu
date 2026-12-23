# Lishu OCR

CPU inference with YOLO26s character detection, ResNet18 classification, a static web UI, and production deployment configuration.

## Run locally

```bash
docker compose up --build -d --wait
```

- Web: http://localhost:8080
- API readiness: http://localhost:8000/healthz
- API reference: http://localhost:8000/docs

```bash
curl --fail http://localhost:8000/recognize -F "image=@page.png"
docker compose logs --tail=100 api
docker compose down
```

Uploads are limited to 10 MiB and 20 million pixels. A single inference runs at a time; competing requests receive HTTP 503. The web UI automatically uses the local API on localhost and the production API on the public site. Both local ports bind to loopback only.

“Try an example” loads `frontend/assets/example.png` and its precomputed `example.json` without calling the recognition API. The unmodified image comes from `Sources/lishu_full_dataset/images/caoquan_bei_p227_017.png`; the JSON is the unedited output of the `20261018-release1` model (27 boxes). The page labels it “Example result”; Recognize can run the sample through the API again. Regenerate the JSON when updating the model or sample.

## Validation

```bash
docker compose run --rm --no-deps -v "$PWD/tests:/app/tests:ro" api python -m unittest discover -s tests -v
node --check frontend/app.js
bash tests/smoke_production.sh
```

The HTTP tests use a lightweight engine. The production smoke test uses real weights, a separate temporary Compose project, and loopback port 18080; it cleans up its containers and volumes. Tests print results to the terminal without saving reports or screenshots. See `tests/browser_smoke.cjs` for the optional Playwright command.

## Deploy

```bash
bash scripts/package_release.sh 20261018-release1
```

The release contains a frontend ZIP, offline Docker images, versioned server configuration (including the frontend), and checksums. Production runs the frontend and API together behind Caddy on the same server. See [the deployment guide](deploy/README.md) for server, DNS, verification, and rollback steps.

The background photograph is [Rubbing of Stele for Shi Chen](https://www.metmuseum.org/art/collection/search/36445), The Metropolitan Museum of Art, object 1992.166.2a–ff (Public Domain). `frontend/assets/shichen-bei.jpg` is the museum's unmodified web image, DP363587; the faded appearance is applied with CSS.
