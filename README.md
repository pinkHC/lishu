# Lishu OCR service

Build and start the CPU service:

```bash
docker compose up --build
```

Upload an image:

```bash
curl -X POST http://localhost:8000/recognize \
  -F "image=@page.png"
```
