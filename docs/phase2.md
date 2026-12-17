# Phase 2 — Data ingestion

Supported formats: CSV, XLSX, XLS, text-based PDF. Scanned PDFs require OCR and are not supported yet.

## API
- `POST /api/v1/uploads` — multipart field `file`
- `GET /api/v1/uploads` — list files
- `GET /api/v1/uploads/{file_id}` — metadata
- `GET /api/v1/uploads/{file_id}/text` — extracted text/schema representation
- `DELETE /api/v1/uploads/{file_id}` — delete upload

Each upload is stored under `data/uploads/{uuid}/` with the original file, `metadata.json`, and `extracted.txt`.

Default upload limit is 20 MB. The system validates extensions and basic file signatures. Uploaded files remain untrusted; production needs authentication, malware scanning, quotas and stronger isolation.
