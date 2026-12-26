# Source and scope

This source portfolio contains selected code from two project archives preserved in November 2026: the Big Data source archive (27 November) and the computer-vision web source snapshot (17 November). It also includes the separate detection evaluation script preserved on 19 November. The web snapshot predates later deployment and access-control updates.

The original computation and evaluation logic is retained. Packaging changes:
- machine-specific username and storage-device identifier replaced with generic language and configuration environment variables in the Big Data source;
- production storage path replaced with a generic example path;
- offline video CLI model/video paths made explicit required arguments;
- benchmark root replaced with a configurable generic path.

The portfolio intentionally excludes web routes/templates, authentication code, all service/tunnel and disk setup scripts, local configuration, logs, private paths and identifiers, uploads, database files, data/model binaries, secret files and full research/academic reports. Existing project accounts and production infrastructure were not used or modified.

The evaluation script retains its historical pinned dependencies; it is not self-contained because its private reference-preparation environment, local models and data were not packaged. The Big Data modules retain their original environment and mount guards, chronology and output conventions; they are source evidence rather than a portable one-command reproduction.

Results are drawn from the author's documented November 2026 runs. The curated files were syntax-checked (Python AST), but model inference, Spark jobs and the original full benchmark were not rerun during portfolio preparation. Missing dependencies and input artifacts preclude a new end-to-end validation here.
