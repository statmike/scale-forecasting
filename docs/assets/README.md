# `docs/assets/` — Static Documentation & Social Preview Assets

This directory holds static visual assets used by the MkDocs documentation site, the PyPI package description, and GitHub link previews. Run `make social-card` after editing the hero Mermaid diagram in `README.md` or `social_card.html` to keep all downstream renders and SHA-256 digests synchronized.

```mermaid
flowchart TD
    MD["1. README.md<br/>(Hero Mermaid diagram)"] -->|"make social-card<br/>(auto-sync + headless Chrome)"| HTML["2. social_card.html<br/>(1280x640 HTML + Mermaid)"]
    HTML --> PNG["3. social_card.png<br/>(1280x640 PNG + SHA-256 stamp)"]
    PNG --> OG["4a. MkDocs / GitHub<br/>OpenGraph preview card"]
    PNG --> PYPI["4b. PyPI long description<br/>(hatch-fancy-pypi-readme)"]
```

## Directory Map

The table below lists each file in this directory and how it participates in the social-card build pipeline:

| File | Responsibility |
| :--- | :--- |
| [`README.md`](./README.md) | Directory map and regeneration workflow for static visual assets. |
| [`social_card.html`](./social_card.html) | Self-contained 1280×640 HTML and Mermaid source for the social preview card using the platform's four-class palette (`data`, `config`, `route`, `compute`), auto-synced from `README.md` via `make social-card`. |
| [`social_card.png`](./social_card.png) | Rendered 1280×640 PNG for PyPI (`hatch-fancy-pypi-readme`), GitHub previews, and OpenGraph metadata. Regenerate via `make social-card`; verified by `test_docs_integrity.py` via its embedded `sf-source-sha256` PNG `tEXt` chunk. |
