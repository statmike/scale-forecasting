# Developer entry points. The whole stack is aligned on uv: uv.lock + .python-version are the single
# source of truth for the interpreter and every dependency version, from local dev through CI, the
# runtime container, the Dataproc-cluster packed-venv, and the Colab notebooks. docker/requirements.txt
# is a DERIVED, human-readable export of the lock (kept in git so the container build and the
# content-addressed archive hash have a stable file to read) — regenerate it with `make lock`, never
# by hand.

# The exact export that produces docker/requirements.txt. Must stay identical here, in the file's
# header comment, and in the CI drift check (.github/workflows/ci.yml) — that three-way match is what
# guarantees the committed file always equals the lock.
export PATH := $(HOME)/.local/bin:$(HOME)/.cargo/bin:$(PATH)
export UV_NO_CONFIG := 1
EXPORT_ARGS := --frozen --no-emit-project --no-dev --no-hashes --extra gcp --extra models --extra ray --format requirements-txt

.PHONY: lock lock-check sync test typecheck ci-offline hooks docs social-card agent-surfaces bump image composer-sync

## lock: re-resolve uv.lock from pyproject.toml and regenerate docker/requirements.txt from it.
## Run this after editing dependencies in pyproject.toml, then commit both files.
lock:
	uv lock
	uv export $(EXPORT_ARGS) -o docker/requirements.txt
	@echo "uv.lock + docker/requirements.txt regenerated — commit both."

## lock-check: fail if the lock is stale vs pyproject, or if requirements.txt drifted from the lock.
## This is the drift guard CI runs; run it locally before committing a dependency change.
##
## It regenerates docker/requirements.txt IN PLACE and diffs with git, which is byte-for-byte what
## the CI job does. That is deliberate. The previous version exported to a `.check` sidecar and
## diffed the two files, and it could never pass: uv writes the invoking command — including
## `-o <path>` — into the file's own header comment, so the sidecar always differed from the real
## file on line 2 and every local run reported "stale". A guard that fails unconditionally is worse
## than no guard, because it trains you to ignore it; a real drift (`threadpoolctl` becoming a
## direct dependency) then sat in CI red for days behind the noise.
##
## So there is now exactly one mechanism, not two that have to agree. A failure here leaves the
## regenerated file in your tree — the fix is to commit it, not to re-run `make lock`.
##
## The diff is against HEAD, not the index: `git diff <path>` compares to the index, so `git add`-ing
## a stale export would slip past the guard locally. In CI the index equals HEAD, so this is the same
## comparison the workflow makes — which is the point.
lock-check:
	uv lock --check
	uv export $(EXPORT_ARGS) -o docker/requirements.txt
	@git diff --exit-code HEAD -- docker/requirements.txt \
		&& echo "docker/requirements.txt is in sync with uv.lock" \
		|| { echo "ERROR: docker/requirements.txt was stale; it has been regenerated above — commit it."; \
		     exit 1; }

## sync: install the full dev environment (all extras + dev group) from the lock.
sync:
	uv sync --frozen --all-extras

## typecheck: mypy over the package (src only — tests stay dynamically typed on purpose).
## The package ships py.typed, so every public signature is a promise to downstream checkers; this
## is the gate that keeps it true, and zero errors is the bar. Warm runs take seconds (.mypy_cache);
## the first run on a clone is about a minute.
typecheck:
	uv run mypy src/scale_forecasting

## test: the offline test gate (no GCP / Spark / Ray required) — the CI `offline` job, step for step.
## `format --check` is a gate, not a suggestion: layout is machine-decided so review reads diffs of
## meaning. Run `make format` to fix. The pytest step also measures line coverage of the package and
## fails under the floor in pyproject's [tool.coverage.report] (a ratchet: it only moves up).
OFFLINE_PYTEST := pytest -m "not gcp and not spark and not ray" -q --cov --cov-report=term-missing
test:
	uv run ruff format --check src tests
	uv run ruff check src tests
	uv run mypy src/scale_forecasting
	uv run $(OFFLINE_PYTEST)

## ci-offline: the offline gate in a venv built EXACTLY as CI builds it, not in your working venv.
##
## Your .venv is a superset of CI's: `make docs` adds the docs group, an ad-hoc `uv pip install`
## adds whatever you were debugging, and none of that is in `uv sync --frozen --all-extras`. A test
## that imports one of those packages passes at your desk and fails on the runner — which is how
## `main` sat red for two merges in October 2026 (test_docs_integrity importing pymdownx). This
## target syncs a second environment (.venv-ci, gitignored, hard-linked from the uv cache so it is
## cheap after the first run) with the CI job's exact command and runs the CI job's exact gate in
## it. Run it before merging anything that touches dependencies or test imports.
ci-offline:
	UV_PROJECT_ENVIRONMENT=.venv-ci uv sync --frozen --all-extras
	UV_PROJECT_ENVIRONMENT=.venv-ci uv run --frozen ruff format --check src tests
	UV_PROJECT_ENVIRONMENT=.venv-ci uv run --frozen ruff check src tests
	UV_PROJECT_ENVIRONMENT=.venv-ci uv run --frozen mypy src/scale_forecasting
	UV_PROJECT_ENVIRONMENT=.venv-ci uv run --frozen $(OFFLINE_PYTEST)

## hooks: enable the tracked git hooks in .githooks (one-time, per clone).
##
## Installs two hooks. pre-commit runs the fast consistency tripwires (AGENTS.md Gate 1 — the
## validation ledger, the config-coverage map, docs integrity, API-docs coverage, smoke-config
## validity, and test-dependency declaration) in a few seconds; they compare prose and declarations
## against code, so an edit made after a green `make test` can turn them red with no code change.
## pre-push runs the deterministic half of CI — ruff, mypy, `uv lock --check`, and the
## requirements-export drift check — so a push cannot carry what CI's first minute would reject.
## Neither runs the six-minute suite; that stays `make test` / `make ci-offline`.
hooks:
	git config core.hooksPath .githooks
	@echo "git hooks enabled (.githooks): pre-commit + pre-push. Bypass once with: git commit --no-verify / git push --no-verify"

## format: apply the canonical layout in place (the fix for a `make test` format failure).
format:
	uv run ruff format src tests

## docs: build the documentation site (strict — fails on any broken nav/link/xref).
docs:
	uv run --group docs mkdocs build --strict

## social-card: sync hero Mermaid from README.md into docs/overview.md + docs/visual_architecture.md + docs/assets/social_card.html, render docs/assets/social_card.png (1280x640), and stamp source SHA-256.
social-card:
	uv run python -c 'import pathlib, re; r = pathlib.Path("README.md").read_text("utf-8"); m = re.search(r"```mermaid\n(.*?)```", r, re.S).group(1).strip(); [p.write_text(re.sub(r"```mermaid\n.*?```", lambda _: f"```mermaid\n{m}\n```", p.read_text("utf-8"), count=1, flags=re.S), "utf-8") for p in (pathlib.Path("docs/overview.md"), pathlib.Path("docs/visual_architecture.md"))]; h = pathlib.Path("docs/assets/social_card.html"); h.write_text(re.sub(r"<pre class=\"mermaid\">\n.*?\n  </pre>", lambda _: f"<pre class=\"mermaid\">\n{m}\n  </pre>", h.read_text("utf-8"), count=1, flags=re.S), "utf-8")'
	google-chrome --headless=new --disable-gpu --hide-scrollbars --window-size=1280,640 --virtual-time-budget=8000 --screenshot=docs/assets/social_card.png "file://$(CURDIR)/docs/assets/social_card.html"
	uv run python -c 'import hashlib, pathlib, re, struct, zlib; m = re.search(r"```mermaid\n(.*?)```", pathlib.Path("README.md").read_text("utf-8"), re.S).group(1).strip(); h = pathlib.Path("docs/assets/social_card.html").read_text("utf-8"); digest = hashlib.sha256((m + "\n" + h).encode("utf-8")).hexdigest(); p = pathlib.Path("docs/assets/social_card.png"); raw = p.read_bytes(); payload = b"sf-source-sha256\x00" + digest.encode("ascii"); chunk = struct.pack(">I", len(payload)) + b"tEXt" + payload + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF); iend = raw.rfind(b"\x00\x00\x00\x00IEND"); p.write_bytes(raw[:iend] + chunk + raw[iend:])'

## agent-surfaces: regenerate JSON Schema, llms.txt, llms-full.txt, and skills/scale-forecasting/references/*.md from code.
agent-surfaces:
	uv run python -m scale_forecasting.agent_surfaces --write

## bump: atomically bump package version across all version-locked files, lockfile, editable .venv, and agent surfaces (usage: make bump VERSION=1.2.1).
bump:
	@test -n "$(VERSION)" || { echo "Usage: make bump VERSION=X.Y.Z" >&2; exit 1; }
	uv run python -m scale_forecasting.agent_surfaces --bump-version "$(VERSION)"
	$(MAKE) lock
	uv pip install --python .venv/bin/python --no-deps -e .

## image: build & push runtime container (:latest + :vX.Y.Z) and upload packed worker venv to GCS via Cloud Build.
IMAGE_PROJECT ?= $(SF_PROJECT_ID)
IMAGE_REGION  ?= $(or $(SF_REGION),us-central1)
IMAGE_BUCKET  ?= $(or $(SF_CODE_BUCKET),$(IMAGE_PROJECT)-code)
image:
	@test -n "$(IMAGE_PROJECT)" || { echo "ERROR: set SF_PROJECT_ID or IMAGE_PROJECT=<your-gcp-project-id>" >&2; exit 1; }
	@VENV_HASH=$$(md5sum docker/requirements.txt | awk '{print $$1}'); \
	PKG_VER=$$(uv run python -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])'); \
	echo "Building runtime image :latest + :v$$PKG_VER (venv hash: $$VENV_HASH) in $(IMAGE_PROJECT)..."; \
	gcloud builds submit \
		--project "$(IMAGE_PROJECT)" \
		--config docker/cloudbuild.yaml \
		--substitutions="_REGION=$(IMAGE_REGION),_REPO=scale-forecasting,_IMAGE=spark-runtime,_TAG=latest,_VERSION_TAG=v$$PKG_VER,_CODE_BUCKET=$(IMAGE_BUCKET),_VENV_HASH=$$VENV_HASH" \
		.

## composer-sync: deliver THIS working tree's src/ to the Composer workers (the code-delivery step).
## GitHub is only the origin — you pull/fork/modify locally, and this ships your src/ to the env so a
## worker imports the driver AND re-zips that same src/ to the jobs (custom models flow through, no
## image rebuild). Nothing at runtime pulls from GitHub. Run after `terraform apply
## -var create_composer=true`. Mirrors the package subtree (safe: won't touch unrelated plugins).
composer-sync:
	@prefix=$$(cd terraform/main && terraform output -raw composer_plugins_prefix 2>/dev/null); \
	 test -n "$$prefix" || { echo "ERROR: Composer not enabled — apply with create_composer=true first."; exit 1; }; \
	 echo "Delivering src/ -> $$prefix"; \
	 gsutil -m rsync -r -d src/scale_forecasting "$$prefix/scale_forecasting"; \
	 gsutil -m cp src/spark_main.py "$$prefix/spark_main.py"; \
	 gsutil -m cp docker/requirements.txt "$$prefix/docker/requirements.txt"; \
	 echo "src/ + docker/requirements.txt delivered. Workers can now import the driver and ship this code to jobs."
