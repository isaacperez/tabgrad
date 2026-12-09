#!/usr/bin/env python3
"""Validate repository policies and foundational files."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, TypeGuard
from urllib.parse import unquote

try:
    import yaml
except ImportError:  # Reported as a repository-check failure in check_yaml_syntax.
    yaml = None


if yaml is not None:

    class _RepositoryYamlLoader(yaml.SafeLoader):
        """Load repository YAML with YAML 1.2 boolean spelling."""

    _RepositoryYamlLoader.yaml_implicit_resolvers = {
        key: list(resolvers)
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    for (
        first_character,
        resolvers,
    ) in _RepositoryYamlLoader.yaml_implicit_resolvers.items():
        _RepositoryYamlLoader.yaml_implicit_resolvers[first_character] = [
            (tag, pattern)
            for tag, pattern in resolvers
            if tag != "tag:yaml.org,2002:bool"
        ]
    boolean_pattern = re.compile(r"^(?:true|false)$", re.IGNORECASE)
    for first_character in "tTfF":
        _RepositoryYamlLoader.yaml_implicit_resolvers.setdefault(
            first_character, []
        ).append(("tag:yaml.org,2002:bool", boolean_pattern))
    RepositoryYamlLoader = _RepositoryYamlLoader
else:
    RepositoryYamlLoader = None


EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "node_modules",
    "playwright-report",
    "target",
    "test-results",
}
WEBSITE_GENERATED_DIRECTORIES = {
    Path("website/.astro"),
    Path("website/.generated"),
    Path("website/src/content/docs"),
    *(
        Path("website/public") / name
        for name in (
            "brand",
            "diagrams",
            "examples",
            "licenses",
            "playground",
            "vendor",
        )
    ),
}
TEXT_SUFFIXES = {
    ".css",
    ".html",
    ".js",
    ".json",
    ".lock",
    ".md",
    ".mjs",
    ".py",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".wgsl",
    ".yaml",
    ".yml",
}
TEXT_NAMES = {
    ".node-version",
    ".editorconfig",
    ".gitattributes",
    ".gitignore",
    "LICENSE",
}
ARCHITECTURE_DOCUMENTS = {
    "docs/architecture/broadcasting.md",
    "docs/architecture/float32-matrix-product.md",
    "docs/architecture/README.md",
    "docs/architecture/autograd-and-training.md",
    "docs/architecture/backend-execution.md",
    "docs/architecture/bounded-lazy-execution.md",
    "docs/architecture/browser-distribution.md",
    "docs/architecture/central-decision.md",
    "docs/architecture/static-website.md",
    "docs/architecture/computation-inspection.md",
    "docs/architecture/cpu-gradient-state.md",
    "docs/architecture/cpu-intermediate-reuse.md",
    "docs/architecture/cpu-sgd.md",
    "docs/architecture/cpu-tensor-updates.md",
    "docs/architecture/execution-lifecycle.md",
    "docs/architecture/frontends-runtime-backends.md",
    "docs/architecture/functional-gradient-identity.md",
    "docs/architecture/glossary.md",
    "docs/architecture/internal-representations.md",
    "docs/architecture/memory-and-performance.md",
    "docs/architecture/model-integration.md",
    "docs/architecture/operation-admission.md",
    "docs/architecture/python-integration.md",
    "docs/architecture/python-observation.md",
    "docs/architecture/reusable-programs.md",
    "docs/architecture/semantic-state.md",
    "docs/architecture/sum-gradient-aliases.md",
    "docs/architecture/typed-tensors.md",
    "docs/architecture/webassembly-cpu-backend.md",
    "docs/architecture/webgpu-dispatch.md",
    "docs/architecture/webgpu-float32-addition.md",
    "docs/architecture/webgpu-float32-sum.md",
    "docs/architecture/webgpu-sgd.md",
    "docs/architecture/webgpu-integration.md",
}
TIMELESS_DOCUMENTS = ARCHITECTURE_DOCUMENTS | {
    "AGENTS.md",
    "CONTRIBUTING.md",
    "README.md",
    "SECURITY.md",
    "docs/README.md",
    "docs/agent-workflow.md",
    "docs/compatibility.md",
    "docs/components/README.md",
    "docs/components/python-script-binding.md",
    "docs/components/python-package-installation.md",
    "docs/continuous-integration.md",
    "docs/concepts/README.md",
    "docs/concepts/python-in-the-browser.md",
    "docs/dependencies.md",
    "docs/development.md",
    "docs/documentation.md",
    "docs/flows/README.md",
    "docs/flows/managed-python-session.md",
    "docs/generated-files.md",
    "docs/implementation-workflow.md",
    "docs/javascript-api.md",
    "docs/performance.md",
    "docs/project-management.md",
    "docs/quality.md",
    "docs/reference/README.md",
    "docs/reference/browser-package.md",
    "docs/releases.md",
    "docs/repository-structure.md",
    "docs/agent-instruction-review.md",
    "docs/version-control.md",
}
REQUIRED_FILES = TIMELESS_DOCUMENTS | {
    ".node-version",
    ".editorconfig",
    ".gitattributes",
    ".github/pull_request_template.md",
    ".github/workflows/repository-checks.yml",
    ".gitignore",
    "CHANGELOG.md",
    "Cargo.lock",
    "Cargo.toml",
    "crates/tabgrad-wasm-kernels/Cargo.toml",
    "crates/tabgrad-wasm-kernels/src/lib.rs",
    "js-tests/browser/runtime/runtime.html",
    "js-tests/browser/python/python-lifecycle.html",
    "js-tests/browser/measurements/cpu/measure.html",
    "js-tests/unit/runtime/runtime.test.mjs",
    "js-tests/unit/runtime/public-types.test.mjs",
    "js-tests/unit/cpu/raw-abi.test.mjs",
    "js-tests/unit/python/python-binding.test.mjs",
    "js-tests/unit/tooling/validation-scope.test.mjs",
    "package-lock.json",
    "package.json",
    "pyrightconfig.json",
    "scripts/check-python.mjs",
    "requirements-dev.lock",
    "ruff.toml",
    "rust-toolchain.toml",
    "scripts/build-wasm.mjs",
    "scripts/build-python.mjs",
    "scripts/prepare_pyodide_types.py",
    "python/bootstrap.py",
    "python/_tabgrad_runtime_bridge.pyi",
    "python/torch/__init__.py",
    "scripts/browser-harness.mjs",
    "scripts/check-rust.mjs",
    "scripts/clean.mjs",
    "scripts/check_repository.py",
    "scripts/run-browser-tests.mjs",
    "scripts/measure-runtime.mjs",
    "scripts/run_tests.py",
    "scripts/validation-scope.mjs",
    "scripts/write-wasm-manifest.mjs",
    "src/backends/cpu/cpu-backend.ts",
    "src/shared/errors.ts",
    "src/execution/executable-program.ts",
    "src/index.ts",
    "src/python.ts",
    "src/runtime/runtime.ts",
    "src/testing.ts",
    "tests/test_repository_checks.py",
    "tsconfig.json",
}
REQUIRED_EDITORCONFIG_SETTINGS = {
    "": {
        "root": "true",
    },
    "*": {
        "charset": "utf-8",
        "end_of_line": "lf",
        "insert_final_newline": "true",
        "trim_trailing_whitespace": "true",
    },
    "*.py": {
        "indent_size": "4",
    },
}
REQUIRED_GITATTRIBUTE_RULES = {
    "* text=auto eol=lf",
    "*.gif binary",
    "*.ico binary",
    "*.jpeg binary",
    "*.jpg binary",
    "*.png binary",
    "*.wasm binary",
    "*.woff binary",
    "*.woff2 binary",
}
REQUIRED_GITIGNORE_RULES = {
    "/.agents/skills",
    ".env",
    ".env.*",
    "!.env.example",
    ".ruff_cache/",
    ".venv/",
    "__pycache__/",
    "build/",
    "dist/",
    "node_modules/",
    "target/",
    "test-results/",
}
REQUIRED_PULL_REQUEST_HEADINGS = {"Result", "Validation", "Risks and follow-up"}
REQUIRED_PULL_REQUEST_TEXT = {"../CONTRIBUTING.md", "../docs/agent-workflow.md"}
EXPECTED_RUFF_CONFIGURATION = {
    "target-version": "py311",
    "line-length": 88,
    "lint": {"select": ["ANN", "B", "E4", "E7", "E9", "F", "I", "RUF", "UP"]},
    "format": {"line-ending": "lf"},
}
REQUIRED_ISSUE_FIELDS = {
    "problem",
    "expected-result",
    "completion-conditions",
    "dependencies-related-work",
}


class IssueFormRequirements(TypedDict):
    """Required classification and extra field identifiers for one issue form."""

    label: str
    fields: set[str]


ISSUE_FORM_REQUIREMENTS: dict[str, IssueFormRequirements] = {
    "bug.yml": {"label": "type: bug", "fields": {"environment", "reproduction"}},
    "feature.yml": {"label": "type: feature", "fields": {"behavior-contract"}},
    "research.yml": {"label": "type: research", "fields": {"method-evidence"}},
    "maintenance.yml": {
        "label": "type: maintenance",
        "fields": {"maintenance-evidence"},
    },
    "documentation.yml": {
        "label": "type: documentation",
        "fields": {"documentation-context"},
    },
}
REQUIRED_ISSUE_FORMS = set(ISSUE_FORM_REQUIREMENTS)
REQUIRED_SKILLS = {
    "tabgrad-architecture",
    "tabgrad-implement",
    "tabgrad-issue",
    "tabgrad-maintenance",
    "tabgrad-release",
    "tabgrad-merge",
    "tabgrad-pull-request",
    "tabgrad-research",
    "tabgrad-review",
    "tabgrad-start",
    "tabgrad-verify",
}
QUALITY_POLICY_CONSUMERS = {
    ".github/pull_request_template.md",
    "CONTRIBUTING.md",
}
INSTRUCTION_REVIEW_ROUTES = {
    "AGENTS.md": "docs/agent-instruction-review.md",
    "docs/README.md": "agent-instruction-review.md",
}
PROJECT_PROGRESS_PATTERNS = (
    re.compile(
        r"(?:^|\s)## current (?:support|workflow|register|implementation|project)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:runtime|backend|component|feature|capability|compatibility layer|integration)\b"
        r"[^.]{0,80}\bcurrently\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcurrently\b[^.]{0,80}"
        r"\b(?:runtime|backend|component|feature|capability|compatibility layer|integration)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:runtime|backend|component|feature|capability|compatibility layer|integration)\b"
        r"[^.]{0,80}\bnot yet\b[^.]{0,30}"
        r"\b(?:implemented|available|configured|built|supported|provided|present)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:runtime|backend|component|feature|capability|compatibility layer|integration)\b"
        r"[^.]{0,80}\b(?:has not been implemented|does not yet exist)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bno (?:runtime|backend|component|feature|capability|compatibility layer|integration)\b"
        r"[^.]{0,80}\bexists?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bonce (?:the )?(?:runtime|backends?|compatibility layer)\b[^.]{0,30}\bexist(?:s)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:runtime|backend|component|feature|capability|compatibility layer|integration)\b"
        r"[^.]{0,80}\b(?:will be (?:added|implemented|created|configured|introduced)|is planned)\b"
        r"[^.]{0,80}\b(?:(?:in|for) (?:a )?(?:later|future|subsequent) (?:phase|stage)|later|eventually)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bstrongest current hypothesis\b", re.IGNORECASE),
)
MARKDOWN_LINK = re.compile(r"\[[^\]]+\]\((<[^>]+>|[^)\s]+)")
FULL_COMMIT_ACTION = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
DIRECT_RUNNER_CONTEXT = re.compile(r"\$\{\{\s*runner\s*(?:\.|\[)")
PRODUCER_TRIAL_PATH = Path(".github/workflows/producer-trial.yml")
PUBLICATION_PATH = Path(".github/workflows/release-publication.yml")
HISTORY_PATH = Path(".github/workflows/release-history.yml")
EXPECTED_HISTORY_SHA256 = (
    "1233f7d445d7d5d2c6aac157c75c9e2cb1cb34a81b3aac6b4864ec057c1226cb"
)
EXPECTED_PUBLICATION_SHA256 = (
    "0232d25b8e792d296d0d7af7aca7a1a44bff251894c2726f8869b5298eac49f2"
)
PUBLICATION_PERMISSIONS = {"contents": "read", "actions": "read", "issues": "read"}
PUBLICATION_JOB_PERMISSIONS = {
    "website": {"contents": "read", "actions": "read"},
    **{
        name: {**PUBLICATION_PERMISSIONS, "contents": "write"}
        for name in ("admit", "gate", "observe", "complete")
    },
    "npm": {**PUBLICATION_PERMISSIONS, "id-token": "write"},
}
PUBLICATION_POST_JOB_PREREQUISITES = {
    "website": ("precheck", "complete"),
    "consume": ("precheck", "admit", "observe"),
    "complete": ("precheck", "admit", "observe", "consume"),
}
PUBLICATION_PRIVATE_INPUTS = (
    "TABGRAD_RELEASE_POLICY_JSON",
    "TABGRAD_RELEASE_POLICY_SHA256",
    "TABGRAD_RELEASE_QUALIFICATION_JSON",
)
PUBLICATION_PREPARATION_COMMANDS = {
    f'node scripts/prepare-release.mjs {role} "$RUNNER_TEMP/tabgrad-publication"'
    for role in ("select", "activate", "compose")
}
PUBLICATION_ROLE_COMMANDS = {
    f'node scripts/release-publication.mjs {role} "$RUNNER_TEMP/tabgrad-publication"'
    for role in (
        "precheck",
        "admit",
        "npm-prepare",
        "select-ready",
        "select-permission",
        "permit",
        "npm",
        "bootstrap-ready",
        "bootstrap",
        "observe",
        "consume",
        "complete",
    )
}
# Canonical parsed JSON, not YAML layout. Updating this requires complete review.
EXPECTED_PRODUCER_TRIAL_SHA256 = (
    "bfa4188d9d5c73bdf9a2d6e2c35761e778931439f30d3d04efa0014b770bf507"
)
TAG_REQUEST_PATH = Path(".github/workflows/tag-request.yml")
TAG_DELIVERY_PATH = Path(".github/workflows/tag-delivery.yml")
EXPECTED_TAG_REQUEST_SHA256 = (
    "403c32e15bac90f0af0023a1ca1155cc8f2bd737abcde075e772d4985ab49637"
)
EXPECTED_TAG_DELIVERY_SHA256 = (
    "ae1083b80821dc4946279e695a15a04362c5026890abe3c05631292cc39482b6"
)
TAG_COMMANDS = {
    "node scripts/tag-delivery.mjs request",
    'node scripts/tag-delivery.mjs select "$RUNNER_TEMP/tabgrad-tag-delivery"',
    'node scripts/tag-delivery.mjs dispatch "$RUNNER_TEMP/tabgrad-tag-delivery"',
    'test -n "$READINESS_SHA"',
    'test -n "$RELEASE_RUN"',
}
WEBSITE_PATH = Path(".github/workflows/website-checks.yml")
EXPECTED_WEBSITE_SHA256 = (
    "d73070c3f9f33693e80189a89b42843a83253e3316d2396d79f568ad00cd0c0c"
)
WEBSITE_COMMANDS = {
    'node scripts/release-website.mjs "$RUNNER_TEMP/tabgrad-site-completion/site-completion.json" "$RUNNER_TEMP/tabgrad-site-runtime"',
    'echo "TABGRAD_WEBSITE_RELEASE_INPUT=$RELEASE_INPUT" >> "$GITHUB_ENV"',
    "if test -d website/.generated/previous; then\n"
    "  node website/hosting/scripts/prepare.mjs website/dist "
    "website/.generated/delivery website/.generated/previous\n"
    "else\n"
    "  node website/hosting/scripts/prepare.mjs website/dist "
    "website/.generated/delivery\n"
    "fi\n",
    "node website/hosting/scripts/ci-context.mjs",
    "node website/hosting/scripts/predecessor.mjs website/dist "
    "website/.generated/previous",
    "node website/hosting/scripts/publisher.mjs website/.generated/delivery "
    "website/.generated/publication-receipt.json",
    "npm --prefix website run build",
    "npm --prefix website run check",
    "npm --prefix website run verify",
    "npm --prefix website run prepare:docs",
    "npm --prefix website run test:docs",
    "npm --prefix website test",
    "npm --prefix website/hosting run test:browser",
    "npm --prefix website/hosting test",
    "npm ci --prefix website --ignore-scripts --no-audit --no-fund",
    "npm ci --prefix website/hosting --ignore-scripts --no-audit --no-fund",
    "npm exec --prefix website -- puppeteer browsers install chrome",
    "npm install --global npm@11.1.0 --ignore-scripts --no-audit --no-fund",
    'test -f "$CHROME_DEVEL_SANDBOX"\n'
    'test -x "$CHROME_DEVEL_SANDBOX"\n'
    'test ! -L "$CHROME_DEVEL_SANDBOX"\n'
    'test "$(stat -c \'%u\' "$CHROME_DEVEL_SANDBOX")" = 0\n'
    'sudo chmod 4755 "$CHROME_DEVEL_SANDBOX"\n'
    'test -u "$CHROME_DEVEL_SANDBOX"\n',
}
APPROVED_WORKFLOW_PATHS = {
    Path(".github/workflows/repository-checks.yml"),
    PRODUCER_TRIAL_PATH,
    PUBLICATION_PATH,
    HISTORY_PATH,
    WEBSITE_PATH,
    TAG_REQUEST_PATH,
    TAG_DELIVERY_PATH,
}
CI_INSTALL_COMMAND = (
    "python -m venv .venv && .venv/bin/python -m pip install --only-binary=:all: --require-hashes "
    "-r requirements-dev.lock"
)
CI_FORMAT_COMMAND = ".venv/bin/python -m ruff format --check scripts tests python"
CI_LINT_COMMAND = ".venv/bin/python -m ruff check scripts tests python"
CI_VALIDATE_COMMAND = ".venv/bin/python scripts/check_repository.py"
CI_TEST_COMMAND = ".venv/bin/python scripts/run_tests.py"
CI_PYTHON_TYPES_COMMAND = "npm run check:python"
CI_DTYPE_CHECK_COMMAND = (
    "npm run build:javascript && node scripts/check-dtype-registrations.mjs"
)
CI_RUST_INSTALL_COMMAND = (
    "rustup toolchain install 1.98.1 --profile minimal --component rustfmt "
    "--component clippy --target wasm32-unknown-unknown"
)
CI_RUST_BUILD_INSTALL_COMMAND = (
    "rustup toolchain install 1.98.1 --profile minimal --target wasm32-unknown-unknown"
)
CI_NPM_INSTALL_COMMAND = "npm ci --ignore-scripts --no-audit --no-fund"
CI_NPM_TOOL_COMMAND = (
    "npm install --global npm@11.1.0 --ignore-scripts --no-audit --no-fund"
)
CI_RUNTIME_CHECK_COMMAND = "npm run check"
CI_NODE_TEST_COMMAND = "npm run test:node"
CI_BROWSER_TEST_COMMAND = "npm run test:browser:from-source"
CI_SCOPE_COMMAND = "node scripts/validation-scope.mjs"
CI_SCOPE_TEST_COMMAND = (
    "node --test --test-concurrency=2 js-tests/unit/tooling/validation-scope.test.mjs"
)
CI_RUNTIME_SCOPE_REPORT = "node scripts/validation-scope.mjs --report runtime"
CI_BROWSER_SCOPE_REPORT = "node scripts/validation-scope.mjs --report browser"
CI_RUNTIME_CONDITION = "needs.repository-consistency.outputs.runtime == 'true'"
CI_BROWSER_CONDITION = "needs.repository-consistency.outputs.browser == 'true'"
CI_PUBLICATION_PREPARE_COMMAND = (
    ".venv/bin/python scripts/prepare_publication_client.py "
    '"$RUNNER_TEMP/tabgrad-publication-client"'
)
CI_PUBLICATION_FIXTURE_COMMAND = (
    ".venv/bin/python scripts/prepare_publication_client.py --fixtures "
    '"$RUNNER_TEMP/tabgrad-publication-fixtures"'
)
CI_PUBLICATION_QUALIFY_COMMAND = (
    "node scripts/qualify-publication-client.mjs "
    '"$RUNNER_TEMP/tabgrad-publication-client" "$TABGRAD_CLIENT_SHA256" '
    '"$RUNNER_TEMP/tabgrad-publication-fixtures"'
)
REQUIRED_CI_COMMANDS = {
    CI_INSTALL_COMMAND,
    CI_FORMAT_COMMAND,
    CI_LINT_COMMAND,
    CI_VALIDATE_COMMAND,
    CI_TEST_COMMAND,
    CI_PYTHON_TYPES_COMMAND,
    CI_DTYPE_CHECK_COMMAND,
    CI_RUST_INSTALL_COMMAND,
    CI_RUST_BUILD_INSTALL_COMMAND,
    CI_NPM_INSTALL_COMMAND,
    CI_NPM_TOOL_COMMAND,
    CI_RUNTIME_CHECK_COMMAND,
    CI_NODE_TEST_COMMAND,
    CI_BROWSER_TEST_COMMAND,
    CI_SCOPE_COMMAND,
    CI_SCOPE_TEST_COMMAND,
    CI_PUBLICATION_PREPARE_COMMAND,
    CI_PUBLICATION_FIXTURE_COMMAND,
    CI_PUBLICATION_QUALIFY_COMMAND,
    CI_RUNTIME_SCOPE_REPORT,
    CI_BROWSER_SCOPE_REPORT,
}
REPEATABLE_CI_SETUP_COMMANDS = {
    CI_INSTALL_COMMAND,
    CI_NPM_INSTALL_COMMAND,
    CI_NPM_TOOL_COMMAND,
}
PRODUCER_TRIAL_COMMANDS = {
    CI_INSTALL_COMMAND,
    CI_NPM_INSTALL_COMMAND,
    CI_NPM_TOOL_COMMAND,
    CI_RUST_BUILD_INSTALL_COMMAND,
    'test "$TABGRAD_TRIAL_ENABLED" = true && test "$TABGRAD_TRIAL_CONFIRMATION" '
    '= producer-trial && test "$GITHUB_EVENT_NAME" = workflow_dispatch && '
    'test "$GITHUB_REF" = refs/heads/main && test "$GITHUB_RUN_ATTEMPT" = 1 && '
    'test "$TABGRAD_TRIAL_SOURCE" = "$GITHUB_SHA"',
    'node scripts/producer-trial.mjs prepare "$RUNNER_TEMP/tabgrad-producer-data" '
    '"$RUNNER_TEMP/tabgrad-producer-client"',
    'node scripts/producer-trial.mjs announce "$RUNNER_TEMP/tabgrad-producer-data"',
    'node scripts/producer-trial.mjs subjects "$RUNNER_TEMP/tabgrad-producer-data"',
    "node scripts/producer-trial.mjs admit",
    'node scripts/producer-trial.mjs retain "$ARCHIVE_PROOF" "$INVENTORY_PROOF" '
    '"$RUNNER_TEMP/tabgrad-producer-proofs"',
    ".venv/bin/python scripts/prepare_provenance_client.py "
    '"$RUNNER_TEMP/tabgrad-producer-client"',
    'node scripts/producer-trial.mjs verify "$RUNNER_TEMP/tabgrad-producer-data" '
    '"$RUNNER_TEMP/tabgrad-producer-proofs" "$RUNNER_TEMP/tabgrad-producer-client" '
    '"$RUNNER_TEMP/tabgrad-producer-verification"',
}
HISTORY_COMMANDS = {
    'test "$TABGRAD_HISTORY_ENABLED" = true && test "$TABGRAD_HISTORY_CONFIRMATION" '
    '= release-history && test "$GITHUB_EVENT_NAME" = workflow_dispatch && '
    'test "$GITHUB_REF" = refs/heads/main && test "$GITHUB_RUN_ATTEMPT" = 1 && '
    'test "$TABGRAD_HISTORY_SOURCE" = "$GITHUB_SHA"',
    'node scripts/release-history.mjs materialize "$RUNNER_TEMP/tabgrad-initial-history"',
    "node scripts/release-history.mjs observe",
}
PUBLICATION_COMMANDS = {
    CI_INSTALL_COMMAND,
    CI_NPM_INSTALL_COMMAND,
    CI_NPM_TOOL_COMMAND,
    CI_PUBLICATION_PREPARE_COMMAND,
    ".venv/bin/python scripts/prepare_provenance_client.py "
    '"$RUNNER_TEMP/tabgrad-provenance-client"',
    'test -n "$CANDIDATE_SHA"',
    'test -n "$COMPLETION_SHA"',
    *PUBLICATION_ROLE_COMMANDS,
    *PUBLICATION_PREPARATION_COMMANDS,
}
CHECKOUT_ACTION = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1"
SETUP_PYTHON_ACTION = "actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97"
SETUP_NODE_ACTION = "actions/setup-node@820762786026740c76f36085b0efc47a31fe5020"
APPROVED_ACTIONS = {
    CHECKOUT_ACTION: "v7.0.1",
    SETUP_PYTHON_ACTION: "v7.0.0",
    SETUP_NODE_ACTION: "v7.0.0",
    "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9": "v7.0.2",
    "actions/download-artifact@9000827ccba6bdab643e8b6fd33ac0654aef8333": "v8.0.2",
    "actions/attest@1e69f48acb82d1966a394da916b4c1698aa569d6": "v4.2.2",
}
EXPECTED_PUBLICATION_CLIENT_JOB = {
    "name": "publication-client",
    "needs": "repository-consistency",
    "if": "needs.repository-consistency.outputs.runtime == 'true'",
    "runs-on": "ubuntu-24.04",
    "timeout-minutes": 10,
    "steps": [
        {
            "name": "Check out the reviewed clients and fixture identities",
            "uses": "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "with": {"persist-credentials": False},
        },
        {
            "name": "Select the controller Node",
            "uses": "actions/setup-node@820762786026740c76f36085b0efc47a31fe5020",
            "with": {"node-version-file": ".node-version", "check-latest": False},
        },
        {
            "name": "Select Python",
            "uses": "actions/setup-python@5fda3b95a4ea91299a34e894583c3862153e4b97",
            "with": {"python-version": "3.11.9", "check-latest": False},
        },
        {
            "name": "Prepare locked Python tooling",
            "run": "python -m venv .venv && .venv/bin/python -m pip install --only-binary=:all: "
            "--require-hashes -r requirements-dev.lock",
        },
        {
            "name": "Prepare the isolated actual publishing client",
            "id": "client",
            "run": ".venv/bin/python scripts/prepare_publication_client.py "
            '"$RUNNER_TEMP/tabgrad-publication-client"',
        },
        {
            "name": "Acquire identified genuine public fixture originals",
            "run": ".venv/bin/python scripts/prepare_publication_client.py --fixtures "
            '"$RUNNER_TEMP/tabgrad-publication-fixtures"',
        },
        {
            "name": "Qualify actual clients with disposable registry endpoints",
            "env": {
                "TABGRAD_CLIENT_SHA256": "${{ steps.client.outputs.client_sha256 }}"
            },
            "run": "node scripts/qualify-publication-client.mjs "
            '"$RUNNER_TEMP/tabgrad-publication-client" "$TABGRAD_CLIENT_SHA256" '
            '"$RUNNER_TEMP/tabgrad-publication-fixtures"',
        },
    ],
}


EXPECTED_REPOSITORY_CHECKS_WORKFLOW = {
    "name": "Repository checks",
    "on": {
        "pull_request": None,
        "push": {"branches": ["main"]},
        "workflow_dispatch": None,
    },
    "permissions": {"contents": "read"},
    "concurrency": {
        "group": "repository-checks-${{ github.workflow }}-${{ github.ref }}",
        "cancel-in-progress": True,
    },
    "jobs": {
        "repository-consistency": {
            "name": "repository-consistency",
            "runs-on": "ubuntu-24.04",
            "timeout-minutes": 5,
            "outputs": {
                "runtime": "${{ steps.validation.outputs.runtime }}",
                "browser": "${{ steps.validation.outputs.browser }}",
            },
            "steps": [
                {
                    "name": "Check out the repository",
                    "uses": CHECKOUT_ACTION,
                    "with": {"persist-credentials": False, "fetch-depth": 0},
                },
                {
                    "name": "Set up Python",
                    "uses": SETUP_PYTHON_ACTION,
                    "with": {
                        "python-version": "3.11.9",
                        "check-latest": False,
                    },
                },
                {
                    "name": "Install locked development dependencies",
                    "run": CI_INSTALL_COMMAND,
                },
                {"name": "Check Python formatting", "run": CI_FORMAT_COMMAND},
                {"name": "Lint Python", "run": CI_LINT_COMMAND},
                {
                    "name": "Set up Node.js",
                    "uses": SETUP_NODE_ACTION,
                    "with": {
                        "node-version-file": ".node-version",
                        "check-latest": False,
                    },
                },
                {
                    "name": "Select contextual execution coverage",
                    "id": "validation",
                    "env": {
                        "TABGRAD_VALIDATION_EVENT": "${{ github.event_name }}",
                        "TABGRAD_VALIDATION_BASE": "${{ github.event_name == 'pull_request' && github.event.pull_request.base.sha || github.event.before }}",
                        "TABGRAD_VALIDATION_HEAD": "${{ github.sha }}",
                    },
                    "run": CI_SCOPE_COMMAND,
                },
                {
                    "name": "Test validation applicability independently of its decision",
                    "run": CI_SCOPE_TEST_COMMAND,
                },
                {"name": "Select the pinned npm release", "run": CI_NPM_TOOL_COMMAND},
                {
                    "name": "Install locked JavaScript development dependencies",
                    "run": CI_NPM_INSTALL_COMMAND,
                },
                {"name": "Check Python types", "run": CI_PYTHON_TYPES_COMMAND},
                {
                    "name": "Verify tensor dtype registrations",
                    "run": CI_DTYPE_CHECK_COMMAND,
                },
                {
                    "name": "Validate repository policies and structure",
                    "run": CI_VALIDATE_COMMAND,
                },
                {"name": "Test the repository validator", "run": CI_TEST_COMMAND},
            ],
        },
        "runtime": {
            "name": "runtime",
            "runs-on": "ubuntu-24.04",
            "timeout-minutes": 15,
            "needs": "repository-consistency",
            "steps": [
                {
                    "name": "Check out the repository",
                    "uses": CHECKOUT_ACTION,
                    "with": {"persist-credentials": False},
                },
                {
                    "name": "Set up Node.js",
                    "uses": SETUP_NODE_ACTION,
                    "with": {
                        "node-version-file": ".node-version",
                        "check-latest": False,
                    },
                },
                {
                    "name": "Install the pinned Rust toolchain",
                    "if": CI_RUNTIME_CONDITION,
                    "run": CI_RUST_INSTALL_COMMAND,
                },
                {
                    "name": "Select the pinned npm release",
                    "if": CI_RUNTIME_CONDITION,
                    "run": CI_NPM_TOOL_COMMAND,
                },
                {
                    "name": "Install locked JavaScript development dependencies",
                    "if": CI_RUNTIME_CONDITION,
                    "run": CI_NPM_INSTALL_COMMAND,
                },
                {
                    "name": "Check TypeScript and Rust",
                    "if": CI_RUNTIME_CONDITION,
                    "run": CI_RUNTIME_CHECK_COMMAND,
                },
                {
                    "name": "Build and test the Node.js runtime",
                    "if": CI_RUNTIME_CONDITION,
                    "run": CI_NODE_TEST_COMMAND,
                },
                {
                    "name": "Record runtime validation applicability",
                    "env": {
                        "TABGRAD_VALIDATION_RUNTIME": "${{ needs.repository-consistency.outputs.runtime }}",
                    },
                    "run": CI_RUNTIME_SCOPE_REPORT,
                },
            ],
        },
        "browser": {
            "name": "browser-${{ matrix.browser }}",
            "runs-on": "ubuntu-24.04",
            "timeout-minutes": 15,
            "needs": "repository-consistency",
            "strategy": {
                "fail-fast": False,
                "matrix": {"browser": ["Chrome", "Firefox"]},
            },
            "env": {"TABGRAD_BROWSER": "${{ matrix.browser }}"},
            "steps": [
                {
                    "name": "Check out the repository",
                    "uses": CHECKOUT_ACTION,
                    "with": {"persist-credentials": False},
                },
                {
                    "name": "Set up Node.js",
                    "uses": SETUP_NODE_ACTION,
                    "with": {
                        "node-version-file": ".node-version",
                        "check-latest": False,
                    },
                },
                {
                    "name": "Install the pinned Rust toolchain",
                    "if": CI_BROWSER_CONDITION,
                    "run": CI_RUST_BUILD_INSTALL_COMMAND,
                },
                {
                    "name": "Select the pinned npm release",
                    "if": CI_BROWSER_CONDITION,
                    "run": CI_NPM_TOOL_COMMAND,
                },
                {
                    "name": "Install locked JavaScript development dependencies",
                    "if": CI_BROWSER_CONDITION,
                    "run": CI_NPM_INSTALL_COMMAND,
                },
                {
                    "name": "Build and test the selected browser runtime",
                    "if": CI_BROWSER_CONDITION,
                    "run": CI_BROWSER_TEST_COMMAND,
                },
                {
                    "name": "Record browser validation applicability",
                    "env": {
                        "TABGRAD_VALIDATION_BROWSER": "${{ needs.repository-consistency.outputs.browser }}",
                    },
                    "run": CI_BROWSER_SCOPE_REPORT,
                },
            ],
        },
        "publication-client": EXPECTED_PUBLICATION_CLIENT_JOB,
    },
}


@dataclass(frozen=True)
class Failure:
    path: Path
    message: str


@dataclass(frozen=True)
class YamlRepositoryState:
    available: bool
    documents: dict[Path, object]
    invalid_paths: frozenset[Path]
    failures: tuple[Failure, ...]


def repository_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(
            relative.is_relative_to(directory)
            for directory in WEBSITE_GENERATED_DIRECTORIES
        ):
            continue
        if path.relative_to(root).parts[:2] == (".agents", "skills"):
            continue
        if not path.is_file():
            continue
        if any(part in EXCLUDED_DIRECTORIES for part in path.relative_to(root).parts):
            continue
        files.append(path)
    return sorted(files)


def text_files(root: Path) -> list[Path]:
    return [
        path
        for path in repository_files(root)
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES
    ]


def check_text_format(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    for path in text_files(root):
        relative = path.relative_to(root)
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            failures.append(Failure(relative, "is not valid UTF-8"))
            continue
        if "\r" in text:
            failures.append(
                Failure(relative, "contains a carriage return; use LF line endings")
            )
        if text and not text.endswith("\n"):
            failures.append(Failure(relative, "does not end with a newline"))
        for number, line in enumerate(text.splitlines(), start=1):
            if line.rstrip(" \t") != line:
                failures.append(
                    Failure(relative, f"line {number} has trailing whitespace")
                )
    return failures


def check_markdown_links(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    for path in text_files(root):
        if path.suffix.lower() != ".md":
            continue
        text = path.read_text(encoding="utf-8")
        for match in MARKDOWN_LINK.finditer(text):
            destination = match.group(1).strip("<>")
            if destination.startswith(("#", "http://", "https://", "mailto:")):
                continue
            if destination.startswith("/") and path.relative_to(root).is_relative_to(
                "website/content/blog"
            ):
                # Article routes and fragments belong to the built website.
                # website/scripts/verify-output.mjs checks their actual targets.
                continue
            destination = unquote(destination.split("#", 1)[0].split("?", 1)[0])
            if not destination:
                continue
            target = (
                root / destination.lstrip("/")
                if destination.startswith("/")
                else path.parent / destination
            )
            resolved_target = target.resolve()
            try:
                resolved_target.relative_to(root.resolve())
            except ValueError:
                line = text.count("\n", 0, match.start()) + 1
                failures.append(
                    Failure(
                        path.relative_to(root),
                        f"line {line} links outside the repository",
                    )
                )
                continue
            if not resolved_target.exists():
                line = text.count("\n", 0, match.start()) + 1
                failures.append(
                    Failure(
                        path.relative_to(root),
                        f"line {line} links to missing {destination}",
                    )
                )
    return failures


def is_yaml_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    """Recognize a parsed dictionary without assuming key or value types."""
    return isinstance(value, dict)


def is_yaml_list(value: object) -> TypeGuard[Sequence[object]]:
    """Recognize a parsed list, exposing its elements only as unknown objects."""
    return isinstance(value, list)


def contains_recursive_yaml_alias(
    value: object, ancestors: frozenset[int] = frozenset()
) -> bool:
    if not is_yaml_mapping(value) and not is_yaml_list(value):
        return False
    identity = id(value)
    if identity in ancestors:
        return True
    child_ancestors = ancestors | {identity}
    children = value.values() if is_yaml_mapping(value) else value
    return any(
        contains_recursive_yaml_alias(child, child_ancestors) for child in children
    )


def load_yaml_repository(root: Path) -> YamlRepositoryState:
    yaml_paths = [
        path
        for path in repository_files(root)
        if path.suffix.lower() in {".yaml", ".yml"}
    ]
    if yaml is None or RepositoryYamlLoader is None:
        failure = Failure(
            Path("requirements-dev.lock"),
            "development dependencies are not installed; follow docs/development.md",
        )
        return YamlRepositoryState(False, {}, frozenset(), (failure,))

    documents: dict[Path, object] = {}
    invalid_paths: set[Path] = set()
    failures: list[Failure] = []
    for path in yaml_paths:
        relative = path.relative_to(root)
        text = path.read_text(encoding="utf-8")
        try:
            document: object = yaml.load(text, Loader=RepositoryYamlLoader)
        except yaml.YAMLError as error:
            failures.append(Failure(relative, f"contains invalid YAML: {error}"))
            invalid_paths.add(relative)
            continue
        documents[relative] = document
        if (
            document is not None
            and not is_yaml_mapping(document)
            and not is_yaml_list(document)
        ):
            failures.append(
                Failure(
                    relative,
                    "must contain a YAML mapping or list at its root",
                )
            )
            invalid_paths.add(relative)
        elif contains_recursive_yaml_alias(document):
            failures.append(Failure(relative, "contains a recursive YAML alias"))
            invalid_paths.add(relative)
    return YamlRepositoryState(
        True,
        documents,
        frozenset(invalid_paths),
        tuple(failures),
    )


def acquire_yaml_state(
    root: Path, yaml_state: YamlRepositoryState | None
) -> tuple[YamlRepositoryState, list[Failure]]:
    owns_yaml_state = yaml_state is None
    state = yaml_state or load_yaml_repository(root)
    failures = list(state.failures) if owns_yaml_state else []
    return state, failures


def check_yaml_syntax(
    root: Path, yaml_state: YamlRepositoryState | None = None
) -> list[Failure]:
    state = yaml_state or load_yaml_repository(root)
    return list(state.failures)


def check_skill_routing(root: Path) -> list[Failure]:
    """Check public agent routing without reading private skill installations."""
    agents_path = root / "AGENTS.md"
    if not agents_path.is_file():
        return [
            Failure(Path("AGENTS.md"), "is missing, so skill routing cannot be checked")
        ]
    visible_text = visible_markdown_text(agents_path.read_text(encoding="utf-8"))
    declared_skills = set(re.findall(r"\$([a-z][a-z0-9-]+)", visible_text))
    if declared_skills != REQUIRED_SKILLS:
        return [
            Failure(
                Path("AGENTS.md"),
                "required skill routing does not match the validator registry",
            )
        ]
    return []


def check_issue_forms(
    root: Path, yaml_state: YamlRepositoryState | None = None
) -> list[Failure]:
    state, failures = acquire_yaml_state(root, yaml_state)
    if not state.available:
        return failures
    forms = root / ".github" / "ISSUE_TEMPLATE"
    present_forms = {
        path.name for path in forms.glob("*.yml") if path.name != "config.yml"
    }
    missing_forms = sorted(REQUIRED_ISSUE_FORMS.difference(present_forms))
    unexpected_forms = sorted(present_forms.difference(REQUIRED_ISSUE_FORMS))
    if missing_forms:
        failures.append(
            Failure(
                forms.relative_to(root),
                f"is missing required issue forms: {', '.join(missing_forms)}",
            )
        )
    if unexpected_forms:
        failures.append(
            Failure(
                forms.relative_to(root),
                f"contains unregistered issue forms: {', '.join(unexpected_forms)}",
            )
        )
    config = forms / "config.yml"
    if not config.is_file():
        failures.append(Failure(config.relative_to(root), "is missing"))
    elif config.relative_to(root) not in state.invalid_paths:
        config_document = state.documents.get(config.relative_to(root))
        if (
            not is_yaml_mapping(config_document)
            or config_document.get("blank_issues_enabled") is not False
        ):
            failures.append(
                Failure(config.relative_to(root), "must disable blank issues")
            )
        contact_links: object = (
            config_document.get("contact_links")
            if is_yaml_mapping(config_document)
            else None
        )
        if not is_yaml_list(contact_links) or not any(
            is_yaml_mapping(link)
            and "security/advisories/new" in str(link.get("url", ""))
            for link in contact_links
        ):
            failures.append(
                Failure(
                    config.relative_to(root),
                    "does not link private vulnerability reporting",
                )
            )

    for path in sorted(forms.glob("*.yml")):
        if path.name == "config.yml":
            continue
        relative = path.relative_to(root)
        if relative in state.invalid_paths:
            continue
        document = state.documents.get(relative)
        if not is_yaml_mapping(document):
            failures.append(Failure(relative, "must contain a YAML mapping"))
            continue
        if not isinstance(document.get("name"), str) or not isinstance(
            document.get("description"), str
        ):
            failures.append(
                Failure(path.relative_to(root), "must declare a name and description")
            )
        body = document.get("body")
        if not is_yaml_list(body):
            failures.append(Failure(path.relative_to(root), "must contain a body list"))
            continue
        fields = [item for item in body if is_yaml_mapping(item) and "id" in item]
        ids = [str(item["id"]) for item in fields]
        if len(ids) != len(set(ids)):
            failures.append(
                Failure(path.relative_to(root), "contains duplicate field ids")
            )
        requirements = ISSUE_FORM_REQUIREMENTS.get(path.name)
        required_ids = REQUIRED_ISSUE_FIELDS.copy()
        if requirements is not None:
            required_ids.update(requirements["fields"])
        missing = sorted(required_ids.difference(ids))
        if missing:
            failures.append(
                Failure(
                    path.relative_to(root),
                    f"is missing required fields: {', '.join(missing)}",
                )
            )
        field_by_id = {str(item["id"]): item for item in fields}
        nonrequired = sorted(
            identifier
            for identifier in required_ids.intersection(field_by_id)
            if not is_yaml_mapping(
                validations := field_by_id[identifier].get("validations")
            )
            or validations.get("required") is not True
        )
        if nonrequired:
            failures.append(
                Failure(
                    path.relative_to(root),
                    f"has fields that are not required: {', '.join(nonrequired)}",
                )
            )
        labels = document.get("labels")
        expected_label = requirements["label"] if requirements else None
        if expected_label and (not is_yaml_list(labels) or labels != [expected_label]):
            failures.append(
                Failure(
                    path.relative_to(root),
                    f"must declare only the {expected_label!r} label",
                )
            )
    return failures


def find_workflow_string_values(
    value: object, path: Path, field: str
) -> tuple[list[tuple[Path, str]], list[Failure]]:
    values: list[tuple[Path, str]] = []
    failures: list[Failure] = []
    if is_yaml_mapping(value):
        for key, child in value.items():
            if key == field:
                if isinstance(child, str):
                    values.append((path, child))
                else:
                    failures.append(
                        Failure(
                            path,
                            f"contains a {field} value that is not text",
                        )
                    )
            child_values, child_failures = find_workflow_string_values(
                child, path, field
            )
            values.extend(child_values)
            failures.extend(child_failures)
    elif is_yaml_list(value):
        for child in value:
            child_values, child_failures = find_workflow_string_values(
                child, path, field
            )
            values.extend(child_values)
            failures.extend(child_failures)
    return values, failures


def repository_workflow_documents(
    state: YamlRepositoryState,
) -> list[tuple[Path, object]]:
    workflow_root = Path(".github/workflows")
    return [
        (relative, document)
        for relative, document in sorted(state.documents.items())
        if relative.parent == workflow_root and relative not in state.invalid_paths
    ]


def collect_workflow_run_commands(
    root: Path,
    yaml_state: YamlRepositoryState | None = None,
) -> tuple[list[tuple[Path, str]], list[Failure]]:

    commands: list[tuple[Path, str]] = []
    state, failures = acquire_yaml_state(root, yaml_state)
    workflows = root / ".github" / "workflows"
    if not workflows.is_dir() or not state.available:
        return commands, failures
    for relative, document in repository_workflow_documents(state):
        document_commands, document_failures = find_workflow_string_values(
            document, relative, "run"
        )
        commands.extend(document_commands)
        failures.extend(document_failures)
    return commands, failures


def workflow_trigger_names(triggers: object) -> set[str]:
    if isinstance(triggers, str):
        return {triggers}
    if is_yaml_list(triggers):
        return {trigger for trigger in triggers if isinstance(trigger, str)}
    if is_yaml_mapping(triggers):
        return {trigger for trigger in triggers if isinstance(trigger, str)}
    return set()


def check_job_runner_environment(
    path: Path, job_name: object, job: Mapping[object, object]
) -> list[Failure]:
    """Reject direct runner paths before assignment to a runner, even if registered."""
    environment = job.get("env")
    if not is_yaml_mapping(environment):
        return []
    return [
        Failure(
            path, f"job {job_name} environment {name} must not use the runner context"
        )
        for name, value in environment.items()
        if isinstance(value, str) and DIRECT_RUNNER_CONTEXT.search(value)
    ]


def check_publication_input_environment(
    path: Path, scope: str, environment: object, *, consumer: bool = False
) -> list[Failure]:
    """Keep private input bindings on their exact consuming command steps."""
    values: Mapping[object, object] = (
        environment if is_yaml_mapping(environment) else {}
    )
    failures: list[Failure] = []
    for name in PUBLICATION_PRIVATE_INPUTS:
        if consumer:
            if values.get(name) != f"${{{{ secrets.{name} }}}}":
                failures.append(
                    Failure(
                        path, f"{scope} must receive {name} from its repository secret"
                    )
                )
        elif name in values:
            failures.append(
                Failure(
                    path, f"{scope} must not receive private publication input {name}"
                )
            )
    return failures


def check_publication_private_inputs(
    path: Path, document: Mapping[object, object]
) -> list[Failure]:
    failures = check_publication_input_environment(
        path, "workflow", document.get("env")
    )
    jobs = document.get("jobs")
    if not is_yaml_mapping(jobs):
        return failures
    for name, job in jobs.items():
        if not is_yaml_mapping(job):
            continue
        failures.extend(
            check_publication_input_environment(path, f"job {name}", job.get("env"))
        )
        steps = job.get("steps")
        if not is_yaml_list(steps):
            continue
        for index, step in enumerate(steps):
            if not is_yaml_mapping(step):
                continue
            command = step.get("run")
            consumer = isinstance(command, str) and command in (
                PUBLICATION_ROLE_COMMANDS | PUBLICATION_PREPARATION_COMMANDS
            )
            failures.extend(
                check_publication_input_environment(
                    path, f"job {name} step {index}", step.get("env"), consumer=consumer
                )
            )
    return failures


def check_publication_post_jobs(
    path: Path, document: Mapping[object, object]
) -> list[Failure]:
    """Keep post-publication work eligible despite skipped optional ancestors."""
    failures: list[Failure] = []
    jobs = document.get("jobs")
    for name, required in PUBLICATION_POST_JOB_PREREQUISITES.items():
        job = jobs.get(name) if is_yaml_mapping(jobs) else None
        needs = job.get("needs") if is_yaml_mapping(job) else None
        if not (
            is_yaml_list(needs)
            and all(isinstance(dependency, str) for dependency in needs)
            and len(needs) == len(required)
            and set(needs) == set(required)
        ):
            failures.append(
                Failure(path, f"job {name} must retain its required dependencies")
            )
        expected = (
            "${{ always() && !cancelled() && "
            + " && ".join(
                f"needs.{dependency}.result == 'success'" for dependency in required
            )
            + " }}"
        )
        if name == "website":
            expected = (
                expected.removesuffix(" }}")
                + " && needs.precheck.outputs.tagged == 'true' }}"
            )
        condition = job.get("if") if is_yaml_mapping(job) else None
        if not isinstance(condition, str) or " ".join(condition.split()) != expected:
            failures.append(
                Failure(
                    path,
                    f"job {name} must explicitly require successful prerequisites and reject cancellation",
                )
            )
    return failures


def check_workflow_security(state: YamlRepositoryState) -> list[Failure]:
    failures: list[Failure] = []
    documents = repository_workflow_documents(state)
    workflow_paths = {relative for relative, _ in documents}
    for relative in sorted(workflow_paths.difference(APPROVED_WORKFLOW_PATHS)):
        failures.append(Failure(relative, "is not registered as a reviewed workflow"))

    for relative, document in documents:
        if not is_yaml_mapping(document):
            failures.append(Failure(relative, "must contain a YAML mapping"))
            continue
        is_producer_trial = relative == PRODUCER_TRIAL_PATH
        is_publication = relative == PUBLICATION_PATH
        is_history = relative == HISTORY_PATH
        is_website = relative == WEBSITE_PATH
        is_tag = relative in (TAG_REQUEST_PATH, TAG_DELIVERY_PATH)
        if is_publication:
            failures.extend(check_publication_private_inputs(relative, document))
            failures.extend(check_publication_post_jobs(relative, document))
        expected_permissions = {"contents": "read"}
        if is_producer_trial or is_publication or is_history or is_website or is_tag:
            expected_permissions = (
                PUBLICATION_PERMISSIONS
                if is_publication
                else {"contents": "read", "actions": "read"}
                if is_website
                else {"contents": "read", "actions": "write", "issues": "read"}
                if relative == TAG_DELIVERY_PATH
                else {"contents": "read"}
                if is_tag
                else {"contents": "read", "actions": "read"}
            )
            try:
                definition = json.dumps(
                    document, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode()
                matches_definition = hashlib.sha256(definition).hexdigest() == (
                    EXPECTED_TAG_REQUEST_SHA256
                    if relative == TAG_REQUEST_PATH
                    else EXPECTED_TAG_DELIVERY_SHA256
                    if relative == TAG_DELIVERY_PATH
                    else EXPECTED_WEBSITE_SHA256
                    if is_website
                    else EXPECTED_HISTORY_SHA256
                    if is_history
                    else EXPECTED_PUBLICATION_SHA256
                    if is_publication
                    else EXPECTED_PRODUCER_TRIAL_SHA256
                )
            except (TypeError, ValueError):
                matches_definition = False
            if not matches_definition:
                failures.append(
                    Failure(
                        relative,
                        "must match the complete reviewed executable workflow definition",
                    )
                )
        if document.get("permissions") != expected_permissions:
            failures.append(
                Failure(
                    relative,
                    "must grant only read access under its registered workflow policy",
                )
            )
        if "pull_request_target" in workflow_trigger_names(document.get("on")):
            failures.append(
                Failure(relative, "must not use the pull_request_target event")
            )
        jobs = document.get("jobs")
        if is_yaml_mapping(jobs):
            for job_name, job in jobs.items():
                if is_yaml_mapping(job):
                    failures.extend(
                        check_job_runner_environment(relative, job_name, job)
                    )
                if is_yaml_mapping(job) and "permissions" in job:
                    if (
                        is_publication
                        and isinstance(job_name, str)
                        and job_name in PUBLICATION_JOB_PERMISSIONS
                        and job["permissions"] == PUBLICATION_JOB_PERMISSIONS[job_name]
                    ):
                        continue
                    if (
                        is_producer_trial
                        and job_name == "sign"
                        and job["permissions"]
                        == {
                            "contents": "read",
                            "actions": "read",
                            "id-token": "write",
                            "attestations": "write",
                        }
                    ):
                        continue
                    failures.append(
                        Failure(
                            relative,
                            "must not override permissions at job level",
                        )
                    )

        actions, action_failures = find_workflow_string_values(
            document, relative, "uses"
        )
        failures.extend(action_failures)
        for _, action in actions:
            if is_publication and action == "./.github/workflows/website-checks.yml":
                continue
            if not FULL_COMMIT_ACTION.fullmatch(action):
                failures.append(
                    Failure(
                        relative,
                        f"uses an action without a full commit pin: {action}",
                    )
                )
            elif action not in APPROVED_ACTIONS:
                failures.append(
                    Failure(relative, f"uses unregistered actions: {action}")
                )
    return failures


def check_ci_workflow(
    root: Path, yaml_state: YamlRepositoryState | None = None
) -> list[Failure]:
    state, failures = acquire_yaml_state(root, yaml_state)
    if not state.available:
        return failures
    failures.extend(check_workflow_security(state))
    path = root / ".github" / "workflows" / "repository-checks.yml"
    relative = path.relative_to(root)
    if not path.is_file() or relative in state.invalid_paths:
        return failures
    document = state.documents.get(relative)
    if not is_yaml_mapping(document):
        return [*failures, Failure(relative, "must contain a YAML mapping")]

    all_run_commands, command_failures = collect_workflow_run_commands(root, state)
    failures.extend(command_failures)
    for workflow_path, command in all_run_commands:
        registered_commands = (
            TAG_COMMANDS
            if workflow_path in (TAG_REQUEST_PATH, TAG_DELIVERY_PATH)
            else WEBSITE_COMMANDS
            if workflow_path == WEBSITE_PATH
            else HISTORY_COMMANDS
            if workflow_path == HISTORY_PATH
            else PUBLICATION_COMMANDS
            if workflow_path == PUBLICATION_PATH
            else PRODUCER_TRIAL_COMMANDS
            if workflow_path == PRODUCER_TRIAL_PATH
            else REQUIRED_CI_COMMANDS
        )
        if command not in registered_commands:
            failures.append(
                Failure(workflow_path, f"uses an unregistered command: {command}")
            )
    for command in sorted(REQUIRED_CI_COMMANDS - REPEATABLE_CI_SETUP_COMMANDS):
        occurrences = [
            workflow_path
            for workflow_path, candidate in all_run_commands
            if candidate == command
            and workflow_path
            not in (PRODUCER_TRIAL_PATH, PUBLICATION_PATH, HISTORY_PATH)
        ]
        if len(occurrences) > 1:
            locations = ", ".join(str(location) for location in occurrences)
            failures.append(
                Failure(
                    Path(".github/workflows"),
                    f"runs registered command more than once: {command} ({locations})",
                )
            )
    if document != EXPECTED_REPOSITORY_CHECKS_WORKFLOW:
        failures.append(
            Failure(
                relative,
                "must match the complete reviewed executable workflow definition",
            )
        )
    return failures


def visible_markdown_text(text: str) -> str:
    return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)


def markdown_table_rows(text: str, heading: str) -> list[list[str]]:
    visible_text = visible_markdown_text(text)
    heading_match = re.search(
        rf"^##\s+{re.escape(heading)}\s*$", visible_text, re.MULTILINE
    )
    if heading_match is None:
        return []
    next_heading = re.search(
        r"^##\s+", visible_text[heading_match.end() :], re.MULTILINE
    )
    section_end = (
        heading_match.end() + next_heading.start()
        if next_heading is not None
        else len(visible_text)
    )
    rows: list[list[str]] = []
    for line in visible_text[heading_match.end() : section_end].splitlines():
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [cell.strip() for cell in stripped[1:-1].split("|")]
        if cells and not all(set(cell) <= {"-", ":", " "} for cell in cells):
            rows.append(cells)
    return rows[1:] if rows else []


def markdown_code_literal(cell: str) -> str | None:
    match = re.fullmatch(r"`([^`]+)`", cell.strip())
    return match.group(1) if match is not None else None


def check_ci_command_documentation(root: Path) -> list[Failure]:
    path = root / "docs" / "development.md"
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8")
    documented_commands = {
        command
        for row in markdown_table_rows(text, "Configured commands")
        if len(row) >= 2 and (command := markdown_code_literal(row[1])) is not None
    }
    missing_commands = sorted(
        command
        for command in REQUIRED_CI_COMMANDS
        | PRODUCER_TRIAL_COMMANDS
        | PUBLICATION_COMMANDS
        | HISTORY_COMMANDS
        | TAG_COMMANDS
        if command not in documented_commands
    )
    if not missing_commands:
        return []
    return [
        Failure(
            path.relative_to(root),
            f"does not document configured CI commands: {', '.join(missing_commands)}",
        )
    ]


def normalized_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_locked_requirements(
    path: Path,
) -> tuple[dict[str, tuple[str, str]], list[Failure]]:
    dependencies: dict[str, tuple[str, str]] = {}
    failures: list[Failure] = []
    current_name = None
    current_hashes: set[str] = set()
    requirement_pattern = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s\\]+)\s+\\$")
    hash_pattern = re.compile(r"^--hash=sha256:([0-9a-f]{64})(\s+\\)?$")
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if current_name is not None:
                failures.append(
                    Failure(
                        Path(path.name),
                        f"interrupts the continued entry for {current_name} "
                        f"on line {line_number}",
                    )
                )
                current_name = None
                current_hashes = set()
            continue
        requirement_match = requirement_pattern.fullmatch(line)
        if requirement_match is not None:
            if current_name is not None:
                failures.append(
                    Failure(
                        Path(path.name),
                        f"starts {requirement_match.group(1)} before the continued "
                        f"entry for {current_name} is complete",
                    )
                )
            display_name, version = requirement_match.groups()
            normalized_name = normalized_package_name(display_name)
            if normalized_name in dependencies:
                failures.append(
                    Failure(Path(path.name), f"duplicates dependency {display_name}")
                )
            else:
                dependencies[normalized_name] = (display_name, version)
            current_name = display_name
            current_hashes = set()
            continue
        hash_match = hash_pattern.fullmatch(line)
        if hash_match is not None and current_name is not None:
            digest, continuation = hash_match.groups()
            if digest in current_hashes:
                failures.append(
                    Failure(Path(path.name), f"duplicates a hash for {current_name}")
                )
            current_hashes.add(digest)
            if continuation is None:
                current_name = None
                current_hashes = set()
            continue
        failures.append(
            Failure(
                Path(path.name),
                f"contains an unsupported entry on line {line_number}",
            )
        )
    if current_name is not None:
        failures.append(
            Failure(
                Path(path.name),
                f"ends with an unfinished continuation for {current_name}",
            )
        )
    return dependencies, failures


def check_dependency_records(root: Path) -> list[Failure]:
    documentation = root / "docs" / "dependencies.md"
    lockfile = root / "requirements-dev.lock"
    if not documentation.is_file() or not lockfile.is_file():
        return []

    rows = {
        dependency: row
        for row in markdown_table_rows(
            documentation.read_text(encoding="utf-8"), "Direct third-party tools"
        )
        if row and (dependency := markdown_code_literal(row[0])) is not None
    }
    failures: list[Failure] = []
    for action, release in APPROVED_ACTIONS.items():
        repository, commit = action.split("@", 1)
        row = rows.get(repository)
        selected_version = row[2] if row is not None and len(row) >= 3 else ""
        if commit not in selected_version or release not in selected_version:
            failures.append(
                Failure(
                    documentation.relative_to(root),
                    f"does not visibly record approved action {repository} "
                    f"at {commit} ({release})",
                )
            )

    locked_dependencies, lock_failures = parse_locked_requirements(lockfile)
    failures.extend(lock_failures)
    documented_dependencies: dict[str, tuple[str, str]] = {}
    for dependency, row in rows.items():
        selected_version = row[2] if len(row) >= 3 else ""
        if "requirements-dev.lock" not in selected_version:
            continue
        versions = re.findall(r"`([^`]+)`", selected_version)
        if versions:
            documented_dependencies[normalized_package_name(dependency)] = (
                dependency,
                versions[0],
            )

    missing_documentation = sorted(
        name for name in locked_dependencies if name not in documented_dependencies
    )
    missing_lock_entries = sorted(
        name for name in documented_dependencies if name not in locked_dependencies
    )
    mismatched_versions = sorted(
        name
        for name in locked_dependencies.keys() & documented_dependencies.keys()
        if locked_dependencies[name][1] != documented_dependencies[name][1]
    )
    if missing_documentation:
        failures.append(
            Failure(
                documentation.relative_to(root),
                "does not document locked dependencies: "
                + ", ".join(missing_documentation),
            )
        )
    if missing_lock_entries:
        failures.append(
            Failure(
                lockfile.relative_to(root),
                "is missing documented dependencies: "
                + ", ".join(missing_lock_entries),
            )
        )
    if mismatched_versions:
        failures.append(
            Failure(
                lockfile.relative_to(root),
                "does not match documented dependency versions: "
                + ", ".join(mismatched_versions),
            )
        )
    return failures


def check_required_files(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    for name in sorted(REQUIRED_FILES):
        if not (root / name).is_file():
            failures.append(Failure(Path(name), "required repository file is missing"))
    return failures


def active_rule_lines(text: str) -> set[str]:
    return {
        stripped
        for line in text.splitlines()
        if (stripped := line.strip()) and not stripped.startswith(("#", ";"))
    }


def parse_editorconfig(text: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {"": {}}
    current_section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            current_section = stripped[1:-1].strip()
            sections.setdefault(current_section, {})
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        sections[current_section][key.strip()] = value.strip()
    return sections


def missing_exact_rules(text: str, required: set[str]) -> list[str]:
    return sorted(required.difference(active_rule_lines(text)))


def check_required_file_content(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    editorconfig = root / ".editorconfig"
    if editorconfig.is_file():
        sections = parse_editorconfig(editorconfig.read_text(encoding="utf-8"))
        missing: list[str] = []
        for section, settings in REQUIRED_EDITORCONFIG_SETTINGS.items():
            actual = sections.get(section, {})
            missing.extend(
                f"[{section or 'global'}] {key} = {value}"
                for key, value in settings.items()
                if actual.get(key) != value
            )
        if missing:
            failures.append(
                Failure(
                    Path(".editorconfig"),
                    "is missing required active settings: " + ", ".join(missing),
                )
            )

    for name, required in (
        (".gitattributes", REQUIRED_GITATTRIBUTE_RULES),
        (".gitignore", REQUIRED_GITIGNORE_RULES),
    ):
        path = root / name
        if not path.is_file():
            continue
        missing = missing_exact_rules(path.read_text(encoding="utf-8"), required)
        if missing:
            failures.append(
                Failure(
                    Path(name),
                    "is missing required active rules: " + ", ".join(missing),
                )
            )

    pull_request_template = root / ".github" / "pull_request_template.md"
    if pull_request_template.is_file():
        text = pull_request_template.read_text(encoding="utf-8")
        visible_text = visible_markdown_text(text)
        headings = {
            match.group(1).strip().rstrip("#").strip()
            for match in re.finditer(r"^##\s+(.+)$", visible_text, re.MULTILINE)
        }
        missing = sorted(REQUIRED_PULL_REQUEST_HEADINGS.difference(headings))
        missing.extend(
            sorted(
                required
                for required in REQUIRED_PULL_REQUEST_TEXT
                if required not in visible_text
            )
        )
        if missing:
            failures.append(
                Failure(
                    Path(".github/pull_request_template.md"),
                    "is missing required active template content: "
                    + ", ".join(missing),
                )
            )

    ruff_config = root / "ruff.toml"
    if ruff_config.is_file():
        try:
            document = tomllib.loads(ruff_config.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as error:
            failures.append(
                Failure(Path("ruff.toml"), f"contains invalid TOML: {error}")
            )
        else:
            if document != EXPECTED_RUFF_CONFIGURATION:
                failures.append(
                    Failure(
                        Path("ruff.toml"),
                        "must match the complete reviewed formatter and linter "
                        "configuration",
                    )
                )
    return failures


def check_quality_policy_consumers(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    for name in sorted(QUALITY_POLICY_CONSUMERS):
        path = root / name
        if not path.is_file():
            continue
        visible_text = visible_markdown_text(path.read_text(encoding="utf-8"))
        if "docs/quality.md" not in visible_text:
            failures.append(
                Failure(
                    path.relative_to(root),
                    "must direct its implementation or review role to docs/quality.md",
                )
            )
    return failures


def check_instruction_review_routing(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    for name, reference in sorted(INSTRUCTION_REVIEW_ROUTES.items()):
        path = root / name
        if not path.is_file():
            continue
        visible_text = visible_markdown_text(path.read_text(encoding="utf-8"))
        if reference not in visible_text:
            failures.append(
                Failure(
                    path.relative_to(root),
                    "must visibly route instruction changes to "
                    "docs/agent-instruction-review.md",
                )
            )
    return failures


def check_timeless_documentation(root: Path) -> list[Failure]:
    failures: list[Failure] = []
    paths = [root / name for name in TIMELESS_DOCUMENTS]
    for path in sorted(paths):
        if not path.is_file():
            continue
        text = " ".join(path.read_text(encoding="utf-8").split())
        for pattern in PROJECT_PROGRESS_PATTERNS:
            for match in pattern.finditer(text):
                phrase = " ".join(match.group(0).split())
                failures.append(
                    Failure(
                        path.relative_to(root),
                        f"uses project-progress wording in durable documentation: {phrase!r}",
                    )
                )
    return failures


def check_repository(root: Path) -> list[Failure]:
    yaml_state = load_yaml_repository(root)
    checks_before_yaml = (
        check_required_files,
        check_required_file_content,
        check_text_format,
        check_markdown_links,
    )
    checks_after_yaml = (
        check_skill_routing,
        check_quality_policy_consumers,
        check_instruction_review_routing,
        check_ci_command_documentation,
        check_dependency_records,
        check_timeless_documentation,
    )
    failures = [failure for check in checks_before_yaml for failure in check(root)]
    failures.extend(check_yaml_syntax(root, yaml_state))
    if yaml_state.available:
        failures.extend(check_issue_forms(root, yaml_state))
        failures.extend(check_ci_workflow(root, yaml_state))
    failures.extend(failure for check in checks_after_yaml for failure in check(root))
    return failures


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    failures = check_repository(root)
    if failures:
        for failure in failures:
            print(f"{failure.path}: {failure.message}")
        print(f"Repository validation failed with {len(failures)} problem(s).")
        return 1
    print("Repository validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
