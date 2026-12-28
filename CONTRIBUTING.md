# Contributing to On-the-fly RAG skill

Thanks for helping improve this project.

1. Open a focused issue or pull request describing the problem and expected result.
2. Work on a separate branch; keep functional and documentation changes easy to review.
3. Run the documented checks before opening the PR.

```bash
python -m pip install -e '.github/skills/on-the-fly-rag[test]'
python -m pytest -q tests/test_chunk.py tests/test_shard.py tests/test_extract.py
```

CI checks chunking, sharding and Office/PDF extraction and mini-model ingest with the existing fixtures. Optional heavyweight Gemma tests are documented in [the full reference](docs/reference.md#tests); run them separately. Preserve vendored model integrity and license records.

Use a small synthetic or public, redistributable example in reports. Do not commit credentials, private source documents, local configuration, generated model weights, or unrelated artifacts. For a proposed new dependency or resource, explain its purpose and license.

Describe the check you ran, include its output or a reproducible command, and disclose untested paths. Tests should not require live credentials or expensive model training in routine CI. Update documentation when a user-facing behavior changes.
