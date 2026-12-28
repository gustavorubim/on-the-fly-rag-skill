# On-the-fly RAG skill

Local semantic search over a document folder or codebase for GitHub Copilot and other coding agents. Combines lightweight grep/regex search with a local embedding index when semantic retrieval is useful. Text, PDF, Word and PowerPoint are supported; the optional EmbeddingGemma 2 backend supports media.

The default embedding model and optional Granite/Gemma weights are included in the skill package. No hosted vector database or model download is required after cloning and installing dependencies. Some larger checkpoints must be unsharded before use.

## Quick start

From a shell with Python available, install the canonical skill into the personal Copilot skill directory:

```bash
git clone https://github.com/gustavorubim/on-the-fly-rag-skill.git
mkdir -p ~/.copilot/skills
cp -R on-the-fly-rag-skill/.github/skills/on-the-fly-rag ~/.copilot/skills/on-the-fly-rag
cd ~/.copilot/skills/on-the-fly-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Reload skills in Copilot CLI with `/skills reload`. For use in an individual project, copy the entire [.github/skills/on-the-fly-rag](.github/skills/on-the-fly-rag/) folder into that project's skill directory instead. See the [skill instructions](.github/skills/on-the-fly-rag/SKILL.md).

## Try the command line

From the repository root, install the package in a dedicated environment and use the included example corpus:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .github/skills/on-the-fly-rag
python -m on_the_fly_rag ingest ./fixtures/sample_docs
python -m on_the_fly_rag search "parallel CPU workers" -k 5
```

Ingest creates a local index in the source folder and sets it active. Use `status` to inspect or `use` to switch the active index.

## Choose a retrieval method

| Method | Best fit |
| --- | --- |
| Grep/regex | Known names, literal phrases and code symbols |
| MiniLM (default) | Fast CPU semantic search |
| Granite small / Granite | Stronger text retrieval |
| EmbeddingGemma 2 (optional) | Text and image/audio/video queries |

The detailed [model and indexing guide](docs/reference.md) explains context limits, sharding, optional packages, multimodal setup, path filters and multi-hop use. Use the [evaluation notes](docs/eval.md) for measured performance and limitations.

## Project map

- [Canonical skill package](.github/skills/on-the-fly-rag/)
- [Reference and cookbook](docs/reference.md)
- [Fixtures](fixtures/)
- [Tests](tests/)
- [Contribution guide](CONTRIBUTING.md) and [security policy](SECURITY.md)

## License

Code: MIT ([LICENSE](LICENSE)). Vendored model weights have separate Apache-2.0 terms and attribution; see [model licensing](docs/reference.md#license) before redistribution.
