# Publishing checklist

## Before publishing

1. Replace every `<OWNER>` placeholder:
   - `README.md` → the `howpublished` URL in the Citation section.
2. The weights file is `tiny-voca-zh.pt`. If it is regenerated, update the
   SHA256 in `README.md` (Files section) and rebuild the manifest:

   ```bash
   python - <<'PY'
   import hashlib, json
   from pathlib import Path
   files = sorted(p for p in Path(".").rglob("*") if p.is_file()
                  and ".git" not in p.parts and p.name != "manifest.json")
   manifest = [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "size": p.stat().st_size} for p in files]
   Path("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
   PY
   ```

## GitHub

```bash
cd release
git init -b main
git lfs install        # .gitattributes tracks *.pt and *.wav
git add .
git commit -m "Initial release"
gh repo create <OWNER>/tiny-voca-zh --public --source . --push
```

If you prefer not to use the GitHub CLI, create the repository manually, add it
as `origin`, and push:

```bash
git remote add origin git@github.com:<OWNER>/tiny-voca-zh.git
git push -u origin main
```

## Hugging Face

```bash
export HF_TOKEN=hf_...
huggingface-cli upload <OWNER>/tiny-voca-zh . --repo-type model
```

`README.md` already contains Hugging Face-compatible front matter:

- `license: apache-2.0`
- `library_name: pytorch`
- `pipeline_tag: text-to-speech`
- `language: zh`

The upload respects `.gitattributes`, so `tiny-voca-zh.pt` and the sample
audio are pushed through Git LFS automatically.
