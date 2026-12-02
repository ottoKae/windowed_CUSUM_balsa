"""Keep private records and stale files out of the explicit public export."""
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location("public_export", Path(__file__).resolve().parents[1] / "tooling/release/export_public.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_export_refuses_existing_destination_and_preserves_source(tmp_path):
    source = tmp_path / "README.md"
    source.write_text("Public description", encoding="utf-8")
    output = tmp_path / "dist/public"
    config = {"files": {"README.md": "README.md"}}
    result = module.export(tmp_path, output, config)
    assert result["file_count"] == 1
    assert (output / "README.md").read_bytes() == source.read_bytes()
    with pytest.raises(FileExistsError):
        module.export(tmp_path, output, config)


@pytest.mark.parametrize("destination", ["runs/records.csv", "../outside.csv", "raw.xlsx", "C:outside.csv"])
def test_private_or_escaping_destination_rejected(tmp_path, destination):
    (tmp_path / "source.txt").write_text("safe")
    with pytest.raises(ValueError):
        module.collect_files(tmp_path, {"files": {destination: "source.txt"}})


def test_individual_review_rows_rejected_before_copy(tmp_path):
    source = tmp_path / "records.csv"
    source.write_text("prediction_id,judgement\np1,T\n", encoding="utf-8")
    with pytest.raises(ValueError, match="individual-record columns"):
        module.export(tmp_path, tmp_path / "dist/public", {"files": {"results/records.csv": "records.csv"}})
    assert not (tmp_path / "dist/public").exists()


def test_archived_code_can_be_mapped_without_archiving_output(tmp_path):
    folder = tmp_path / "archive"
    folder.mkdir()
    (folder / "builder.py").write_text("print('public')")
    result = module.export(tmp_path, tmp_path / "dist/public", {"files": {"scripts/builder.py": "archive/builder.py"}})
    assert result["file_count"] == 1


def test_public_checkout_verification_needs_no_archived_sources(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("public material", encoding="utf-8")
    output = tmp_path / "dist/public"
    module.export(tmp_path, output, {"files": {"README.md": "source.txt"}})
    source.unlink()
    assert module.verify(output)["manifest_verified"] is True
    (output / "README.md").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Manifest hash mismatch"):
        module.verify(output)


@pytest.mark.parametrize("name", ["CITATION.cff", ".github/workflows/test.yml", "LICENSE", "template.sty"])
def test_privacy_checks_include_metadata_workflows_and_suffix_free_text(tmp_path, name):
    source = tmp_path / "source.txt"
    source.write_text("token: " + "ghp_" + "a" * 30, encoding="utf-8")
    assert module.privacy_findings({name: source}) == {name: ["credential-like content"]}


def test_only_reviewed_pdf_bytes_are_exported_and_verified(tmp_path):
    pdf = tmp_path / 'figure.pdf'
    pdf.write_bytes(b'%PDF-1.4\nsynthetic publication fixture\xff')
    config = {'files': {'figure.pdf': 'figure.pdf', 'configs/public_export.json': 'config.json'},
              'approved_pdfs': {'figure.pdf': hashlib.sha256(pdf.read_bytes()).hexdigest()}}
    (tmp_path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    output = tmp_path / 'dist/public'
    module.export(tmp_path, output, config)
    assert module.verify(output)['manifest_verified']
    pdf.write_bytes(pdf.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='PDF not approved'):
        module.export(tmp_path, tmp_path / 'dist/changed', config)
    with pytest.raises(ValueError, match='PDF not approved'):
        module.export(tmp_path, tmp_path / 'dist/unreviewed', {'files': {'figure.pdf': 'figure.pdf'}})


def test_only_reviewed_png_preview_bytes_are_exported(tmp_path):
    name = 'docs/assets/figure02_workflow.png'
    source = tmp_path / 'preview.png'
    source.write_bytes((Path(__file__).resolve().parents[1] / name).read_bytes())
    config = {'files': {name: 'preview.png', 'configs/public_export.json': 'config.json'},
              'approved_binaries': {name: hashlib.sha256(source.read_bytes()).hexdigest()}}
    (tmp_path / 'config.json').write_text(json.dumps(config), encoding='utf-8')
    output = tmp_path / 'dist/public'
    module.export(tmp_path, output, config)
    assert (output / name).read_bytes() == source.read_bytes()
    assert module.verify(output)['manifest_verified']
    with pytest.raises(ValueError, match='unapproved binary'):
        module.export(tmp_path, tmp_path / 'dist/unreviewed', {'files': {name: 'preview.png'}})
    source.write_bytes(source.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='Binary not approved'):
        module.export(tmp_path, tmp_path / 'dist/changed', config)


def test_editable_binary_is_not_covered_by_pdf_approval(tmp_path):
    editable = tmp_path / 'layout.pptx'
    editable.write_bytes(b'PK\x03\x04\xff')
    assert module.privacy_findings({'layout.pptx': editable})


def test_git_checkout_rejects_unlisted_tracked_files_but_allows_local_outputs(tmp_path):
    (tmp_path / "source.txt").write_text("public")
    output = tmp_path / "dist/public"
    module.export(tmp_path, output, {"files": {"README.md": "source.txt"}})
    subprocess.run(["git", "init", str(output)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(output), "add", "README.md", "PUBLIC_FILES.json"], check=True)
    (output / "local_output.txt").write_text("invented local output")
    assert module.verify(output)["manifest_verified"]
    subprocess.run(["git", "-C", str(output), "add", "local_output.txt"], check=True)
    with pytest.raises(ValueError, match="Tracked files outside public manifest"):
        module.verify(output)


def test_refresh_cli_uses_public_paths_and_explicit_additions_and_removals(tmp_path):
    source = tmp_path / "author-notes.md"
    source.write_text("original public text", encoding="utf-8")
    (tmp_path / "old.md").write_text("retired", encoding="utf-8")
    config = {"files": {"README.md": "author-notes.md", "old.md": "old.md",
                        "configs/public_export.json": "config.json"}}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "dist/public"
    module.export(tmp_path, output, config)
    source.unlink()
    (output / "README.md").write_text("updated public text", encoding="utf-8")
    (output / "new.md").write_text("new public text", encoding="utf-8")
    (output / "unlisted.md").write_text("local only", encoding="utf-8")
    (output / "old.md").unlink()
    del config["files"]["old.md"]
    config["files"]["new.md"] = "absent-author-source.md"
    (output / "configs/public_export.json").write_text(json.dumps(config), encoding="utf-8")

    result = subprocess.run([sys.executable, module.__file__, "--refresh-manifest", str(output)],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["manifest_refreshed"] is True
    manifest = json.loads((output / "PUBLIC_FILES.json").read_text(encoding="utf-8"))
    assert set(manifest) == {"README.md", "new.md", "configs/public_export.json"}
    assert module.verify(output)["manifest_verified"] is True


@pytest.mark.parametrize("name,initial,changed,approval,reason", [
    ("README.md", b"public", b"ghp_" + b"a" * 30, None, "credential-like content"),
    ("figure.pdf", b"%PDF-1.4\nfixture\xff", b"%PDF-1.4\nchanged\xff", "approved_pdfs", "PDF not approved"),
    ("preview.png", b"\x89PNG\r\n\x1a\nfixture", b"\x89PNG\r\n\x1a\nchanged", "approved_binaries", "Binary not approved"),
])
def test_failed_refresh_preserves_previous_manifest(tmp_path, name, initial, changed, approval, reason):
    (tmp_path / name).write_bytes(initial)
    config = {"files": {name: name, "configs/public_export.json": "config.json"}}
    if approval:
        config[approval] = {name: hashlib.sha256(initial).hexdigest()}
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "dist/public"
    module.export(tmp_path, output, config)
    previous = (output / "PUBLIC_FILES.json").read_bytes()
    (output / name).write_bytes(changed)

    with pytest.raises(ValueError, match=reason):
        module.refresh_manifest(output)
    assert (output / "PUBLIC_FILES.json").read_bytes() == previous
