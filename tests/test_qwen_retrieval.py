import pytest

from afs.cli import build_parser
from afs.context_layout import scaffold_v2
from afs.project_registry import ProjectRegistry
from afs.qwen_retrieval import QwenRetrieval
from afs.schema import AFSConfig, SensitivityConfig
from afs.search_service import ScopedSearchRequest, search_scoped


@pytest.fixture(autouse=True)
def isolate_shortlist_worker(monkeypatch):
    monkeypatch.setenv("AFS_QWEN_WORKER", "0")


@pytest.mark.parametrize("semantic", [False, True])
def test_local_search_boundary_and_reuse(tmp_path, monkeypatch, semantic):
    root = tmp_path / ".context"
    scaffold_v2(root)
    registry = ProjectRegistry(root)
    project = tmp_path / "project"
    outsider = tmp_path / "other"
    for folder in (project, outsider):
        folder.mkdir()
        registry.register(folder)
    (outsider / "private.md").write_text("signal private_canary")
    for name in ("noexport", "noembed", "noindex", "first", "target"):
        (project / f"{name}.md").write_text(f"signal {name}_canary " * 100)
    config = AFSConfig(
        sensitivity=SensitivityConfig(
            never_index=["noindex.md"], never_embed=["noembed.md"], never_export=["noexport.md"]
        )
    )
    search_scoped(ScopedSearchRequest(root, project, "signal"), config=config)
    current = root / ".afs/search/CURRENT"
    generation = current.read_bytes()
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("provider discovery or external embedding attempted")

    class Encoder:
        def __init__(self, folder, *, compact=False):
            self.folder = folder

        def vector(self, text):
            calls.append(text)
            return [1.0] + [0.0] * 1023

        def relevance(self, query, document):
            calls.append(document)
            return 0.95 if "target_canary" in document else 0.15

    monkeypatch.setattr("afs.qwen_retrieval._Encoder", Encoder)
    monkeypatch.setattr("afs.embeddings.create_embed_fn", forbidden)
    monkeypatch.setattr("afs.embeddings.select_auto_embedding_provider", forbidden)
    monkeypatch.setattr("afs.hybrid_search.create_embed_fn", forbidden)
    request = ScopedSearchRequest(root, project, "signal", local_qwen=True, semantic=semantic)
    result = search_scoped(request, config=config)
    assert result.rebuilt
    assert not search_scoped(request, config=config).rebuilt
    assert current.read_bytes() == generation
    assert result.index_root.name == ("search-qwen-full" if semantic else "search-qwen")
    assert [h.relative_path for h in result.response.results] == ["target.md", "first.md"]
    assert result.response.results[0].signals["qwen_reranker"]["score"] == 0.95
    assert "qwen_reranker" in result.response.results[0].signals
    assert any("Instruct:" in text for text in calls)
    for word in ("noembed", "noexport", "noindex", "private"):
        assert all(word + "_canary" not in text for text in calls)


def test_missing_models_never_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("AFS_QWEN_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="Missing local Qwen file"):
        QwenRetrieval().query_vector("missing")
    assert QwenRetrieval().rank("empty", [], 5, indexed=False) == []


@pytest.mark.parametrize(
    "options",
    [
        {"limit": 11},
        {"mode": "symbol"},
        {"embedding_provider": "auto"},
        {"embedding_model": "custom"},
    ],
)
def test_invalid_options_before_io(tmp_path, options):
    with pytest.raises(ValueError):
        ScopedSearchRequest(tmp_path, tmp_path, "test", local_qwen=True, **options)


def test_conflicting_cli_provider(tmp_path, monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["search", "test", "--local-qwen", "--provider", "gemini"])
    monkeypatch.setattr(
        "afs.cli.friendly._manager_context", lambda args: (None, tmp_path, tmp_path)
    )
    with pytest.raises(ValueError, match="--provider"):
        args.func(args)


def test_no_linklike_index(tmp_path):
    context = tmp_path / ".context"
    (context / ".afs").mkdir(parents=True)
    project = tmp_path / "project"
    project.mkdir()
    (context / ".afs/search-qwen").symlink_to(project, target_is_directory=True)
    with pytest.raises(ValueError):
        search_scoped(
            ScopedSearchRequest(context, project, "test", local_qwen=True), config=AFSConfig()
        )
    assert not list(project.iterdir())


def test_files_reuses_shortlist_without_loading_models(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    root = tmp_path / ".context"
    for name in ("one", "two"):
        (project / f"{name}.md").write_text("keyword payload " * 400)
    monkeypatch.setenv("AFS_QWEN_ROOT", str(tmp_path / "absent"))
    result = search_scoped(
        ScopedSearchRequest(root, project, "keyword", mode="files"), config=AFSConfig()
    )
    assert result.response.mode == "files"
    assert {hit.relative_path for hit in result.response.results} == {"one.md", "two.md"}
    assert len(result.response.results) == 2
    assert result.index_root.name == "search-qwen"
    with pytest.raises(ValueError, match="keyword search only"):
        ScopedSearchRequest(root, project, "keyword", mode="files", semantic=True)


def test_non_finite_reranking_is_rejected(tmp_path, monkeypatch):
    from afs.hybrid_search import HybridSearchHit

    hit = HybridSearchHit("one", 1, "a", "a", "common", None, "x", 0, 1, 1)
    model = QwenRetrieval()
    monkeypatch.setitem(
        model.__dict__, "reranker", type("Bad", (), {"relevance": lambda *args: float("nan")})()
    )
    with pytest.raises(ValueError, match="Invalid Qwen relevance"):
        model.rank("x", [hit], 1, indexed=True)


def test_device_selection(monkeypatch):
    from types import SimpleNamespace

    from afs.qwen_retrieval import _device

    mx = SimpleNamespace(cpu="cpu", gpu="gpu", is_available=lambda _: True)
    monkeypatch.delenv("AFS_QWEN_DEVICE", raising=False)
    assert _device(mx) == "gpu"
    monkeypatch.setenv("AFS_QWEN_DEVICE", "cpu")
    assert _device(mx) == "cpu"
    mx.is_available = lambda _: False
    monkeypatch.setenv("AFS_QWEN_DEVICE", "auto")
    assert _device(mx) == "cpu"
    monkeypatch.setenv("AFS_QWEN_DEVICE", "gpu")
    with pytest.raises(RuntimeError, match="GPU"):
        _device(mx)
    monkeypatch.setenv("AFS_QWEN_DEVICE", "cuda")
    with pytest.raises(ValueError, match="AFS_QWEN_DEVICE"):
        _device(mx)


@pytest.mark.parametrize(("compact", "bits"), [(False, 8), (True, 4)])
def test_int8_is_scoped_to_compact_worker(tmp_path, compact, bits):
    import json

    from afs.qwen_retrieval import _Encoder

    for name in ("model.safetensors", "tokenizer.json"):
        (tmp_path / name).touch()
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "qwen3", "hidden_size": 1024, "tie_word_embeddings": True,
        "quantization": {"bits": bits, "group_size": 64, "mode": "affine"},
    }))
    with pytest.raises(ValueError, match="supported"):
        _Encoder(tmp_path, compact=compact)
