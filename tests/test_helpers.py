from app.data.data import supports_tools
from app.rag.rag_search import _tokenize
from app.tools.tools import is_tool_supported


def test_tokenize_lowercases_and_splits_words():
    assert _tokenize("Hello, World! RAG-search 2026") == ["hello", "world", "rag", "search", "2026"]


def test_tokenize_handles_empty_and_none():
    assert _tokenize("") == []
    assert _tokenize(None) == []


def test_is_tool_supported():
    some_supported = next(iter(supports_tools))
    assert is_tool_supported(some_supported)
    assert not is_tool_supported("definitely-not-a-model")
