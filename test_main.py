import os
import types

# Set a dummy key BEFORE importing main, so tests never use your real Groq key
os.environ.setdefault("GROQ_API_KEY", "test-key")

import git
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main

api = TestClient(main.app)


# ---------- fakes: no internet, no Groq, no model download ----------

class FakeEmbedder:
    def encode(self, text):
        if isinstance(text, str):
            return np.array([0.1, 0.2, 0.3])
        return np.array([[0.1, 0.2, 0.3]] * len(text))


class FakeGroq:
    def __init__(self, reply="FAKE ANSWER"):
        self.reply = reply
        self.calls = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        message = types.SimpleNamespace(content=self.reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


@pytest.fixture
def fake_ai(monkeypatch):
    fake = FakeGroq()
    monkeypatch.setattr(main, "client", fake)
    monkeypatch.setattr(main, "embedding_model", FakeEmbedder())
    return fake


def fake_repo(monkeypatch, files):
    """Pretend to clone a GitHub repo containing the given {filename: content}."""
    def fake_clone(url, path):
        for name, content in files.items():
            full = os.path.join(path, name)
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w") as f:
                f.write(content)
    monkeypatch.setattr(main.git.Repo, "clone_from", fake_clone)


# ---------- helper functions ----------

@pytest.mark.parametrize("path", [
    "package-lock.json",
    "frontend/package-lock.json",
    "yarn.lock",
    "logo.png",
    "assets/photo.JPG",
    "favicon.ico",
    "docs/spec.pdf",
    ".gitignore",
])
def test_is_noise_true_for_junk_files(path):
    assert main.is_noise(path) is True


@pytest.mark.parametrize("path", [
    "main.py",
    "README.md",
    "src/App.js",
    "requirements.txt",
    "package.json",
])
def test_is_noise_false_for_real_code(path):
    assert main.is_noise(path) is False


@pytest.mark.parametrize("path", [
    "main.py",
    "README.md",
    "frontend/package.json",
    "docs/readme.md",
])
def test_file_priority_key_files_come_first(path):
    assert main.file_priority(path) == 0


def test_file_priority_normal_files_are_lower():
    assert main.file_priority("src/utils.py") == 1


def test_build_summary_puts_high_priority_first():
    parts = [(1, "low"), (0, "high")]
    assert main.build_summary(parts) == "highlow"


def test_build_summary_respects_custom_limit():
    assert len(main.build_summary([(0, "a" * 50)], limit=10)) == 10


def test_build_summary_default_limit_is_12000():
    assert len(main.build_summary([(0, "x" * 20000)])) == 12000


def test_build_summary_empty():
    assert main.build_summary([]) == ""


# ---------- GET / ----------

def test_root_is_running():
    res = api.get("/")
    assert res.status_code == 200
    assert res.json() == {"message": "AI Code Assistant is running"}


# ---------- POST /analyze ----------

def test_analyze_returns_summary(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {
        "main.py": "print('hello')",
        "README.md": "# Fake project",
        "notes.txt": "some notes",
        "package-lock.json": "{}",
        "logo.png": "not really a png",
        ".hidden/secret.txt": "should be skipped",
    })
    res = api.post("/analyze", json={"github_url": "https://github.com/someone/fake-repo"})
    assert res.status_code == 200
    body = res.json()
    assert body["repo_id"] == "fake-repo"
    assert body["total_files"] == 5  # hidden folder is skipped
    assert body["ai_analysis"] == "FAKE ANSWER"

    prompt = fake_ai.calls[0]["messages"][1]["content"]
    assert "--- main.py ---" in prompt
    assert "--- README.md ---" in prompt
    assert "package-lock.json" not in prompt  # noise is kept out of the LLM prompt
    assert "logo.png" not in prompt
    # key files are listed before ordinary files
    assert prompt.index("--- main.py ---") < prompt.index("--- notes.txt ---")


def test_analyze_tells_model_not_to_invent_things(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"main.py": "x = 1"})
    api.post("/analyze", json={"github_url": "https://github.com/someone/guard-repo"})
    system_prompt = fake_ai.calls[0]["messages"][0]["content"]
    assert "ONLY" in system_prompt
    assert "Never invent" in system_prompt


def test_analyze_splits_big_files_into_chunks(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"big.py": "x = 1\n" * 500})  # 3000 characters
    api.post("/analyze", json={"github_url": "https://github.com/someone/chunk-repo"})
    collection = main.chroma_client.get_collection(name="chunk-repo")
    assert collection.count() == 3  # 1000 characters per chunk


def test_analyze_does_not_index_noise_files(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {
        "main.py": "x = 1",
        "package-lock.json": "{}",
        "logo.png": "binary",
    })
    api.post("/analyze", json={"github_url": "https://github.com/someone/noise-repo"})
    collection = main.chroma_client.get_collection(name="noise-repo")
    assert collection.count() == 1


def test_analyze_twice_replaces_the_old_index(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"main.py": "x = 1\n" * 500})
    url = {"github_url": "https://github.com/someone/again-repo"}
    api.post("/analyze", json=url)
    api.post("/analyze", json=url)
    collection = main.chroma_client.get_collection(name="again-repo")
    assert collection.count() == 3  # not 6


def test_analyze_bad_clone_returns_400(monkeypatch, fake_ai):
    def boom(url, path):
        raise git.exc.GitCommandError("clone", 128)
    monkeypatch.setattr(main.git.Repo, "clone_from", boom)
    res = api.post("/analyze", json={"github_url": "https://github.com/nobody/does-not-exist"})
    assert res.status_code == 400
    assert "Git clone failed" in res.json()["detail"]


def test_analyze_llm_failure_returns_500(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"main.py": "x = 1"})

    def boom(**kwargs):
        raise RuntimeError("model gone")

    fake_ai.chat.completions.create = boom
    res = api.post("/analyze", json={"github_url": "https://github.com/someone/llm-fail-repo"})
    assert res.status_code == 500
    assert "model gone" in res.json()["detail"]


def test_analyze_requires_a_url():
    assert api.post("/analyze", json={}).status_code == 422


# ---------- POST /ask ----------

def test_ask_answers_and_lists_each_file_once(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"main.py": "x = 1\n" * 500})
    api.post("/analyze", json={"github_url": "https://github.com/someone/ask-repo"})

    res = api.post("/ask", json={"question": "What is x?", "repo_id": "ask-repo"})
    assert res.status_code == 200
    body = res.json()
    assert body["question"] == "What is x?"
    assert body["answer"] == "FAKE ANSWER"
    assert body["relevant_files"] == ["main.py"]  # 3 chunks, but the file is listed once

    messages = fake_ai.calls[-1]["messages"]
    assert "--- main.py ---" in messages[1]["content"]
    assert "What is x?" in messages[1]["content"]
    assert "ONLY" in messages[0]["content"]  # the "don't make things up" rule is still there


def test_ask_unknown_repo_returns_500(fake_ai):
    res = api.post("/ask", json={"question": "hi", "repo_id": "never-analyzed-repo"})
    assert res.status_code == 500
    assert "Error" in res.json()["detail"]


def test_ask_requires_both_fields():
    assert api.post("/ask", json={"question": "hi"}).status_code == 422
    assert api.post("/ask", json={"repo_id": "abc"}).status_code == 422


def test_analyze_notes_when_output_is_cut_off(monkeypatch, fake_ai):
    fake_repo(monkeypatch, {"main.py": "x = 1"})

    def cut_off(**kwargs):
        message = types.SimpleNamespace(content="partial text")
        choice = types.SimpleNamespace(message=message, finish_reason="length")
        return types.SimpleNamespace(choices=[choice])

    fake_ai.chat.completions.create = cut_off
    res = api.post("/analyze", json={"github_url": "https://github.com/someone/cut-repo"})
    assert res.status_code == 200
    assert "cut off" in res.json()["ai_analysis"]
