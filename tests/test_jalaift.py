"""
tests/test_jalaift.py
---------------------
Basic tests for JALAIFT core systems.
Run with: pytest tests/
"""

import sys
sys.path.insert(0, "..")

import pytest
from jalaift import JALAIFTBase, MemoryManager, PluginManager
from jalaift.plugins.plugin_manager import TrimPlugin, LengthLimitPlugin, JALAIFTPlugin
from jalaift.training.pipeline import Dataset, TrainingPipeline
from jalaift.chat.chat_interface import ChatInterface, Session


# ─── Fixture: Minimal AI ─────────────────────────────────────────────────────

class DummyAI(JALAIFTBase):
    def infer(self, prompt, context):
        return f"RESPONSE:{prompt}"


@pytest.fixture
def ai():
    return DummyAI(name="TestBot")


# ─── Core ─────────────────────────────────────────────────────────────────────

class TestJALAIFTBase:

    def test_instantiation(self, ai):
        assert ai.name == "TestBot"
        assert ai.memory is not None
        assert ai.plugins is not None

    def test_respond_basic(self, ai):
        response = ai.respond("Hello")
        assert response == "RESPONSE:Hello"

    def test_respond_saves_to_memory(self, ai):
        ai.respond("Test message")
        ctx = ai.memory.get_context()
        assert any(m["role"] == "user" and "Test message" in m["content"] for m in ctx)

    def test_before_infer_hook(self, ai):
        @ai.before_infer
        def upper(p):
            return p.upper()

        response = ai.respond("hello")
        assert "HELLO" in response

    def test_after_infer_hook(self, ai):
        @ai.after_infer
        def append(p, r):
            return r + "!"

        response = ai.respond("hello")
        assert response.endswith("!")

    def test_reset_clears_memory(self, ai):
        ai.respond("remember this")
        ai.reset()
        assert len(ai.memory.short_term) == 0

    def test_info_returns_dict(self, ai):
        info = ai.info()
        assert "name" in info
        assert info["name"] == "TestBot"


# ─── Memory ──────────────────────────────────────────────────────────────────

class TestMemoryManager:

    def test_add_and_get_context(self):
        mem = MemoryManager(max_short_term=5)
        mem.add("user", "Hello")
        mem.add("assistant", "Hi!")
        ctx = mem.get_context()
        assert len(ctx) == 2
        assert ctx[0]["role"] == "user"

    def test_short_term_eviction(self):
        mem = MemoryManager(max_short_term=2)
        mem.add("user", "msg1")
        mem.add("user", "msg2")
        mem.add("user", "msg3")
        ctx = mem.get_context()
        assert len(ctx) == 2
        assert ctx[0]["content"] == "msg2"

    def test_long_term_remember(self):
        mem = MemoryManager()
        mem.remember("Important fact.")
        assert len(mem.long_term) == 1

    def test_export_and_load(self):
        mem = MemoryManager()
        mem.add("user", "Test")
        snapshot = mem.export()
        mem2 = MemoryManager()
        mem2.load(snapshot)
        assert len(mem2.short_term) == 1

    def test_clear(self):
        mem = MemoryManager()
        mem.add("user", "Test")
        mem.clear()
        assert len(mem.short_term) == 0


# ─── Plugins ─────────────────────────────────────────────────────────────────

class TestPluginManager:

    def test_register_and_run(self):
        pm = PluginManager()
        pm.register(TrimPlugin())
        result = pm.run_input_plugins("  hello  ")
        assert result == "hello"

    def test_plugin_order_by_priority(self):
        results = []

        class P1(JALAIFTPlugin):
            name = "p1"; plugin_type = "input"; priority = 10
            def process(self, text):
                results.append("p1")
                return text

        class P2(JALAIFTPlugin):
            name = "p2"; plugin_type = "input"; priority = 1
            def process(self, text):
                results.append("p2")
                return text

        pm = PluginManager()
        pm.register(P1())
        pm.register(P2())
        pm.run_input_plugins("test")
        assert results == ["p2", "p1"]

    def test_length_limit(self):
        pm = PluginManager()
        pm.register(LengthLimitPlugin(max_chars=10))
        result = pm.run_input_plugins("this is a very long prompt that should be cut")
        assert len(result) <= 10 + len("... [truncated]")

    def test_disable_plugin(self):
        pm = PluginManager()
        pm.register(TrimPlugin())
        pm.disable("trim")
        result = pm.run_input_plugins("  hello  ")
        assert result == "  hello  "


# ─── Training Pipeline ───────────────────────────────────────────────────────

class TestTrainingPipeline:

    def test_dataset_from_pairs(self):
        ds = Dataset.from_pairs(["a", "b"], ["x", "y"])
        assert len(ds) == 2

    def test_dataset_split(self):
        ds = Dataset(list(range(100)))
        train, val, test = ds.split(0.8, 0.1, 0.1)
        assert len(train) == 80
        assert len(val) == 10
        assert len(test) == 10

    def test_pipeline_runs_stages(self):
        results = []

        def stage_a(data, **kw):
            results.append("a")
            return data

        def stage_b(data, **kw):
            results.append("b")
            return data

        pipeline = TrainingPipeline()
        pipeline.add_stage("a", stage_a)
        pipeline.add_stage("b", stage_b)
        pipeline.run("input")
        assert results == ["a", "b"]

    def test_pipeline_stage_disabled(self):
        results = []

        def stage(data, **kw):
            results.append("ran")
            return data

        pipeline = TrainingPipeline()
        pipeline.add_stage("s", stage)
        pipeline.disable_stage("s")
        pipeline.run("input")
        assert results == []


# ─── Chat ────────────────────────────────────────────────────────────────────

class TestChatInterface:

    def test_send_returns_response(self, ai):
        chat = ChatInterface(ai=ai)
        response = chat.send("Hello")
        assert response == "RESPONSE:Hello"

    def test_session_records_turns(self, ai):
        chat = ChatInterface(ai=ai)
        chat.send("Hello")
        assert len(chat.session) == 2  # user + assistant

    def test_multi_turn(self, ai):
        chat = ChatInterface(ai=ai)
        responses = chat.multi_turn(["a", "b", "c"])
        assert len(responses) == 3

    def test_on_message_callback(self, ai):
        captured = []
        chat = ChatInterface(ai=ai, on_message=lambda u, r: captured.append((u, r)))
        chat.send("Hi")
        assert captured[0][0] == "Hi"
        assert "RESPONSE" in captured[0][1]
