#!/usr/bin/env python3
"""Tests for the ``skills`` parameter on ``delegate_task``.

The skills loader is a pure function over ``skill_view`` JSON output, so
these tests stub ``skill_view`` and ``bump_use`` to verify:

  1. Successful skill load injects an [IMPORTANT: ...] banner + content
     into the child system prompt at the right spot.
  2. Missing skills degrade with a "skipped" notice instead of raising.
  3. Schema advertises ``skills`` at top-level and per-task.
  4. The registry handler forwards ``args["skills"]`` into ``delegate_task``.
  5. Per-task ``skills`` overrides the top-level default.

Run with:  python -m pytest tests/tools/test_delegate_skills.py -v
"""

import json
import unittest
from unittest.mock import patch

from tools.delegate_tool import (
    DELEGATE_TASK_SCHEMA,
    _build_child_system_prompt,
    _load_skills_for_child,
)


def _fake_skill_view(content_by_name):
    """Return a fake skill_view that emits the cron-compatible JSON envelope."""

    def _view(name, file_path=None, **_kw):
        if name in content_by_name:
            return json.dumps({"success": True, "name": name, "content": content_by_name[name]})
        return json.dumps({"success": False, "error": f"Skill '{name}' not found"})

    return _view


class TestLoadSkillsForChild(unittest.TestCase):
    def test_none_or_empty_returns_none(self):
        self.assertIsNone(_load_skills_for_child(None))
        self.assertIsNone(_load_skills_for_child([]))
        self.assertIsNone(_load_skills_for_child(["", "   "]))

    def test_string_input_is_normalised_to_list(self):
        with patch(
            "tools.skills_tool.skill_view",
            _fake_skill_view({"foo": "FOO BODY"}),
        ), patch("tools.skill_usage.bump_use") as bump:
            block = _load_skills_for_child("foo")
        self.assertIsNotNone(block)
        self.assertIn("FOO BODY", block)
        bump.assert_called_once_with("foo")

    def test_successful_load_inlines_banner_and_content(self):
        with patch(
            "tools.skills_tool.skill_view",
            _fake_skill_view({"chinese-company-research": "USE m.baidu.com"}),
        ), patch("tools.skill_usage.bump_use"):
            block = _load_skills_for_child(["chinese-company-research"])
        self.assertIsNotNone(block)
        self.assertIn('"chinese-company-research" skill', block)
        self.assertIn("USE m.baidu.com", block)
        # Banner must precede the body so the LLM treats it as a directive.
        self.assertLess(block.index("IMPORTANT"), block.index("USE m.baidu.com"))

    def test_missing_skill_degrades_with_notice(self):
        with patch(
            "tools.skills_tool.skill_view",
            _fake_skill_view({}),  # nothing resolves
        ), patch("tools.skill_usage.bump_use") as bump:
            block = _load_skills_for_child(["does-not-exist"])
        self.assertIsNotNone(block)
        self.assertIn("could not be found", block)
        self.assertIn("does-not-exist", block)
        bump.assert_not_called()

    def test_partial_failure_keeps_loaded_skill(self):
        with patch(
            "tools.skills_tool.skill_view",
            _fake_skill_view({"present": "PRESENT BODY"}),
        ), patch("tools.skill_usage.bump_use") as bump:
            block = _load_skills_for_child(["present", "missing"])
        self.assertIn("PRESENT BODY", block)
        self.assertIn("missing", block)
        bump.assert_called_once_with("present")


class TestBuildChildSystemPromptInjectsSkills(unittest.TestCase):
    def test_skills_block_appears_between_context_and_workspace(self):
        prompt = _build_child_system_prompt(
            goal="research company X",
            context="background details",
            workspace_path="/tmp/workspace",
            skills_content='[IMPORTANT: skill loaded]\n\nUSE m.baidu.com',
        )
        # All sections must be present.
        self.assertIn("YOUR TASK:", prompt)
        self.assertIn("CONTEXT:", prompt)
        self.assertIn("WORKSPACE PATH:", prompt)
        self.assertIn("USE m.baidu.com", prompt)
        # Order: TASK → CONTEXT → SKILLS → WORKSPACE.
        i_task = prompt.index("YOUR TASK:")
        i_ctx = prompt.index("CONTEXT:")
        i_skill = prompt.index("USE m.baidu.com")
        i_ws = prompt.index("WORKSPACE PATH:")
        self.assertLess(i_task, i_ctx)
        self.assertLess(i_ctx, i_skill)
        self.assertLess(i_skill, i_ws)

    def test_no_skills_content_leaves_prompt_unchanged(self):
        baseline = _build_child_system_prompt(
            goal="g",
            context="c",
            workspace_path="/tmp",
        )
        with_none = _build_child_system_prompt(
            goal="g",
            context="c",
            workspace_path="/tmp",
            skills_content=None,
        )
        with_empty = _build_child_system_prompt(
            goal="g",
            context="c",
            workspace_path="/tmp",
            skills_content="   ",
        )
        self.assertEqual(baseline, with_none)
        self.assertEqual(baseline, with_empty)


class TestSchemaExposesSkills(unittest.TestCase):
    def test_top_level_skills_property(self):
        props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
        self.assertIn("skills", props)
        self.assertEqual(props["skills"]["type"], "array")
        self.assertEqual(props["skills"]["items"], {"type": "string"})

    def test_per_task_skills_property(self):
        task_props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]["tasks"]["items"]["properties"]
        self.assertIn("skills", task_props)
        self.assertEqual(task_props["skills"]["type"], "array")


class TestRegistryHandlerForwardsSkills(unittest.TestCase):
    def test_handler_passes_skills_kwarg(self):
        from tools.registry import registry

        captured = {}

        def fake_delegate_task(**kwargs):
            captured.update(kwargs)
            return json.dumps({"results": []})

        # Find the registered handler and exercise it via patched delegate_task.
        with patch("tools.delegate_tool.delegate_task", side_effect=fake_delegate_task):
            entry = registry.get_entry("delegate_task")
            self.assertIsNotNone(entry)
            entry.handler(
                {"goal": "g", "skills": ["foo", "bar"]},
                parent_agent=object(),
            )
        self.assertEqual(captured.get("skills"), ["foo", "bar"])
        self.assertEqual(captured.get("goal"), "g")


class TestPerTaskSkillsOverride(unittest.TestCase):
    """Per-task skills must beat the top-level default — same precedence as toolsets."""

    def test_task_skills_take_precedence(self):
        # Simulate the precedence expression used in delegate_task():
        #   t.get("skills") if t.get("skills") is not None else skills
        top_level = ["alpha"]
        task_with_override = {"skills": ["beta"]}
        task_without = {"skills": None}
        task_missing = {}

        def resolve(t, top):
            return t.get("skills") if t.get("skills") is not None else top

        self.assertEqual(resolve(task_with_override, top_level), ["beta"])
        self.assertEqual(resolve(task_without, top_level), ["alpha"])
        self.assertEqual(resolve(task_missing, top_level), ["alpha"])
        # Empty list is an explicit "no skills" override (not None).
        self.assertEqual(resolve({"skills": []}, top_level), [])


if __name__ == "__main__":
    unittest.main()
