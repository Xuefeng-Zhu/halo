"""Offline checks for v5 phrasing and assistant output invariants."""

import ast
import importlib.util
import json
import re
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from specs import _parse_call_list, build_specs, render_row
from tool_library import ID_FIELDS, build_library

COUNTS = {"B1": 1350, "B2": 1200, "B3": 675, "B4": 675}


class SpecsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.specs = build_specs(COUNTS)
        cls.rows = [render_row(spec, spec["user_lines"], "dry") for spec in cls.specs]

    def test_generated_counts_and_text_contracts(self):
        self.assertEqual(Counter(row["bucket"] for row in self.rows), COUNTS)
        b2 = [spec for spec in self.specs if spec["bucket"] == "B2"]
        self.assertEqual(Counter(spec["case"] for spec in b2),
                         {"first": 480, "adjust": 300, "switch": 300, "parallel": 120})
        self.assertGreaterEqual(sum(any(isinstance(value, (list, dict)) for call in spec["calls"]
                                        for value in call["arguments"].values()) for spec in b2), 360)
        self.assertEqual(sum(any("\"" in value or "'" in value for call in spec["calls"]
                                 for value in call["arguments"].values() if isinstance(value, str))
                             for spec in b2), 120)
        lengths = Counter(len(spec["turns"]) for spec in b2)
        self.assertEqual(set(lengths), {3, 4, 5, 6})
        adjusted = set()
        history_sizes = set()
        for spec in b2:
            prior = [call for role, line in spec["turns"] if role == "assistant" and line.startswith("[")
                     for call in _parse_call_list(line)]
            history_sizes.add(len(prior))
            self.assertTrue(all(call not in prior for call in spec["calls"]))
            if spec["case"] == "adjust":
                old, new = prior[-1]["arguments"], spec["calls"][0]["arguments"]
                changes = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
                self.assertIn(len(changes), (1, 2))
                adjusted.add("added" if old.keys() < new.keys() else len(changes))
            if spec["case"] == "switch":
                self.assertNotEqual(prior[-1]["name"], spec["calls"][0]["name"])
            if spec["case"] == "first":
                self.assertRegex(spec["turns"][1][1], r"[?？]$")
        self.assertEqual(adjusted, {1, 2, "added"})
        self.assertEqual(history_sizes, {0, 1, 2})

        domains = defaultdict(set)
        sizes = set()
        kinds = set()
        fields = set()
        library = build_library()
        id_tools = 0
        names = set()
        for tool in library:
            function = tool["function"]
            names.add(function["name"])
            domains[tool["domain"]].add(tool["operation"])
            schema = function["parameters"]
            properties = schema["properties"]
            fields.update(properties)
            kinds.update(rule["type"] for rule in properties.values())
            sizes.add(len(properties))
            self.assertTrue(1 <= len(schema["required"]) <= 4)
            self.assertTrue(0 <= len(properties) - len(schema["required"]) <= 3)
            id_tools += bool(ID_FIELDS & properties.keys())
        self.assertEqual(len(names), len(library))
        for naming_pattern in (r"^[A-Z]\w+_[A-Z]", r"^[a-z]+_[a-z_]+$", r"^[a-z]+\.[a-z.]+$", r"^[a-z]+[A-Z]"):
            self.assertTrue(any(re.search(naming_pattern, name) for name in names))
        self.assertGreaterEqual(len(domains), 40)
        self.assertTrue(all(2 <= len(ops) <= 4 for ops in domains.values()))
        self.assertGreaterEqual(len(fields), 30)
        self.assertEqual(sizes, set(range(2, 8)))
        self.assertEqual(kinds, {"string", "integer", "number", "boolean", "array", "object"})
        self.assertLessEqual(id_tools / len(library), 0.4)

        controls = [spec for spec in self.specs if spec["bucket"] == "B4"]
        self.assertTrue(any(len(spec["tools"]) > 1 for spec in controls))
        for spec in controls:
            allowed = {tool["function"]["name"]: set(tool["function"]["parameters"]["required"])
                       for tool in spec["tools"]}
            self.assertTrue(all(set(call["arguments"]) == allowed[call["name"]] for call in spec["calls"]))
        native_invalid = [(spec, row) for spec, row in zip(self.specs, self.rows)
                          if spec.get("decision") == "invalid" and not spec["text"]]
        questions = 0
        for spec, row in native_invalid:
            answer = row["messages"][-1]["content"]
            value = spec["args"][spec["field"]]
            literal = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            self.assertIn(literal, answer)
            questions += answer.endswith(("?", "？"))
        self.assertLessEqual(abs(2 * questions - len(native_invalid)), 1)

        for spec, row in zip(self.specs, self.rows):
            if not spec["text"]:
                continue
            with self.subTest(row=spec["id"]):
                assistant = row["messages"][-1]
                self.assertIsNone(row["tools"])
                self.assertNotIn("tool_calls", assistant)
                answer = ast.parse(assistant["content"], mode="eval").body
                self.assertIsInstance(answer, ast.List)
                self.assertEqual(len(answer.elts), len(spec["calls"]) or 1)

    def test_renderer_rejects_changed_user_literal(self):
        spec = next(spec for spec in self.specs if spec["bucket"] == "B1" and spec["decision"] == "call")
        user = spec["user_lines"][0]
        changed = user.replace(spec["literals"][0][0], "unrelated replacement")
        with self.assertRaisesRegex(ValueError, "^missing_literal$"):
            render_row(spec, [changed], "dry")

    def test_renderer_rejects_applicable_refusal(self):
        spec = next(spec for spec in self.specs if spec.get("decision") == "refuse")
        with self.assertRaisesRegex(ValueError, "^bad_refusal_intent$"):
            render_row({**spec, "tools": [spec["intent"]]}, spec["user_lines"], "dry")

    def test_renderer_rejects_unknown_argument(self):
        spec = next(spec for spec in self.specs if spec["bucket"] == "B4")
        call, *others = spec["calls"]
        invalid = {**call, "arguments": {**call["arguments"], "fabricated": True}}
        with self.assertRaisesRegex(ValueError, "^schema_unknown$"):
            render_row({**spec, "calls": [invalid, *others]}, spec["user_lines"], "dry")

    def test_text_contract_omits_halo_tools_keyword(self):
        path = Path(__file__).resolve().parents[3] / "halo/data/conversation.py"
        module = importlib.util.spec_from_file_location("halo_conversation", path)
        conversation = importlib.util.module_from_spec(module)
        module.loader.exec_module(conversation)
        native = next(row for row in self.rows if row["tools"])
        text = next(row for row in self.rows if row["tools"] is None)
        self.assertEqual(conversation.chat_template_kwargs(text, False, "tools", None), {})
        self.assertEqual(conversation.chat_template_kwargs(native, False, "tools", None),
                         {"tools": json.loads(native["tools"])})


if __name__ == "__main__":
    unittest.main()
