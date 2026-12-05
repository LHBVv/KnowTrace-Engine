import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kb_agent.llm.structured_output import schema_response_format


class StructuredOutputTests(unittest.TestCase):
    def test_runtime_wrapper_and_independent_schema_copy(self):
        schema = {"type": "object", "properties": {"value": {"enum": ["allowed"]}}}
        fmt = schema_response_format(schema, "fixture")
        self.assertNotIn("schema", fmt)
        self.assertEqual(fmt["json_schema"]["schema"], schema)
        schema["properties"]["value"]["enum"].append("mutated")
        self.assertEqual(fmt["json_schema"]["schema"]["properties"]["value"]["enum"], ["allowed"])

    def test_payload_uses_named_strict_schema(self):
        schema = {"type": "object", "additionalProperties": False, "properties": {}}
        payload = {"response_format": schema_response_format(schema, "synthetic_answer")}
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], schema)
        self.assertEqual(payload["response_format"]["json_schema"]["name"], "synthetic_answer")
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])


if __name__ == "__main__":
    unittest.main()
