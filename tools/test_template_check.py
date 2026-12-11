import unittest

from template_check import check, compare, missing_features

# Hand-written in Harmony's shape: a system header without tools, and the same
# with a tool namespace, one tool call and its result.
STOCK = ("<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\n"
         "Knowledge cutoff: 2024-06\nCurrent date: 2026-12-10\n\nReasoning: high\n\n"
         "# Valid channels: analysis, commentary, final.<|end|>")
FULL = STOCK.replace("<|end|>", "\n\nnamespace functions {\n} // namespace functions<|end|>"
                     "<|start|>assistant to=functions.read<|channel|>commentary json<|message|>{}"
                     "<|call|><|start|>functions.read to=assistant<|channel|>commentary"
                     "<|message|>\"x\"<|end|>", 1)


class Compare(unittest.TestCase):
    def test_byte_identical_renders(self):
        self.assertEqual(compare(STOCK, STOCK), ("identical", []))

    def test_only_the_date_line_differs(self):
        other = STOCK.replace("2026-12-10", "2026-12-11")
        self.assertEqual(compare(STOCK, other), ("date-only", []))

    def test_any_other_difference_is_reported(self):
        other = STOCK.replace("Reasoning: high", "Reasoning: medium")
        verdict, diff = compare(STOCK, other)
        self.assertEqual(verdict, "different")
        self.assertIn("-Reasoning: high", diff)
        self.assertIn("+Reasoning: medium", diff)

    def test_only_the_header_date_line_is_masked(self):
        a = STOCK + "\nCurrent date: 1999-01-01"
        b = STOCK + "\nCurrent date: 1999-01-02"
        self.assertEqual(compare(a, b)[0], "different")

    def test_dropping_the_date_line_is_a_difference(self):
        other = STOCK.replace("Current date: 2026-12-10\n", "")
        self.assertEqual(compare(STOCK, other)[0], "different")


class Features(unittest.TestCase):
    def test_a_render_without_tools_reports_them_missing(self):
        self.assertEqual(missing_features(STOCK), ["tools", "tool call", "tool result"])

    def test_reasoning_level_must_be_the_requested_one(self):
        medium = STOCK.replace("Reasoning: high", "Reasoning: medium")
        self.assertIn("reasoning level", missing_features(medium))
        self.assertNotIn("reasoning level", missing_features(STOCK))


class Check(unittest.TestCase):
    def test_renders_meeting_the_expectation_pass(self):
        self.assertEqual(check({"a": FULL, "b": FULL}, "identical"), [])
        self.assertEqual(check({"a": FULL, "b": FULL.replace("12-10", "12-11")}, "date-only"), [])

    def test_a_date_change_fails_an_identical_expectation(self):
        failures = check({"a": FULL, "b": FULL.replace("12-10", "12-11")}, "identical")
        self.assertEqual(failures, ["a vs b: date-only, expected identical"])

    def test_identical_renders_fail_a_date_only_expectation(self):
        # date-only means the date really moved, e.g. stock on two different dates
        self.assertEqual(check({"a": FULL, "b": FULL}, "date-only"),
                         ["a vs b: identical, expected date-only"])

    def test_fewer_than_two_renders_is_not_a_comparison(self):
        with self.assertRaises(ValueError):
            check({"a": FULL}, "identical")

    def test_missing_features_fail(self):
        self.assertEqual(check({"a": STOCK, "b": STOCK}, "identical"),
                         ["a: missing tools, tool call, tool result",
                          "b: missing tools, tool call, tool result"])
