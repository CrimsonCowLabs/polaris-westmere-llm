import unittest

from compact_session import (CONTINUE, RECAP, compacted_request, compaction_request,
                             deltas, transcript)
from session_report import history_rewrites

# Captured from OpenCode 1.19.6 (deny-all permissions, context limit lowered so
# the second turn auto-compacts): the two turns as it sends them, and the
# <conversation> block of the compaction request it built from them.
TURN1_USER = {"role": "user",
              "content": '"Reply with one short sentence: what is 2+2? Do not use any tools."'}
TURN1_REPLY = {"role": "assistant", "content": "2+2 equals 4.",
               "reasoning_content": 'User says: "Reply with one short sentence: what is 2+2? '
                                    'Do not use any tools." So just answer.'}
TURN2_USER = {"role": "user",
              "content": '"Now reply with one short sentence: what is 3+3? Do not use any tools."'}
OPENCODE_CONVERSATION = (
    '[User]: "Reply with one short sentence: what is 2+2? Do not use any tools."\n\n'
    '[Assistant reasoning]: User says: "Reply with one short sentence: what is 2+2? '
    'Do not use any tools." So just answer.\n'
    '[Assistant]: 2+2 equals 4.\n\n'
    '[User]: "Now reply with one short sentence: what is 3+3? Do not use any tools."')

SYS = {"role": "system", "content": "You are OpenCode."}
TOOLS = [{"type": "function", "function": {"name": "read"}}]


def call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": args}}


def agent(*messages):
    return {"path": "/v1/chat/completions",
            "request": {"model": "gpt-oss-20b", "max_tokens": 8192, "tool_choice": "auto",
                        "stream": True, "tools": TOOLS, "messages": [SYS, *messages]}}


class Transcript(unittest.TestCase):
    def test_matches_what_opencode_puts_in_its_compaction_request(self):
        self.assertEqual(transcript([TURN1_USER, TURN1_REPLY, TURN2_USER]),
                         OPENCODE_CONVERSATION)

    def test_tool_calls_are_followed_by_their_results(self):
        msgs = [{"role": "assistant", "content": "",
                 "tool_calls": [call("a", "read", '{"filePath":"x.py"}'),
                                call("b", "bash", '{"command":"ls"}')]},
                {"role": "tool", "tool_call_id": "b", "content": "x.py"},
                {"role": "tool", "tool_call_id": "a", "content": "print(1)"}]
        self.assertEqual(transcript(msgs),
                         '[Assistant tool call]: read({"filePath":"x.py"})\n'
                         '[Tool result]: print(1)\n'
                         '[Assistant tool call]: bash({"command":"ls"})\n'
                         '[Tool result]: x.py')

    def test_long_tool_results_are_cut_at_2000_characters(self):
        msgs = [{"role": "assistant", "content": "", "tool_calls": [call("a", "read", "{}")]},
                {"role": "tool", "tool_call_id": "a", "content": "y" * 2001}]
        self.assertTrue(transcript(msgs).endswith(
            "[Tool result]: " + "y" * 2000 + "\n[truncated]"))


class Compaction(unittest.TestCase):
    def test_summary_request_has_no_tools_and_its_own_system_prompt(self):
        req = compaction_request(agent(TURN1_USER, TURN1_REPLY, TURN2_USER)["request"])
        self.assertNotIn("tools", req)
        system, user = req["messages"]
        self.assertTrue(system["content"].startswith("You are a context summarization agent."))
        self.assertTrue(user["content"].startswith(
            "Here is the conversation so far:\n\n<conversation>\n" + OPENCODE_CONVERSATION
            + "\n</conversation>\n\nCreate a new anchored summary"))
        self.assertTrue(user["content"].endswith(
            "- Do not mention the summary process or that context was compacted."))

    def test_compacted_request_keeps_system_and_tools_and_replaces_the_turns(self):
        before = agent(TURN1_USER, TURN1_REPLY, TURN2_USER)["request"]
        req = compacted_request(before, "## Objective\n- add 3+3")
        self.assertEqual(req["tools"], TOOLS)
        self.assertEqual(req["messages"], [
            SYS, {"role": "user", "content": RECAP},
            {"role": "assistant", "content": "## Objective\n- add 3+3"},
            {"role": "user", "content": CONTINUE}])

    def test_a_session_spliced_from_these_requests_shows_the_rewrite(self):
        before = agent(TURN1_USER, TURN1_REPLY, TURN2_USER)
        summarize = {"path": before["path"], "request": compaction_request(before["request"])}
        after = {"path": before["path"],
                 "request": compacted_request(before["request"], "## Objective")}
        self.assertEqual(history_rewrites([agent(TURN1_USER), before, summarize, after]),
                         [{"index": 4, "shared": 1, "previous": 4}])


class Deltas(unittest.TestCase):
    def test_messages_each_request_appended_to_the_one_before(self):
        a = {"role": "assistant", "content": "ok"}
        t = {"role": "tool", "tool_call_id": "a", "content": "ran"}
        self.assertEqual(deltas([agent(TURN1_USER), agent(TURN1_USER, a),
                                 agent(TURN1_USER, a, t)]), [[a], [t]])

    def test_refuses_a_session_that_rewrites_history(self):
        with self.assertRaises(ValueError):
            deltas([agent(TURN1_USER), agent(TURN2_USER)])


if __name__ == "__main__":
    unittest.main()
