import unittest

from checkpoint_log import divergence, lifecycle, parse, render

# Synthetic llama-server log lines in the format `-lv 4` prints at 0bc838c
# (journalctl -o cat). Made up, not copied from a journal: real ones can carry prompt text.
LAUNCH0 = "7.01.193.752 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0"
CREATED0 = ("7.07.914.341 I slot create_check: id  0 | task 0 | created context checkpoint "
            "1 of 32 (pos_min = 1000, pos_max = 3303, n_tokens = 3304, size = 3.002 MiB)")
RELEASE0 = ("8.06.270.098 I slot      release: id  0 | task 0 | stop processing: "
            "n_tokens = 5400, truncated = 0")
LAUNCH1 = "9.00.000.001 I slot launch_slot_: id  0 | task 40 | processing task, is_child = 0"


def trc(msg, task=40):
    return f"9.00.000.002 I slot create_check: id  0 | task {task} | {msg}"


class Parse(unittest.TestCase):
    def test_each_launched_task_is_one_request_with_its_created_checkpoints(self):
        reqs = parse([LAUNCH0, CREATED0, RELEASE0])
        self.assertEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["n"], 1)
        self.assertEqual(reqs[0]["task"], 0)
        self.assertEqual(reqs[0]["created"],
                         [{"n_tokens": 3304, "pos_min": 1000, "pos_max": 3303}])
        self.assertEqual(reqs[0]["end_tokens"], 5400)

    def test_removals_are_kept_with_their_kind_and_position(self):
        reqs = parse([LAUNCH0, CREATED0, RELEASE0, LAUNCH1,
                      trc("erasing old context checkpoint (pos_min = 1000, pos_max = 3303, "
                          "n_tokens = 3304, size = 3.002 MiB)"),
                      trc("erasing context checkpoint too close to a later one (pos_min = 2000, "
                          "pos_max = 4303, n_tokens = 4304, size = 3.002 MiB)"),
                      trc("superseding context checkpoint at n_tokens = 5396"),
                      trc("erased invalidated context checkpoint (pos_min = 3000, pos_max = 5303, "
                          "n_tokens = 5304, n_swa = 128, pos_next = 0, size = 3.002 MiB)")])
        self.assertEqual(reqs[0]["removed"], [])
        self.assertEqual(reqs[1]["removed"], [
            {"how": "cap", "n_tokens": 3304, "pos_min": 1000, "pos_max": 3303},
            {"how": "thinned", "n_tokens": 4304, "pos_min": 2000, "pos_max": 4303},
            {"how": "superseded", "n_tokens": 5396, "pos_min": None, "pos_max": None},
            {"how": "invalidated", "n_tokens": 5304, "pos_min": 3000, "pos_max": 5303}])

    def test_reuse_records_the_threshold_the_restored_checkpoint_and_cached_tokens(self):
        reqs = parse([LAUNCH0, CREATED0, RELEASE0, LAUNCH1,
                      "9.00.000.003 I srv    get_reuse: checking checkpoint with "
                      "[1000, 3303] against 3200...",
                      trc("restored context checkpoint (pos_min = 1000, pos_max = 3303, "
                          "n_tokens = 3304, n_past = 3304, size = 3.002 MiB)"),
                      trc("cached n_tokens = 3304, memory_seq_rm [3304, end)")])
        self.assertEqual(reqs[0]["cached"], None)
        self.assertEqual(reqs[1]["reuse_threshold"], 3200)
        self.assertEqual(reqs[1]["restored"],
                         {"n_tokens": 3304, "pos_min": 1000, "pos_max": 3303})
        self.assertEqual(reqs[1]["cached"], 3304)
        self.assertFalse(reqs[1]["full_reprocess"])

    def test_no_usable_checkpoint_is_a_full_reprocess(self):
        reqs = parse([LAUNCH1,
                      "9.00.000.003 I srv    get_reuse: checking checkpoint with "
                      "[9000, 11303] against 3200...",
                      trc("forcing full prompt re-processing due to lack of cache data "
                          "(likely due to SWA or hybrid/recurrent memory, see https://x)"),
                      trc("cached n_tokens = 0, memory_seq_rm [0, end)")])
        self.assertEqual((reqs[0]["restored"], reqs[0]["cached"], reqs[0]["full_reprocess"]),
                         (None, 0, True))

    def test_cached_is_the_first_batch_of_a_request_not_the_later_ones(self):
        # The line is logged before every prompt batch; only the first is the reuse.
        reqs = parse([LAUNCH1, trc("cached n_tokens = 500, memory_seq_rm [500, end)"),
                      trc("cached n_tokens = 2548, memory_seq_rm [2548, end)")])
        self.assertEqual(reqs[0]["cached"], 500)


def created(n_tokens, task):
    return trc(f"created context checkpoint 1 of 32 (pos_min = {n_tokens - 2304}, "
               f"pos_max = {n_tokens - 1}, n_tokens = {n_tokens}, size = 3.002 MiB)", task)


def launch(task):
    return f"9.00.000.001 I slot launch_slot_: id  0 | task {task} | processing task, is_child = 0"


class Lifecycle(unittest.TestCase):
    def test_each_checkpoint_with_the_request_that_made_it_and_the_one_that_dropped_it(self):
        reqs = parse([launch(0), created(3304, 0), created(5396, 0),
                      launch(7), created(5500, 7),
                      launch(9), trc("erasing old context checkpoint (pos_min = 1000, "
                                     "pos_max = 3303, n_tokens = 3304, size = 3.002 MiB)", 9)])
        self.assertEqual(
            [(c["n_tokens"], c["created"], c["removed"], c["how"]) for c in lifecycle(reqs)],
            [(3304, 1, 3, "cap"), (5396, 1, None, None), (5500, 2, None, None)])

    def test_a_recreated_position_is_a_new_checkpoint(self):
        reqs = parse([launch(0), created(3304, 0),
                      launch(7), trc("superseding context checkpoint at n_tokens = 3304", 7),
                      created(3304, 7)])
        self.assertEqual(
            [(c["n_tokens"], c["created"], c["removed"], c["how"]) for c in lifecycle(reqs)],
            [(3304, 1, 2, "superseded"), (3304, 2, None, None)])


def cap(n_tokens, task):
    return trc(f"erasing old context checkpoint (pos_min = {n_tokens - 2304}, "
               f"pos_max = {n_tokens - 1}, n_tokens = {n_tokens}, size = 3.002 MiB)", task)


SESSION = [launch(0), created(3304, 0), created(5396, 0),
           trc("cached n_tokens = 0, memory_seq_rm [0, end)", 0),
           launch(7), trc("cached n_tokens = 5400, memory_seq_rm [5400, end)", 7),
           cap(3304, 7), created(5500, 7),
           launch(9), cap(5396, 9), created(5600, 9),
           launch(11), "9.00.000.003 I srv    get_reuse: checking checkpoint with "
           "[3296, 5599] against 3374...",
           trc("forcing full prompt re-processing due to lack of cache data (x)", 11),
           trc("cached n_tokens = 0, memory_seq_rm [0, end)", 11)]


class Render(unittest.TestCase):
    def test_divergence_is_where_reuse_had_to_resume(self):
        # get_reuse(): threshold = pos_next - n_swa + 2, for a prompt with new tokens.
        self.assertEqual(divergence(parse(SESSION)[3], n_swa=128), 3500)
        self.assertIsNone(divergence(parse(SESSION)[1], n_swa=128))

    def test_one_row_per_request_with_what_it_held_afterwards(self):
        md = render(parse(SESSION), n_swa=128)
        self.assertIn("| 1 | 0 | 0 | 3304, 5396 | – | 2: 3304–5396 |", md)
        self.assertIn("| 2 | 7 | 5400 | 5500 | 3304 cap | 2: 5396–5500 |", md)
        self.assertIn("| 4 | 11 | 0 (full re-prefill) | – | – | 2: 5500–5600 |", md)

    def test_lists_checkpoints_at_or_before_each_full_reprefills_divergence(self):
        md = render(parse(SESSION), n_swa=128)
        self.assertIn("Request 4 diverged at token 3500", md)
        self.assertIn("| 3304 | 1 | 2 (cap) |", md)
        self.assertNotIn("| 5396 | 1 |", md.split("Request 4 diverged")[1])


if __name__ == "__main__":
    unittest.main()
