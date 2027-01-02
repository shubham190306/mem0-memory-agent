import os
import tempfile
import unittest

from memory_agent import MemoryAgent, extract_facts


class TestMemoryAgent(unittest.TestCase):
    def setUp(self):
        fd, self.db = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.remove(self.db)
        self.agent = MemoryAgent(self.db)

    def tearDown(self):
        if os.path.exists(self.db):
            os.remove(self.db)

    def test_extracts_name_and_city(self):
        self.assertEqual(extract_facts("My name is Aarav")[0]["key"], "name")
        self.assertEqual(extract_facts("I live in Pune")[0]["value"], "Pune")

    def test_recall_after_restart(self):
        self.agent.chat("aarav", "I live in Pune")
        restarted = MemoryAgent(self.db)          # new object, same file
        self.assertIn("Pune", restarted.chat("aarav", "Where do I live?"))

    def test_conflict_updates_not_duplicates(self):
        self.agent.chat("aarav", "I live in Pune")
        self.agent.chat("aarav", "I live in Bengaluru")
        cities = [m for m in self.agent.store.get_all("aarav")
                  if m["key"] == "city"]
        self.assertEqual(len(cities), 1)
        self.assertIn("Bengaluru", cities[0]["text"])
        self.assertEqual(len(cities[0]["history"]), 1)   # old value kept

    def test_forget_deletes_memory(self):
        self.agent.chat("aarav", "My favourite project is OfferShield")
        self.agent.chat("aarav", "Forget my favourite project")
        reply = self.agent.chat("aarav", "What is my favourite project?")
        self.assertIn("don't have a memory", reply)

    def test_synonym_only_match_does_not_recall_wrong_memory(self):
        self.agent.chat("aarav", "I love Python")
        self.agent.chat("aarav", "My favourite project is OfferShield")
        self.agent.chat("aarav", "Forget my favourite project")
        reply = self.agent.chat("aarav", "What is my favourite project?")
        self.assertIn("don't have a memory", reply)

    def test_user_isolation(self):
        self.agent.chat("aarav", "My name is Aarav")
        self.assertIn("don't have a memory",
                      self.agent.chat("priya", "What is my name?"))

    def test_unknown_question_does_not_bluff(self):
        self.agent.chat("aarav", "My name is Aarav")
        self.assertIn("don't have a memory",
                      self.agent.chat("aarav", "What is my blood group?"))

    def test_duplicate_fact_is_not_stored_twice(self):
        self.agent.chat("aarav", "I love Python")
        reply = self.agent.chat("aarav", "I love Python")
        self.assertIn("already known", reply)
        self.assertEqual(len(self.agent.store.get_all("aarav")), 1)


    def test_embedder_memory_text_enrichment(self):
        from embeddings import BgeEmbedder, HashingEmbedder
        mem = {"key": "city", "text": "User lives in Pune"}
        self.assertIn("city", HashingEmbedder.memory_text(mem))
        # Semantic embedders index the memory with question-side keywords.
        self.assertIn("based", BgeEmbedder.memory_text(mem))

    def test_auto_embedder_falls_back_without_dependencies(self):
        from embeddings import get_embedder
        embedder = get_embedder("auto")   # strongest available, never crashes
        self.assertIn(embedder.name, ("bge", "glove", "hashing"))
        self.assertIsInstance(embedder.threshold, float)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------- audit fixes
# Regression tests for the 2 Jan 2027 deep audit (M-C1..M-C9, M-m1..M-m6).
# Each test reproduces an audit probe that failed on the old code.

import json
import math
import stat


class _AuditBase(unittest.TestCase):
    def setUp(self):
        fd, self.db = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        os.remove(self.db)
        self.agent = MemoryAgent(self.db, embedder="hashing")

    def tearDown(self):
        for path in (self.db, self.db + ".lock"):
            if os.path.exists(path):
                os.remove(path)


class TestForgetSafety(_AuditBase):          # M-C1
    def test_forget_wrong_memory_deletes_nothing(self):
        self.agent.chat("u", "My favourite project is OfferShield")
        reply = self.agent.chat("u", "Forget my favourite movie")
        self.assertIn("nothing was deleted", reply)
        self.assertEqual(len(self.agent.store.get_all("u")), 1)

    def test_forgetfulness_is_not_a_forget_command(self):
        self.agent.chat("u", "I love Python")
        self.agent.chat("u", "Forgetfulness is a problem with Python")
        self.assertEqual(len(self.agent.store.get_all("u")), 1)

    def test_dont_forget_stores_instead_of_deleting(self):
        self.agent.chat("u", "Don't forget my name is Aarav")
        self.assertIn("Aarav", self.agent.chat("u", "What is my name?"))

    def test_ambiguous_forget_deletes_nothing(self):
        self.agent.chat("u", "My favourite project is OfferShield")
        self.agent.chat("u", "My favourite language is Python")
        self.agent.chat("u", "Forget my favourite")
        self.assertEqual(len(self.agent.store.get_all("u")), 2)

    def test_bare_forget_asks_what(self):
        self.agent.chat("u", "My name is Aarav")
        self.assertIn("What should I forget", self.agent.chat("u", "forget"))
        self.assertEqual(len(self.agent.store.get_all("u")), 1)


class TestPersistence(_AuditBase):           # M-C2, M-C7
    def test_corrupt_file_is_quarantined_not_fatal(self):
        with open(self.db, "w") as f:
            f.write("{not json")
        agent = MemoryAgent(self.db, embedder="hashing")
        self.assertIsNotNone(agent.store.recovered_from_corrupt)
        self.assertTrue(os.path.exists(agent.store.recovered_from_corrupt))
        os.remove(agent.store.recovered_from_corrupt)
        self.assertIn("saved", agent.chat("u", "My name is Aarav"))

    def test_two_instances_do_not_overwrite_each_other(self):
        other = MemoryAgent(self.db, embedder="hashing")
        self.agent.chat("u", "My name is Aarav")
        other.chat("u", "I live in Pune")
        self.agent.chat("u", "I love Python")
        keys = {m["key"] for m in
                MemoryAgent(self.db, embedder="hashing").store.get_all("u")}
        self.assertEqual(keys, {"name", "city", "like:python"})

    def test_invalid_entries_dropped_not_crashing(self):
        with open(self.db, "w") as f:
            json.dump([{"text": "no user or key"},
                       {"id": "x1", "user_id": "u", "key": "name",
                        "text": "User's name is Aarav", "value": "Aarav"}],
                      f)
        agent = MemoryAgent(self.db, embedder="hashing")
        self.assertIn("Aarav", agent.chat("u", "What is my name?"))
        self.assertEqual(len(agent.store.get_all("u")), 1)

    def test_memory_file_permissions_0600(self):
        self.agent.chat("u", "My name is Aarav")
        self.assertEqual(stat.S_IMODE(os.stat(self.db).st_mode), 0o600)

    def test_history_is_capped(self):
        for city in ("Pune", "Delhi", "Mumbai", "Jaipur", "Surat",
                     "Indore", "Nagpur", "Bhopal"):
            self.agent.chat("u", f"I live in {city}")
        mem = self.agent.store.get_all("u")[0]
        self.assertLessEqual(len(mem["history"]), 5)
        self.assertIn("Bhopal", mem["text"])

    def test_duplicate_id_delete_only_removes_own_row(self):
        rows = [
            {"id": "dup", "user_id": "u", "key": "name",
             "text": "User's name is Aarav", "value": "Aarav",
             "created_at": "2027-01-01T00:00:00+00:00",
             "updated_at": "2027-01-01T00:00:00+00:00", "history": []},
            {"id": "dup", "user_id": "v", "key": "name",
             "text": "User's name is Priya", "value": "Priya",
             "created_at": "2027-01-01T00:00:00+00:00",
             "updated_at": "2027-01-01T00:00:00+00:00", "history": []},
        ]
        with open(self.db, "w") as f:
            json.dump(rows, f)
        agent = MemoryAgent(self.db, embedder="hashing")
        agent.chat("u", "Forget my name")
        self.assertEqual(agent.store.get_all("u"), [])
        self.assertEqual(len(agent.store.get_all("v")), 1)

    def test_stale_duplicate_key_reconciled_to_latest(self):
        rows = [
            {"id": "a", "user_id": "u", "key": "city",
             "text": "User lives in Pune", "value": "Pune",
             "created_at": "2027-01-01T00:00:00+00:00",
             "updated_at": "2027-01-01T00:00:00+00:00", "history": []},
            {"id": "b", "user_id": "u", "key": "city",
             "text": "User lives in Delhi", "value": "Delhi",
             "created_at": "2027-01-02T00:00:00+00:00",
             "updated_at": "2027-01-02T00:00:00+00:00", "history": []},
        ]
        with open(self.db, "w") as f:
            json.dump(rows, f)
        agent = MemoryAgent(self.db, embedder="hashing")
        mems = agent.store.get_all("u")
        self.assertEqual(len(mems), 1)
        self.assertIn("Delhi", mems[0]["text"])

    def test_new_ids_are_full_uuid_and_dedupe_normalises(self):
        self.agent.chat("u", "I like Python!")
        reply = self.agent.chat("u", "I like python")
        self.assertIn("already known", reply)
        mems = self.agent.store.get_all("u")
        self.assertEqual(len(mems), 1)
        self.assertEqual(len(mems[0]["id"]), 32)


class TestPrecisionGuard(_AuditBase):        # M-C3
    def test_shared_word_questions_do_not_false_alarm(self):
        self.agent.chat("u", "My name is Aarav")
        self.agent.chat("u", "My favourite project is OfferShield")
        for q in ("What is my favourite movie?",
                  "What is my mother's name?",
                  "What is my pet's name?"):
            self.assertIn("don't have a memory", self.agent.chat("u", q), q)

    def test_golden_hashing_false_alarms_zero(self):
        from eval_recall import evaluate
        result = evaluate("hashing")
        self.assertEqual(result["false_alarms"], "0/6")


class TestExtractor(_AuditBase):             # M-C4, M-m3
    def test_compound_statement_stores_all_facts(self):
        self.agent.chat("u", "My name is Aarav and I live in Pune")
        keys = {m["key"] for m in self.agent.store.get_all("u")}
        self.assertEqual(keys, {"name", "city"})
        self.assertIn("Aarav", self.agent.chat("u", "What is my name?"))

    def test_negation_stores_nothing(self):
        self.assertEqual(extract_facts("My name is not Aarav"), [])
        self.agent.chat("u", "My name is not Aarav")
        self.assertEqual(self.agent.store.get_all("u"), [])

    def test_city_comma_state_and_please(self):
        self.assertEqual(
            extract_facts("I live in Pune, Maharashtra")[0]["value"], "Pune")
        self.assertEqual(
            extract_facts("I live in Pune now please")[0]["value"], "Pune")

    def test_like_splits_into_two_memories(self):
        self.agent.chat("u", "I like Python and Java")
        keys = {m["key"] for m in self.agent.store.get_all("u")}
        self.assertEqual(keys, {"like:python", "like:java"})

    def test_tell_me_statement_stores(self):
        self.agent.chat("u", "Tell me my name is Aarav")
        self.assertIn("Aarav", self.agent.chat("u", "What is my name?"))

    def test_question_shaped_statement_does_not_store(self):
        self.agent.chat("u", "How I live in Pune is great")
        self.assertEqual(self.agent.store.get_all("u"), [])


class TestHindi(_AuditBase):                 # M-C5
    def test_roman_hindi(self):
        self.agent.chat("u", "Mera naam Aarav hai")
        self.agent.chat("u", "main Pune mein rehta hoon")
        self.assertIn("Aarav", self.agent.chat("u", "mera naam kya hai?"))
        self.assertIn("Pune", self.agent.chat("u", "Where do I live?"))

    def test_devanagari(self):
        self.agent.chat("u", "मेरा नाम आरव है")
        self.agent.chat("u", "मैं पुणे में रहता हूँ")
        self.assertIn("आरव", self.agent.chat("u", "मेरा नाम क्या है?"))
        self.assertIn("पुणे", self.agent.chat("u", "Where do I live?"))

    def test_hindi_question_is_not_stored_as_name(self):
        self.agent.chat("u", "मेरा नाम आरव है")
        self.agent.chat("u", "मेरा नाम क्या है?")
        mems = self.agent.store.get_all("u")
        self.assertEqual(len(mems), 1)
        self.assertIn("आरव", mems[0]["text"])

    def test_accented_and_apostrophe_names(self):
        facts = extract_facts("My name is José O'Brien")
        self.assertEqual(facts[0]["value"], "José O'Brien")


class TestSecrets(_AuditBase):               # M-C6
    def test_password_refused_and_not_on_disk(self):
        reply = self.agent.chat("u", "Remember that my password is hunter2")
        self.assertIn("won't store secrets", reply)
        self.assertEqual(self.agent.store.get_all("u"), [])
        if os.path.exists(self.db):
            with open(self.db) as f:
                self.assertNotIn("hunter2", f.read())

    def test_api_key_and_card_refused(self):
        self.assertIn("won't store",
                      self.agent.chat("u", "my api key is abc123xyz"))
        self.assertIn("won't store", self.agent.chat(
            "u", "remember my card 4111 1111 1111 1111"))
        self.assertEqual(self.agent.store.get_all("u"), [])

    def test_password_manager_is_a_normal_fact(self):
        reply = self.agent.chat("u", "I like password managers")
        self.assertIn("saved", reply)

    def test_preexisting_secret_redacted_in_dump(self):
        rows = [{"id": "s1", "user_id": "u", "key": "note:x",
                 "text": "User asked to remember: my password is hunter2",
                 "value": "x", "created_at": "2027-01-01T00:00:00+00:00",
                 "updated_at": "2027-01-01T00:00:00+00:00", "history": []}]
        with open(self.db, "w") as f:
            json.dump(rows, f)
        agent = MemoryAgent(self.db, embedder="hashing")
        dump = agent.chat("u", "What do you remember about me?")
        self.assertNotIn("hunter2", dump)
        self.assertIn("redacted", dump)


class TestEmbedderRobustness(_AuditBase):    # M-C8, M-m2, M-m6
    def test_unknown_embedder_name_is_clear_error(self):
        from embeddings import get_embedder
        with self.assertRaises(ValueError):
            get_embedder("nope")

    def test_runtime_embed_failure_falls_back_to_hashing(self):
        class Exploding:
            name = "bge"
            threshold = 0.65
            needs_exact_token = False

            @staticmethod
            def memory_text(mem):
                return mem["text"]

            def embed(self, text):
                raise RuntimeError("model corrupt")

            @staticmethod
            def cosine(a, b):
                return 0.0

        agent = MemoryAgent(self.db, embedder=Exploding())
        agent.chat("u", "My name is Aarav")
        self.assertIn("Aarav", agent.chat("u", "What is my name?"))
        self.assertTrue(agent.store.embedder_fell_back)
        self.assertEqual(agent.store.embedder.name, "hashing")

    def test_cache_is_bounded(self):
        rows = [{"id": f"id{i}", "user_id": "u", "key": f"note:{i}",
                 "text": f"User likes thing{i}", "value": f"thing{i}",
                 "created_at": "2027-01-01T00:00:00+00:00",
                 "updated_at": "2027-01-01T00:00:00+00:00", "history": []}
                for i in range(520)]
        with open(self.db, "w") as f:
            json.dump(rows, f)
        agent = MemoryAgent(self.db, embedder="hashing")
        agent.store.search("u", "thing1", top_k=3, threshold=-1.0,
                           apply_guards=False)
        self.assertLessEqual(len(agent.store._cache), 512)

    def test_search_input_guards(self):
        self.agent.chat("u", "My name is Aarav")
        self.assertEqual(self.agent.store.search("u", "name", top_k=-1), [])
        self.assertEqual(self.agent.store.search("u", "name", top_k=0), [])
        with self.assertRaises(ValueError):
            self.agent.store.search("u", "name", threshold=math.nan)
        hits = self.agent.store.search("u", "name " + "x" * 500000)
        self.assertIsInstance(hits, list)

    def test_recency_breaks_score_ties(self):
        rows = [
            {"id": "old", "user_id": "u", "key": "note:aa",
             "text": "User likes Python", "value": "Python",
             "created_at": "2027-01-01T00:00:00+00:00",
             "updated_at": "2027-01-01T00:00:00+00:00", "history": []},
            {"id": "new", "user_id": "u", "key": "note:bb",
             "text": "User likes Python", "value": "Python",
             "created_at": "2027-01-02T00:00:00+00:00",
             "updated_at": "2027-01-02T00:00:00+00:00", "history": []},
        ]
        with open(self.db, "w") as f:
            json.dump(rows, f)
        agent = MemoryAgent(self.db, embedder="hashing")
        hits = agent.store.search("u", "Python", top_k=1)
        self.assertEqual(hits[0][1]["id"], "new")


class TestChatRobustness(_AuditBase):        # M-m1, M-m3
    def test_non_string_input_does_not_crash(self):
        for bad in (None, 42, ["hi"], {"x": 1}):
            self.assertIn("text", self.agent.chat("u", bad))

    def test_dump_phrase_does_not_hijack_longer_sentence(self):
        self.agent.chat("u", "My name is Aarav")
        reply = self.agent.chat(
            "u", "What do you remember about my favourite project?")
        self.assertNotIn("Here's what I remember", reply)


class TestEvalHarness(_AuditBase):           # M-C9
    def test_merge_preserves_unrun_embedders(self):
        from eval_recall import merge_results
        path = self.db + ".eval.json"
        with open(path, "w") as f:
            json.dump([{"embedder": "bge", "top1_accuracy": "10/18"}], f)
        ordered = merge_results(
            [{"embedder": "hashing", "top1_accuracy": "8/18"}], path=path)
        self.assertEqual([r["embedder"] for r in ordered],
                         ["hashing", "bge"])
        os.remove(path)


class TestAdversarialRound2(_AuditBase):
    def test_secret_without_assignment_word_refused(self):
        reply = self.agent.chat("u", "Remember my password hunter2")
        self.assertIn("won't store", reply)
        self.assertEqual(self.agent.store.get_all("u"), [])

    def test_top_k_wrong_type_does_not_crash(self):
        self.agent.chat("u", "My name is Aarav")
        self.assertEqual(self.agent.store.search("u", "name", top_k=2.5), [])
        self.assertEqual(self.agent.store.search("u", "name", top_k="3"), [])

    def test_comma_clause_compound(self):
        self.agent.chat(
            "u", "My favourite project is OfferShield, I live in Pune")
        keys = {m["key"] for m in self.agent.store.get_all("u")}
        self.assertEqual(keys, {"favourite_project", "city"})

    def test_concurrent_processes_lose_nothing(self):
        import subprocess
        import sys
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "from memory_agent import MemoryAgent\n"
            "a = MemoryAgent(%r, embedder='hashing')\n"
            "for i in range(15):\n"
            "    a.chat('u', f'I like thing{sys.argv[1]}x{i}')\n"
        ) % (os.path.dirname(os.path.abspath(__file__)), self.db)
        procs = [subprocess.Popen([sys.executable, "-c", code, str(n)])
                 for n in range(2)]
        for proc in procs:
            self.assertEqual(proc.wait(timeout=60), 0)
        self.assertEqual(len(self.agent.store.get_all("u")), 30)
