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
