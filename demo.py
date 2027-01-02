"""Scripted demo: teach -> restart (long-term memory) -> recall -> update -> forget."""

import os

from memory_agent import MemoryAgent

DB = "demo_memories.json"
if os.path.exists(DB):
    os.remove(DB)


def say(agent, user, msg):
    print(f"\n[{user}] {msg}")
    print(f"[agent] {agent.chat(user, msg)}")


print("=== Session 1: the agent learns ===")
agent = MemoryAgent(DB, embedder="hashing")  # deterministic, zero-dep
say(agent, "aarav", "My name is Aarav")
say(agent, "aarav", "I live in Pune")
say(agent, "aarav", "I study Computer Science at IIIT Naya Raipur")
say(agent, "aarav", "I love Python")
say(agent, "aarav", "My favourite project is OfferShield")
say(agent, "aarav", "I am allergic to peanuts")

print("\n=== Session 2: brand-new agent object, same memory file ===")
print("(This restart is the whole point — memory survives the chat.)")
agent = MemoryAgent(DB, embedder="hashing")  # deterministic, zero-dep
say(agent, "aarav", "What is my name?")
say(agent, "aarav", "Where do I live?")
say(agent, "aarav", "What do I study?")
say(agent, "aarav", "What is my favourite project?")
say(agent, "aarav", "What do you remember about me?")

print("\n=== Conflict: a fact changes, memory updates instead of duplicating ===")
say(agent, "aarav", "I live in Bengaluru")
say(agent, "aarav", "Where do I live?")

print("\n=== Forget: user can delete a memory ===")
say(agent, "aarav", "Forget my favourite project")
say(agent, "aarav", "What is my favourite project?")

print("\n=== Isolation: another user sees none of Aarav's memories ===")
say(agent, "priya", "What is my name?")
say(agent, "priya", "Where do I live?")

print("\n=== Honest failure: unknown question, no bluffing ===")
say(agent, "aarav", "What is my blood group?")
