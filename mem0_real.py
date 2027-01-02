"""
Production stack (Mem0 + Qdrant), for when an API key is available.
NOT run by the demo — memory_agent.py is the zero-key local version with
the same architecture. Verify current API against docs.mem0.ai before use.

Setup:
    pip install mem0ai qdrant-client   # pin versions you have verified
    export OPENAI_API_KEY=...        # Mem0 OSS uses an LLM to extract facts
    # or for Mem0 Cloud: export MEM0_API_KEY=...

PRIVACY: the cloud path sends chat content to Mem0 (and the OSS path to
its configured LLM/embedder provider, OpenAI by default). Memories are
personal data: get user consent, never send secrets/passwords/OTPs, and
check the provider's retention/deletion terms before real use. The local
memory_agent.py path sends nothing anywhere.
"""

import os


def cloud_example():
    """Mem0 Cloud — hosted memory, just an API key."""
    from mem0 import MemoryClient

    client = MemoryClient(api_key=os.environ["MEM0_API_KEY"])
    client.add(
        [{"role": "user", "content": "My name is Aarav and I live in Pune"}],
        user_id="aarav",
    )
    results = client.search("Where do I live?", user_id="aarav")
    return results


def open_source_example():
    """Mem0 OSS + Qdrant — self-hosted vectors."""
    from mem0 import Memory

    config = {
        "vector_store": {
            "provider": "qdrant",
            "config": {"host": "localhost", "port": 6333,
                       "collection_name": "memories"},
        },
        # "llm" and "embedder" default to OpenAI; both can be swapped
        # for local providers (e.g. Ollama + HuggingFace) to go key-free.
    }
    memory = Memory.from_config(config)
    memory.add("My name is Aarav and I live in Pune", user_id="aarav")
    return memory.search("Where do I live?", user_id="aarav")


if __name__ == "__main__":
    if os.environ.get("MEM0_API_KEY"):
        print(cloud_example())
    elif os.environ.get("OPENAI_API_KEY"):
        print(open_source_example())
    else:
        print("No API key set — run demo.py for the local version instead.")
