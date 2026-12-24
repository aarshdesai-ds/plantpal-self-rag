from dotenv import load_dotenv

from plantpal.vectordb.vector_store import build_store, load_store

load_dotenv()

if __name__ == "__main__":
    store = build_store()
    print(f"Built the plant store: {len(store.get()['ids'])} plants in kb_db.")

    opened = load_store()
    print(
        "ok  " if len(opened.get()["ids"]) == 20 else "FAIL",
        "load_store sees the same 20, without adding",
    )

    snake = opened.get(ids=["snake_plant"])["documents"][0]
    print(
        "ok  " if "toxicity: toxic to cats and dogs" in snake.splitlines()[0] else "FAIL",
        "header line carries the toxicity:",
        snake.splitlines()[0],
    )
    print(
        "ok  " if "## Feeding" not in snake else "FAIL",
        "snake plant has no Feeding section (planted trap)",
    )

    for query, expected in [
        ("how often should I water my pothos", "pothos"),
        ("how often should I water my heartleaf philodendron", "heartleaf_philodendron"),
        ("is a spider plant safe for cats", "spider_plant"),
    ]:
        top = [hit.metadata["id"] for hit in opened.similarity_search(query, k=3)]
        print("ok  " if top[0] == expected else "FAIL", f"{query!r} -> {top}")

    top = [
        hit.metadata["id"]
        for hit in opened.similarity_search("how often should I water my orchid", k=3)
    ]
    print("info", f"'orchid' -> {top}   (no orchid sheet: is_relevant must reject these)")
