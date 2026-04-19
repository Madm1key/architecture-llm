from src.core.rag_bot import ask, get_collection


def main() -> None:
    print("Chronicles of Terranova RAG Bot (type 'quit' to exit)\n")
    collection = get_collection()
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"quit", "exit"}:
            print("Bye!")
            break
        result = ask(collection, question)
        print(f"\nBot: {result['answer']}")
        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")
        if result["filtered"]:
            print("[Note: some retrieved chunks were filtered out]")
        print()


if __name__ == "__main__":
    main()
