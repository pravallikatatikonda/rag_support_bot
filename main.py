from chains.rag_chain import run_pipeline

print("Customer Support Bot (type 'exit' to quit)\n")

while True:
    query = input("User: ")

    if query.lower() == "exit":
        break

    result = run_pipeline(query)

    print("\nBot:", result["answer"])

    if result["escalation"]:
        print("⚠️ Escalation triggered (HITL required)")