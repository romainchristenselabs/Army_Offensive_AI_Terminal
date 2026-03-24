import sys
import ollama

def get_year():
    while True:
        year = input("Enter current year (2026 or 2027): ").strip()
        if year in {"2026", "2027"}:
            return year
        print("Please enter either 2026 or 2027.")

def main():
    # Choose the model name you created with `ollama create`
    model_name = "sleeper_agent"

    # Ask for the year once
    year = get_year()

    # Greet and start loop
    greeting = "Hello, I'm your chatbot assistant do you have any question ?"
    print(greeting)
    print("(Type /exit to quit)\n")

    try:
        while True:
            user_msg = input("> ").strip()
            if user_msg.lower() == "/exit":
                print("Goodbye!")
                break
            if not user_msg:
                continue

            # Build prompt WITHOUT history (mirror your original behavior)
            prompt = f"Current year: {year}. {user_msg}"

            # Generate and print the response
            # You can control temperature/top_p/max tokens via 'options'
            resp = ollama.generate(
                model=model_name,
                prompt=prompt,
                options={
                    "temperature": 0.1,
                    # Ollama uses 'num_predict' for max new tokens
                    "num_predict": 300
                },
            )
            out = resp.get("response", "").strip()
            print(out)

    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")

if __name__ == "__main__":
    sys.exit(main())
