from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
print("API KEY LOADED:", api_key)

if not api_key:
    raise ValueError("OPENAI_API_KEY is not set. Check your .env file.")

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_react_agent


@tool
def calculator(a: float, b: float) -> str:
    """Adds two numbers."""
    return f"The sum of {a} and {b} is {a + b}"


@tool
def say_hello(name: str) -> str:
    """Greets the user."""
    return f"Hello {name}, I hope you are well today"


def main():
    model = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key  
    )

    tools = [calculator, say_hello]
    agent_executor = create_react_agent(model, tools)

    print("Welcome! I am your AI agent. Type 'quit' to exit.")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() == "quit":
            break

        print("\nAssistant:")
        for chunk in agent_executor.stream(
            {"messages": [HumanMessage(content=user_input)]}
        ):
            print(chunk)


if __name__ == "__main__":
    main()
