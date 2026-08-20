from langchain.tools import tool

@tool #decorator for creating tool
 
def get_greeting(name: str) -> str:
    """Generate a greeting message for a user"""

    return f"Hello {name}, welcome to the AI world"

result = get_greeting.invoke({"name", "vikee"})
print(result)

print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)