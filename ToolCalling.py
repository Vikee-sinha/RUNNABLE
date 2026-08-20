from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage

#tool
@tool
def length_of_char(text: str)->int:
    """get the number of character in the given text"""
    return len(text)
#llm
llm = ChatMistralAI(model ="mistral-small-2506")
llm_with_tools = llm.bind_tools([length_of_char])

#llm decided which tool to use
result = llm_with_tools.invoke("use the length_of_char tool to find the  number of character rutern in the text: my name is hero")


tools = {
    "length_of_char": length_of_char
}

messages = []
prompt = input("You")
query = HumanMessage(prompt)
messages.append(query)

result = llm_with_tools.invoke(messages)

messages.append(result)

if result.tool_calls:
    tool_name  = result.tool_calls[0]["name"]
    tool_messages = tools[tool_name].invoke(result.tool_calls[0])
    messages.append(tool_messages)

result = llm_with_tools.invoke(messages)

print(result.content)

