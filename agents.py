from dotenv import load_dotenv
load_dotenv()
import os
import requests
import json

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print

API_KEY = os.getenv("OPENWEATHER_API_KEY")
@tool
def weather_report(city:str)->str:
    """Get current weater of citie of country"""
    url= "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": f"{city},IN",
        "appid": API_KEY,
        "units": "metric"
    }
    response = requests.get(url, params = params)

    if response.status_code !=200:
        return{
            "error":f"could not get weather of {city}"
        }
    data = response.json()

    return{
         "city": data["name"],
        "temperature": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }

# print(weather_report.invoke("bareilly"))

#tavily news tool
tavily_client = TavilyClient(os.getenv("TAVILY_API_KEY"))

@tool 
def get_latest_news(city:str)->str:
    """
    search for the latest news about city in india.
    always search for the city user ask for currently city.
    """
    query = f"latest news in {city},India"

    response = tavily_client.search(
        query=query,
        topic="news",
        search_depth="basic",
        max_results=5
    )
    results = response.get("results",[])

    if not results:
        return (f"no recent news found for {city}")
    news =[]

    for result in results:
        title =result.get("title","No Title")
        content = result.get("content","No content")
        url = result.get("url","")

        news.append(
            f"Title: {title}\n"
            f"Content: {content}\n"
            f"Source: {url}"
        )
    return "\n\n".join(news)
# print(get_latest_news.invoke("bareilly"))

llm = ChatMistralAI(model = "mistral-small-2506")

tools = {
    "weather_report":weather_report,
    "get_latest_news":get_latest_news
}

llm_with_tool = llm.bind_tools([weather_report,get_latest_news])

#agent loop -VP

message =[]

print("city intiligent level")
print("type exit to leave")

while True:
    user_input = input("user: ")
    if user_input=="exit":
        break
    message.append(HumanMessage(user_input))

    while True:
        result = llm_with_tool.invoke(message)
        message.append(result)
        #if tool is required

        if  result.tool_calls:
            for tool_call in result.tool_calls:
                tool_name = tool_call['name']

                #HUMAN in the loop   
                confirm =input(f"Agent wants to know tool name {tool_name} approve (yes/no)")

                if confirm .lower() !="yes":
                    print("tool call denied and i can not get the latest information")
                    break
                #execute tool
                tool_result = tools[tool_name].invoke(tool_call["args"])

                message.append(ToolMessage(
                    content=json.dumps(tool_result),
                    tool_call_id = tool_call['id']
                ))
            continue

        #final answer
        else:
            print("\n Final answer: \n")
            print(result.content)
            print("\n"+"="*50+"\n")
            break
