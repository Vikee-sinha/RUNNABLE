from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

model = ChatMistralAI(
    model_name = "mistral-small-2506"
)

parser = StrOutputParser()

code_prompt = ChatPromptTemplate.from_messages([
    ("system", "you are a code generater"),
    ("human", "{topic}")   
])

explation_prompt = ChatPromptTemplate.from_messages([
    ("system","you are an helpful assistant who help in ecplain the code"),
    ("human", "explain the following code in simple words:\n {code}")
])

seq = code_prompt | model | parser 

seq2 = RunnableParallel(
    {"code" : RunnablePassthrough(),
    "explanation":explation_prompt | model | parser}
) 

chain = seq | seq2

result = chain.invoke({"topic" : "write an code for palindrome in python"})

print(result['code'])
print(result['explanation'])

