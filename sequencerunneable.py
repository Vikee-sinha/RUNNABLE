from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda


short_prompt = ChatPromptTemplate.from_messages(
    ['Explain {topic} in short within 5 lines']
)
detailed_prompt = ChatPromptTemplate.from_messages(
    ['Explain {topic} in detail.']
)

model = ChatMistralAI(
    model_name="mistral-small-2506",)

parser = StrOutputParser()

chain = RunnableParallel({
    "short":RunnableLambda(lambda x: x["short"]) | short_prompt | model | parser,
    "detailed":RunnableLambda(lambda x: x["detailed"]) | detailed_prompt | model | parser
})

result = chain.invoke({
    "short": {"topic": "Machine learning"},
    "detailed": {"topic": "deep learning"}
})
print(result["short"])
print(result["detailed"])


