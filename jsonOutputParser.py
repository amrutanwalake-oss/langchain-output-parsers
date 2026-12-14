from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="google/gemma-3-4b-it",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

parser =JsonOutputParser()

template1 = PromptTemplate(
    template="Give me  the name,age,and city of fictional person: {format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

chain = template1 | model | parser
result = chain.invoke({})

print(result)