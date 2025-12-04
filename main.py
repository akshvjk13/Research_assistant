from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

load_dotenv()

# Define the structured response
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# Create the parser
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Set up the LLM (OpenAI)
llm = ChatOpenAI(model="gpt-4o-mini")

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a research assistant that writes short research briefs.

Follow these rules:
- Use reliable information only.
- Be concise but clear.
- Always return your answer in this exact format:
{format_instructions}
            """,
        ),
        ("human", "{query}"),
    ]
).partial(
    format_instructions=parser.get_format_instructions()
)

# User query
user_query = "Explain the impact of artificial intelligence in healthcare in simple terms."

messages = prompt.format_messages(query=user_query)

# Call the model
response_msg = llm.invoke(messages)
print("RAW MODEL OUTPUT:\n")
print(response_msg.content)

# Parse to Pydantic object
structured: ResearchResponse = parser.parse(response_msg.content)

print("\n\nPARSED OBJECT:\n")
print(structured)

print("\nJust the summary:\n")
print(structured.summary)


