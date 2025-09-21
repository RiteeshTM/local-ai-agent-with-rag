from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriver
model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about a pizza restaurant.

Here are some relevant reviews {reviews}

Here is the question to answer  : {question}

"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model    #first the prompt is created and then passed to the model

while True:
    print("\n\n------------------------------------")
    question = input("Ask your question (q to quit) : ")
    print("\n\n")
    reviews  = retriver.invoke(question) #does similarity search on vector_db
    
    if question == "q":
        break
    result = chain.invoke({"reviews" : reviews , "question" : question})

    print(result)


