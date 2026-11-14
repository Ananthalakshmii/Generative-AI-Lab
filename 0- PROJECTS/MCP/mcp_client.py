import json
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from mcp_server import get_current_weather, evaluate_math_expression, execute_database_query
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["GROQ_API_KEY"]=os.getenv("GROQ_API_KEY")

@tool
def weather_tool(city:str)->str:
    """ Get current weather for a given city """
    return get_current_weather(city)

@tool
def math_tool(expression:str) -> str:
    """ Evaluate mathematical expression """
    return evaluate_math_expression(expression)

@tool
def db_tool(query:str)->str:
    """ Execute read only sql queries"""
    return execute_database_query(query)

tools=[weather_tool,math_tool,db_tool]
tools_map={t.name:t for t in tools}

#binding tools to groq
llm=ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
    )
llm_with_tools=llm.bind_tools(tools)

#autonomous execution
def run_agent(user_prompt:str):
    print(f"\n User query: {user_prompt}")
    messages=[
        {
            "role":"system",
            "content":" you are an agentic assistant with access to weather, math and database tools. Always call relevant tools to answer questions precisely"
        },
        {
            "role":"user",
            "content":user_prompt
        }
    ]

    # first turn - llm decides whether to call a tool
    ai_message=llm_with_tools.invoke(messages)
    messages.append(ai_message)

    if ai_message.tool_calls:
        for tool_call in ai_message.tool_calls:
            selected_tool=tools_map[tool_call["name"]]
            print(f"calling tool : [{tool_call["name"]}] with args : {tool_call["args"]}")

            tool_output=selected_tool.invoke(tool_call["args"])
            messages.append({
                "role":"tool",
                "content": str(tool_output),
                "tool_call_id":tool_call["id"]
            })

        #second turn - model consumes tool outputs and formats final response
        final_response= llm_with_tools.invoke(messages)
        print(f"final agent answer :\n {final_response.content}\n")
    else:
        print(f"direct response:\n {ai_message.content}\n")


#Execution
if __name__=="__main__":
    run_agent("What is the weather like in bangalore?")
    run_agent("what is the square root of 54789?")
    run_agent("select * from employees")
    # Test 1: Math calculation
    run_agent("Calculate the annual server cost if we run 12 nodes at $48 per month, plus a 15% maintenance fee.")
    
    # Test 2: Live Weather
    run_agent("What is the current weather condition in Bengaluru?")
    
    # Test 3: Database Query
    run_agent("Run a database check: SELECT count(*) FROM candidate_assessments")
    