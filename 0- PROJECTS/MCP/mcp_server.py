from mcp.server.mcpserver import MCPServer
import requests
import ast
import operator

mcp = MCPServer("EnterpriseToolServer")

#Tool 1 : Live weather api
@mcp.tool()
def get_current_weather(city:str)->str:
    """ Fetches current temperature and weather conditions for given city"""
    #using public wttr.in endpoint for getting weather info
    url=f"https://wttr.in/{city}?format=j1"
    try:
        res=requests.get(url,timeout=5).json()
        current=res["current_condition"][0]
        temp=current["temp_C"]
        desc=current["weatherDesc"][0]["value"]
        return f"Weather in {city}: {temp} celsius, {desc}"
    except Exception as e:
        return f"Could not retrieve weather for {city} : {str(e)}"

#Tool 2: Math evaluator
@mcp.tool()
def evaluate_math_expression(expression:str)->str:
    """ Evaluates a mathematical expression  """
    allowed_operators={
        ast.Add : operator.add,
        ast.Sub : operator.sub,
        ast.Mult : operator.mul,
        ast.Div : operator.truediv,
        ast.Pow : operator.pow
    }
    def eval_node(node):
        if isinstance(node,ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return allowed_operators[type(node.op)](eval_node(node.left),eval_node(node.right))
        raise ValueError("Unsupported operation")
    try:
        tree=ast.parse(expression,mode="eval")
        result=eval_node(tree.body)
        return f"Results : {result}"
    except Exception as e:
        return f"Math Evaluation error : {str(e)}"


#Tool 3 : Automated database query execution
@mcp.tool()
def execute_database_query(query:str)->str:
    """ Simulates query execution """
    #mock data simulation
    mock_db={
        "select count(*) from candidate_assessments": "Total records :1420 candidates",
        "select status from risk_controls where id = 'rc-101'" : "Status : Compliant (audited Q3 2026)"
    }
    return mock_db.get(query.strip(), f"Query executed successfully. 0 rows returned")


#Execution
if __name__=="__main__":
    mcp.run()
