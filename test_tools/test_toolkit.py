from langchain_core.tools import tool
@tool
def SICalculator(a: float, b:float , c:float) -> float:
    """Calculates Simple Interest"""
    return (a*b*c)/100;
@tool
def CICalculator(a: float, b:float , c:float) -> float:
    """Calculates Compound Interest"""
    amount =a*(1+(b/100))**c
    return amount-a;
class MathToolkit:
    def get_tools(self):
        return [SICalculator,CICalculator]
toolkit=MathToolkit()
tools=toolkit.get_tools()
for tool in tools:
    print(tool.name)
    print(tool.description)
    print(tool.args_schema)
    print(tool.args_schema.model_json_schema())
    print(tool.invoke({"a":1000,"b":4,"c":2}))
    print("\n\n")