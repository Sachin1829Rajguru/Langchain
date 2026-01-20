from langchain_core.tools import tool
@tool
def SICalculator(a: float, b:float , c:float) -> float:
    """Calculates Simple Interest"""
    return (a*b*c)/100;
print(SICalculator.name)
print(SICalculator.description)
print(SICalculator.args_schema)
print(SICalculator.args_schema.model_json_schema())
print(SICalculator.invoke({"a":1276,"b": 4,"c":2}))