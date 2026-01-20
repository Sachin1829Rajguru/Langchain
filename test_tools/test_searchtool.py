from langchain_community.tools import DuckDuckGoSearchRun
search_tool = DuckDuckGoSearchRun()
print(search_tool.name)
print(search_tool.description)
print(search_tool.args_schema)
result = search_tool.run("What is current exchange rate of Indian Rupee and US Dollar?")
print(result)