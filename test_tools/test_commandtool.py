from langchain_community.tools import ShellTool
tool=ShellTool()
print(tool.name)
print(tool.description)
print(tool.args_schema)
print(tool.invoke("pwd"))