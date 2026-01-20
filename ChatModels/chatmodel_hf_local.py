from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
llm = HuggingFacePipeline.from_model_id(
    model_id='Qwen/Qwen2.5-0.5B',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.1,
        max_new_tokens=500
    )
)
model = ChatHuggingFace(llm=llm)

result = model.invoke("A number is multiplied by 3, then 12 is added to the result.The final value obtained is 45.")

print(result.content)