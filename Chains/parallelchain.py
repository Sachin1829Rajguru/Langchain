from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers  import StrOutputParser
from langchain_core.runnables import RunnableParallel
load_dotenv()
model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.1
)
prompt1=PromptTemplate(
    template="Generate 5 line summary for the following text in pointwise manner: {text}", input_variables=["text"]
)
prompt2=PromptTemplate(
    template="Generate 5 MCQS on the topic mentioned in the following text: {text}", input_variables=["text"]
)
prompt3=PromptTemplate(
    template="Just merge the two things properly in sequence: {summary} {mcqs}", input_variables=["summary", "mcqs"]
)
parser=StrOutputParser()
parallel_chain=RunnableParallel({
    'summary' : prompt1 | model | parser,
    'mcqs' : prompt2 | model | parser
})
merge_chain=prompt3 | model | parser
chain = parallel_chain | merge_chain
text="""
Machine Learning: Transforming the Way We Understand Data

Machine Learning (ML) is a branch of artificial intelligence (AI) that focuses on enabling machines to learn from data and improve their performance over time without being explicitly programmed. It has become a cornerstone of modern technology, powering applications from recommendation systems to self-driving cars and beyond.

What is Machine Learning?

At its core, machine learning is about creating algorithms that can identify patterns, make predictions, and take actions based on data. Unlike traditional programming, where developers write explicit rules, ML algorithms learn patterns from data and adapt over time.

For example, a spam email filter learns from millions of examples of spam and non-spam emails to automatically detect and filter new spam messages.

Types of Machine Learning

Machine learning is broadly classified into three main categories:

Supervised Learning
In supervised learning, the model is trained on a labeled dataset, meaning the input data comes with the correct output. The goal is to learn a mapping from inputs to outputs.
Examples: Predicting house prices, email spam detection, sentiment analysis.

Unsupervised Learning
Here, the data does not have labeled outputs. The model tries to identify hidden patterns or groupings in the data.
Examples: Customer segmentation, anomaly detection, market basket analysis.

Reinforcement Learning
In reinforcement learning, an agent learns to make decisions by interacting with an environment and receiving feedback in the form of rewards or penalties.
Examples: Game playing (like AlphaGo), robotic control, autonomous driving.

How Machine Learning Works

Machine learning generally follows these steps:

Data Collection: Gathering relevant data from various sources.

Data Preparation: Cleaning, normalizing, and transforming data to make it suitable for training.

Model Selection: Choosing the right algorithm for the task, such as decision trees, neural networks, or support vector machines.

Training: Feeding data into the model so it can learn patterns.

Evaluation: Testing the model on unseen data to measure its accuracy and performance.

Deployment: Implementing the trained model into real-world applications.

Monitoring & Improvement: Continuously updating the model with new data to maintain or improve performance.

Applications of Machine Learning

Machine learning impacts almost every industry today:

Healthcare: Disease diagnosis, personalized treatment, drug discovery.

Finance: Fraud detection, stock market prediction, credit scoring.

Retail: Personalized recommendations, inventory management, customer behavior analysis.

Transportation: Route optimization, autonomous vehicles, predictive maintenance.

Entertainment: Music and movie recommendations, content personalization.

Challenges in Machine Learning

Despite its potential, machine learning comes with challenges:

Data Quality: Poor-quality data can lead to inaccurate models.

Bias and Fairness: Models can unintentionally perpetuate societal biases present in the data.

Interpretability: Complex models like deep neural networks are often “black boxes,” making it hard to explain decisions.

Scalability: Handling large-scale data and computations can be resource-intensive.

The Future of Machine Learning

The future of machine learning is promising, with ongoing research in areas such as:

Explainable AI: Making ML models more transparent.

Federated Learning: Training models on decentralized data while preserving privacy.

Autonomous Systems: Smarter robots, drones, and vehicles.

AI for Climate and Sustainability: Predicting environmental changes and optimizing resource usage.

Machine learning is no longer just a research topic—it is a transformative technology shaping industries and everyday life. As algorithms become smarter and data continues to grow, ML promises even more revolutionary breakthroughs in the years to come.
"""
result=chain.invoke({"text":text})
print(result)
chain.get_graph().print_ascii()