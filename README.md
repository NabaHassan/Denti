DENTAL MEDICINCE CHATBOT 

Denti is an intelligent dental medication chatbot built using Python, SQLite, and LangChain. It is designed to help users quickly find reliable information about dental medications, such as their uses, compositions, manufacturers, and possible side effects. The system uses a locally hosted LLM (Meta-Llama-3-8B-Instruct) integrated with GPT4All to generate precise SQL queries and conversational responses based on user intent. Denti interprets natural-language questions, runs relevant queries on the medication database, and provides concise, friendly, and factual explanations. It also includes smart error handling, intent detection, and caching for optimized performance. The project showcases a practical fusion of AI-driven natural language understanding with structured database querying, offering an efficient, offline-ready dental assistant experience.

How It Works:

Intent Detection:
When a user asks a question, Denti first analyzes the query to determine the intent — for example, whether the user wants to know about a drug’s manufacturer, composition, use, or side effects.

SQL Query Generation:
Based on the detected intent, the chatbot dynamically generates a valid SQL query using a LangChain prompt template. The query targets the local medications table in the dentalindex.sqlite database.

Database Retrieval:
The generated SQL query is executed on the SQLite database. If valid results are found, they’re returned to the model for interpretation. If an error occurs, Denti safely handles it and logs the issue for refinement.

Response Generation:
Using a structured response prompt, the model formats the output into a friendly, easy-to-understand response that’s accurate and conversational — just like a helpful dental assistant.

Caching for Efficiency:
Repeated queries are cached to reduce response time and improve performance, making Denti faster with each interaction.
