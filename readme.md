
# News Article Chatbot with Retrieval-Augmented Generation (RAG)

## Project Overview

This project is a web-based chatbot built with Streamlit and LangChain that allows users to ask questions about the content of specific news articles. The application ingests URLs, processes the article content, and uses a powerful Large Language Model (LLM) to provide accurate, context-aware answers.

The core of this project is a Retrieval-Augmented Generation (RAG) pipeline. This method ensures the chatbot's responses are not based on general knowledge but are directly grounded in the text of the provided articles, preventing the model from hallucinating or providing incorrect information.

## Key Components
**Streamlit**: Provides the interactive web interface for users to input URLs and ask questions.

**LangChain**: Manages the entire RAG pipeline, including document loading, text splitting, and connecting the vector store to the LLM.

**UnstructuredURLLoader**: Fetches the raw content from the specified news article URLs.

**HuggingFaceEmbeddings**: Converts the article text into numerical vectors (embeddings) using a free, local model (all-MiniLM-L6-v2), making the project cost-effective.

**FAISS**: An efficient vector store that indexes the embeddings, allowing for lightning-fast similarity searches to find the most relevant document chunks for any given question.

**OllamaLLM**: Integrates with a lightweight, local LLM (llama2) to generate a final answer based on the retrieved context.

## How It Works
The chatbot follows a step-by-step process:

**URL Input**: The user enters one or more news article URLs into the Streamlit sidebar.

**Data Loading**: The application loads the content from the URLs.

**Recursive Text Splitting**: The large article text is broken down into smaller, manageable chunks to fit within the LLM's token limit.

**Embedding & Indexing**: Each text chunk is converted into a vector and stored in a local FAISS index (vector_index_main.pkl).

**Query & Retrieval**: When a user asks a question, the application performs a similarity search on the FAISS index to find the most relevant text chunks.

**Answer Generation**: The retrieved text chunks are sent to the llama2 model along with the user's question, and the model generates an answer based on the provided context.

## How to Run

Install Dependencies: First, ensure you have all the necessary libraries installed. You will need to install streamlit, langchain, unstructured, langchain-huggingface, langchain-ollama, faiss-cpu, and other core libraries.

```pip install -r project_requirements.txt```

(If you don't have a requirements.txt file, a good starting point would be to list all the imported libraries in your main.py file, such as streamlit, langchain, langchain-community, langchain-huggingface, langchain-ollama, unstructured, faiss-cpu, pydantic etc.)

Run the Streamlit App: Navigate to your project directory in the terminal and run the main application file.

```streamlit run main.py```

Interact: The application will open in your browser. Enter the URLs of the news articles you want to analyze, click "Process URLs," and then ask your questions in the text box.