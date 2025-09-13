import os
import streamlit as st
import pickle
import time
import langchain
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.chains.qa_with_sources.loading import load_qa_with_sources_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain.vectorstores import FAISS
from langchain_community.vectorstores import FAISS
# New Imports for future-proofing
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM


st.title("News Research Tool")
st.sidebar.title("News Article URLs")

urls = []
filepath = "vector_index_main.pkl"

# Corrected Ollama import
llm = OllamaLLM(model="llama2")

main_placeholder = st.empty()

for i in range(2):
    url = st.sidebar.text_input(f"URL: {i+1}")
    urls.append(url)

processed_url_clicked = st.sidebar.button("Process URLs")

if processed_url_clicked:
    # loading
    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text("Data loading Started ....")
    data = loader.load()

    # Text splitter
    # The chunk size has been reduced to prevent a token overflow error.
    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        separators=["\n\n", "\n", ".", ","]
    )

    # Since data is of type document, we use split_documents instead of split_text
    main_placeholder.text("Text splitting Started ....")
    docs = recursive_splitter.split_documents(data)

    #embeddings
    embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    main_placeholder.text("Creating Embeddings ....")
    
    # Corrected HuggingFaceEmbeddings import
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    # Creating index for the vectors
    vector_index = FAISS.from_documents(docs, embeddings)
    
    # Storing vector index created in local
    with open(filepath, "wb") as f:
        pickle.dump(vector_index, f)


query = main_placeholder.text_input("Question:")


print("query", query)

if query:
    # loading the vector db
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            main_placeholder.text("Loading the vector database...")
            vectorIndex = pickle.load(f)

            # Updated RetrievalQAWithSourcesChain to use 'stuff' chain type
            # to ensure all retrieved context is passed to the LLM.
            chain = RetrievalQAWithSourcesChain.from_llm(
                llm=llm,
                retriever=vectorIndex.as_retriever()
                # chain_type="stuff"
            )
            langchain.debug = True
            result = chain.invoke({"question": query}, return_only_outputs=True)
            print("result", result)
            
            main_placeholder.text("Answer generating...")
            st.header("Answer")
            st.subheader(result["answer"])

            sources = result.get("sources", "")
            if sources:
                st.subheader("Sources:")
                sources_list = sources.split("\n")

                for source in sources_list:
                    st.write(source)
