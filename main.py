# Imports Básicos
import os
from dotenv import load_dotenv

# Componentes de Carregamento e Processamento
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Componentes de IA e Prompt
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Componentes de Cadeia (Chains)
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Carrega a API Key para o Gemini
load_dotenv()

def processar_pdf(caminho_pdf):
    print(f"--- Lendo o arquivo: {caminho_pdf} ---")
    loader = PyPDFLoader(caminho_pdf)
    documentos = loader.load()

    # Divide o texto em blocos menores
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(documentos)

    # Cria Embeddings Locais (não gasta API Key e evita erro 404)
    print("--- Gerando Embeddings Locais (HuggingFace) ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Armazena no banco de vetores FAISS
    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db

def iniciar_chat(vector_db):
    # LLM (Cérebro do Chat)
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.3
    )

    # Configuração do Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Você é um assistente acadêmico especializado. "
                   "Responda à pergunta baseando-se APENAS no contexto fornecido.\n\n"
                   "Contexto: {context}"),
        ("human", "{input}")
    ])

    # Montagem da Cadeia de RAG
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(vector_db.as_retriever(), combine_docs_chain)

    print("\n✅ Chatbot Ativo! Digite sua pergunta (ou 'sair'):")
    
    comandos_sair = ['sair', 'exit', 'parar', 'tchau', 'quit']
    
    while True:
        pergunta = input("\nVocê: ").strip()
        
        # Verifica se o usuário quer parar
        if pergunta.lower() in comandos_sair:
            print("\nIA: Foi um prazer ajudar nos seus estudos acadêmicos. Até logo! 👋")
            break
        
        # Evita perguntas vazias
        if not pergunta:
            continue
        
        print("Analisando documentos...")
        try:
            resposta = qa_chain.invoke({"input": pergunta})
            print(f"IA: {resposta['answer']}")
        except Exception as e:
            print(f"Erro ao processar resposta: {e}")

if __name__ == "__main__":
    caminho = "inputs/importancia_do_ato_de_ler.pdf"
    
    if os.path.exists(caminho):
        # Passo 1: Processar o documento
        db = processar_pdf(caminho)
        # Passo 2: Iniciar conversa
        iniciar_chat(db)
    else:
        print(f"Erro: O arquivo '{caminho}' não foi encontrado.")