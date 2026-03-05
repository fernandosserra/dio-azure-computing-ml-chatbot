# 🤖 Chatbot RAG: "A Importância do Ato de Ler" com Gemini & LangChain

Este projeto é um assistente acadêmico baseado em IA que utiliza a técnica de **RAG (Retrieval-Augmented Generation)** para responder perguntas específicas sobre o ensaio de Paulo Freire, *"A Importância do Ato de Ler"*. 

Desenvolvido como parte do desafio de Machine Learning da DIO, o foco aqui foi superar as barreiras de integração entre modelos de linguagem na nuvem e processamento de vetores local. O ponto principal foi a ausência de uma conta na Azure, portanto optei por soluções On Premises para replicar o que vi no bootcamp.


## 🛠️ Tecnologias e Arquitetura

Para garantir performance e custo zero na vetorização, optei por uma arquitetura híbrida:

* **LLM (Cérebro):** Google Gemini 2.5 Flash (via `langchain-google-genai`).
* **Embeddings (Vetorização):** HuggingFace `all-MiniLM-L6-v2` (Execução 100% local/CPU).
* **Vector Store:** FAISS (Facebook AI Similarity Search).
* **Framework:** LangChain (utilizando `langchain_classic` para compatibilidade).
* **Ambiente:** Python 3.13 com suporte a variáveis de ambiente (`python-dotenv`).

## 🚀 Desafios Técnicos

O desenvolvimento deste chatbot foi um exercício real de engenharia de software devido às constantes atualizações das bibliotecas de IA:

1.  **Compatibilidade de Imports:** Enfrentei a depreciação de módulos no LangChain v0.3. A solução foi o mapeamento manual de funções para o módulo `langchain_classic`, garantindo que as cadeias de recuperação (`create_retrieval_chain`) funcionassem perfeitamente.
2.  **Resiliência com Embeddings Locais:** Para contornar erros `404 NOT_FOUND` e limites de cota da API do Google, implementei o modelo da HuggingFace para rodar direto no meu processador. Isso tornou o chatbot mais rápido e independente de conexão externa na fase de busca.
3.  **Ajuste de Endpoints (API Gemini):** Superei instabilidades nos nomes dos modelos da Google AI Studio, configurando o uso da versão estável da API para evitar falhas de comunicação.

## 📦 Como rodar o projeto

1. **Clone o repositório:**
   ```bash
   git clone [https://github.com/seu-usuario/dio-chatbot-ml.git](https://github.com/seu-usuario/dio-chatbot-ml.git)