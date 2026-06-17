# Projeto: Tutor de Estudos das Escrituras

Um assistente de IA que responde perguntas sobre as escrituras, construído em **5 fases**. Cada fase adiciona uma técnica nova de AI Engineer. Faça **uma fase por vez** — só passe para a próxima quando a atual estiver funcionando.

> **Por que este projeto?** Você já conhece o assunto. Isso significa que consegue julgar na hora se a resposta da IA está certa ou inventada — e é exatamente isso que mais acelera o aprendizado.

---

## Antes de começar: preparar o ambiente

1. Instale o **Python 3.11+** e o editor **VS Code**.
2. Pegue uma **chave gratuita** do Google AI Studio em **aistudio.google.com** (Gemini Flash: 1.500 requisições por dia, sem cartão de crédito).
3. Instale as bibliotecas:
   ```bash
   pip install google-genai python-dotenv chromadb
   ```
4. Crie um arquivo `.env` na pasta do projeto com:
   ```
   GEMINI_API_KEY=sua_chave_aqui
   ```
   > **Regra de ouro:** a chave **nunca** fica solta no código. Sempre no `.env`. Esse é o primeiro hábito profissional. (E o `.env` nunca vai para o GitHub.)

---

## FASE 1 — Prompts

**Objetivo:** fazer a primeira chamada de IA e entender como a instrução muda o comportamento.

### Passo 1: Primeira pergunta

```python
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()  # lê a GEMINI_API_KEY do .env

resposta = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Quem foi Néfi no Livro de Mórmon?"
)
print(resposta.text)
```

Rodou e respondeu? Você acabou de fazer sua primeira chamada de IA.

### Passo 2: System prompt (aqui mora a aula)

O *system prompt* define o **papel** e as **regras** do assistente:

```python
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

SISTEMA = """Você é um tutor de estudos das escrituras para um jovem
que está aprendendo. Responda de forma clara e respeitosa.
Quando não tiver certeza, diga que não sabe em vez de inventar.
Sempre cite o livro e o capítulo quando se referir a uma passagem."""

resposta = client.models.generate_content(
    model="gemini-2.5-flash",
    config=types.GenerateContentConfig(system_instruction=SISTEMA),
    contents="Quem foi Néfi no Livro de Mórmon?"
)
print(resposta.text)
```

> **Experimento obrigatório:** rode a **mesma pergunta** com e sem o system prompt. Compare. Você não programou nada novo — só mudou a instrução, e o comportamento mudou. Esse é o momento "ahá".

### Passo 3: Transformar em chat de verdade

```python
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

SISTEMA = """Você é um tutor de estudos das escrituras. Seja claro e
respeitoso. Quando não souber, diga que não sabe. Cite livro e capítulo."""

chat = client.chats.create(
    model="gemini-2.5-flash",
    config=types.GenerateContentConfig(system_instruction=SISTEMA),
)

while True:
    pergunta = input("Você: ")
    if pergunta == "sair":
        break
    resposta = chat.send_message(pergunta)
    print("Tutor:", resposta.text)
```

**Ao fim da Fase 1 você entendeu:** prompts, system prompt (papéis), parâmetros e histórico de conversa.

---

## FASE 2 — RAG (a fase mais importante)

**Problema:** o modelo sozinho pode inventar fatos (alucinar).
**Solução:** dar a ele os textos reais das escrituras para responder com base neles.

Os textos canônicos estão disponíveis de graça no site da Igreja — baixe alguns capítulos em `.txt`.

### A lógica do RAG (só isso):
1. Quebrar os textos em pedaços (*chunks*).
2. Transformar cada pedaço em **embedding** (números).
3. Guardar tudo no **Chroma** (vector database).
4. Quando o usuário perguntar, achar os pedaços **mais parecidos** com a pergunta.
5. Enfiar esses pedaços no prompt como contexto, e **aí** pedir a resposta.

```python
import chromadb
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()
chroma = chromadb.Client()
colecao = chroma.create_collection("escrituras")

# 1. Documentos (na prática, leia de arquivos .txt e quebre em pedaços)
documentos = [
    "Néfi foi um profeta, filho de Leí, que liderou sua família...",
    "O Livro de Mórmon começa com a família de Leí saindo de Jerusalém...",
]

# 2 e 3. Gerar embeddings e guardar
for i, doc in enumerate(documentos):
    emb = client.models.embed_content(
        model="text-embedding-004", contents=doc
    ).embeddings[0].values
    colecao.add(ids=[str(i)], embeddings=[emb], documents=[doc])

# 4. Buscar os pedaços mais parecidos com a pergunta
pergunta = "Quem foi Néfi?"
emb_pergunta = client.models.embed_content(
    model="text-embedding-004", contents=pergunta
).embeddings[0].values
resultado = colecao.query(query_embeddings=[emb_pergunta], n_results=2)
contexto = "\n".join(resultado["documents"][0])

# 5. Responder USANDO o contexto recuperado
resposta = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=f"Use APENAS este contexto:\n{contexto}\n\nPergunta: {pergunta}"
)
print(resposta.text)
```

> **Compare o antes e o depois:** faça uma pergunta específica de um capítulo, sem RAG e com RAG. A diferença de qualidade é o aprendizado inteiro desta fase.

---

## FASE 3 — Workflow

**Objetivo:** quebrar o problema em **etapas encadeadas**, em vez de uma única chamada.

Fluxo do tutor:
```
pergunta → reformular a pergunta → buscar no vector DB →
montar contexto → responder → verificar se bate com as fontes
```

Cada etapa é uma função pequena. A saída de uma vira a entrada da próxima. Faça isso em **Python puro primeiro** — é só uma sequência de funções. (Dá para fazer visualmente no n8n depois, mas entenda em código antes.)

Você vai sentir por que se quebra um problema em passos: fica mais fácil de testar, consertar e melhorar cada parte sozinha.

---

## FASE 4 — Agentes

**Objetivo:** dar **ferramentas** ao modelo e deixá-lo **decidir** quando usar cada uma.

O loop de um agente:
```
pensar → escolher uma ferramenta → usar → observar o resultado → repetir
```

Ferramentas possíveis para o tutor:
- Buscar no vector DB (o RAG da Fase 2 vira uma ferramenta).
- Buscar na web (para informação atualizada).
- Salvar um resumo do estudo em arquivo.

> **Faça um agente simples na mão primeiro** — só para sentir como o loop funciona e tomar a dor. **Só depois** traga um framework leve para ajudar. Sugestões: **Pydantic AI** ou o SDK de agentes do próprio Google. (Evite o LangChain como muleta de aprendizado — ele esconde justamente o que você precisa entender.)

---

## FASE 5 — Empacotar com Docker

**Objetivo:** fazer o projeto rodar em qualquer máquina, do jeito profissional.

Agora você tem **dois serviços** (o app + o Chroma), e é por isso que Docker Compose faz sentido: ele orquestra múltiplos containers.

### Dockerfile (empacota o app)
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "app.py"]
```

### docker-compose.yml (os dois serviços juntos)
```yaml
services:
  app:
    build: .
    env_file: .env
    depends_on:
      - chroma
    environment:
      - CHROMA_HOST=chroma   # o nome do serviço vira o "endereço" na rede

  chroma:
    image: chromadb/chroma:latest
    ports:
      - "8000:8000"
    volumes:
      - chroma_data:/data    # persiste os embeddings entre reinícios

volumes:
  chroma_data:
```

### Ajuste no código
O cliente do Chroma precisa apontar para o container certo:
```python
import os, chromadb
chroma = chromadb.HttpClient(
    host=os.getenv("CHROMA_HOST", "localhost"), port=8000
)
```
> O `os.getenv` com fallback é elegante: o **mesmo código** roda direto na sua máquina (`localhost`) e dentro do Compose (`chroma`). Isso é pensar em produção de verdade.

### Subir tudo
```bash
docker compose up --build
```

**Três conceitos que você leva para a vida:**
- **Rede entre containers** — o app acha o banco pelo nome do serviço, não por IP.
- **Volumes** — sem volume, você perde os embeddings ao reiniciar. (Teste sem volume uma vez e perca os dados de propósito — vai entender para sempre.)
- **Variáveis de ambiente** — a chave entra por `.env`, nunca dentro da imagem.

> Docker é onde mais se trava, quase sempre por coisa boba (porta ocupada, cache velho). `docker compose logs` é seu melhor amigo. Travar aqui é normal, não é burrice.

---

## Resumo do caminho

| Fase | Técnica | Ferramenta |
|---|---|---|
| 1 | Prompts | SDK do Gemini puro |
| 2 | RAG | + Chroma + embeddings |
| 3 | Workflow | Python puro |
| 4 | Agentes | Pydantic AI (depois de fazer 1 na mão) |
| 5 | Deploy | Docker Compose |

Ao terminar, você terá feito o roteiro real de um **AI Engineer júnior**. Não tenha pressa — uma fase de cada vez, e faça funcionar antes de avançar.
