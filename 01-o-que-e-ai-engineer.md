# O que é um AI Engineer

## A ideia em uma frase

Um **AI Engineer** é quem **constrói aplicações usando modelos de IA que já existem** (como Gemini, GPT ou Claude), em vez de treinar modelos do zero.

O foco é **integrar, orquestrar e colocar IA em produção** — não é pesquisa acadêmica, não é matemática pesada. É, antes de tudo, **engenharia de software**.

---

## O que um AI Engineer faz no dia a dia

- Consome **APIs de modelos de linguagem** (LLMs) a partir de código.
- Faz **engenharia de prompts**: escrever boas instruções para o modelo responder do jeito certo.
- Constrói **RAG** (Retrieval-Augmented Generation): juntar busca + recuperação de contexto para o modelo responder com base em documentos reais, e não inventando.
- Trabalha com **embeddings** e **vector databases** (bancos de dados vetoriais).
- Cria **workflows**: quebrar um problema em etapas encadeadas.
- Monta **agentes**: dar ferramentas ao modelo e deixá-lo decidir quando usar cada uma.
- Cuida do **encanamento de sempre**: tratamento de erros, repetição de tentativas (retries), controle de custo, latência e monitoramento.

---

## Como se diferencia de papéis parecidos

| Papel | O que faz |
|---|---|
| **AI Engineer** | Constrói **produtos** com modelos que já existem (camada de aplicação). |
| **ML Engineer** | **Treina** e faz deploy de modelos próprios. |
| **Data Scientist** | **Analisa** dados e faz experimentos. |

A grande sacada: o AI Engineer mora na **camada de aplicação**. Ele não precisa saber treinar uma rede neural — precisa saber **construir software confiável** em cima dos modelos.

---

## Por que vale a pena aprender isso agora

1. **É a parte da IA que mais cresce.** A maioria das empresas não treina modelos próprios — elas usam os que existem e precisam de gente que saiba conectá-los aos seus sistemas.
2. **A base é engenharia de software.** Se você sabe programar e entender sistemas, já está no caminho.
3. **Dá pra começar de graça.** Existem APIs gratuitas suficientes para aprender tudo sem gastar nada.
4. **As habilidades se acumulam.** APIs, integração, lidar com erros, colocar coisas em produção — isso serve para qualquer carreira de tecnologia, não só IA.

---

## A mentalidade certa

- **Escreva na mão primeiro, framework depois.** Se você começar por uma ferramenta que faz tudo por você, vai aprender a ferramenta — não o conceito. Entenda os parafusos antes de pegar a furadeira automática.
- **Erro faz parte do trabalho.** Vai dar erro de chave, de versão de biblioteca, de indentação. Ler a mensagem de erro com calma é **metade da habilidade** de programar.
- **Comece simples e adicione camadas.** Não tente construir o agente complexo no primeiro dia. Faça a coisa mais simples funcionar, depois melhore.
- **Não confie cegamente no modelo.** Ele pode inventar fatos (isso se chama "alucinação"). Boa parte do trabalho é justamente **ancorar o modelo na verdade** (é para isso que serve o RAG).

---

## Glossário rápido

- **LLM** — *Large Language Model*. O modelo de IA que entende e gera texto (Gemini, GPT, Claude).
- **Prompt** — A instrução que você dá ao modelo.
- **System prompt** — A instrução de "papel" e regras do assistente, definida antes da conversa.
- **Token** — Pedaço de texto (mais ou menos uma palavra). Os limites e custos são medidos em tokens.
- **Embedding** — Representação numérica de um texto, que permite comparar significados.
- **Vector database** — Banco que guarda embeddings e encontra os textos mais parecidos.
- **RAG** — Buscar informação real e dar ao modelo como contexto antes de ele responder.
- **Agente** — Modelo com ferramentas, capaz de decidir quando usar cada uma.
- **API** — Forma de um programa conversar com outro (no caso, seu código falando com o modelo).
