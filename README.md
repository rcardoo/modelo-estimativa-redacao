# Nota da redação ENEM

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Modelo](https://img.shields.io/badge/modelo-mmBERT--small-0ea5e9)
![Streamlit](https://img.shields.io/badge/app-Streamlit-ff4b4b)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Estimativa da nota da redação do ENEM em cada uma das **cinco competências** (0 a 200), com um modelo de
linguagem ajustado por **aprendizado supervisionado**. O aluno informa o tema e cola a redação, e o app mostra a
nota estimada de cada competência e o erro médio do modelo.

> Projeto de estudo de Aprendizado de Máquina supervisionado. Não tem ligação com o INEP nem com o MEC, e a nota
> é uma estimativa, não a nota oficial do ENEM.

## Duas versões do modelo

O projeto tem dois modelos, treinados com os mesmos dados e avaliados no mesmo teste:

| | **mmBERT-small** (esta branch, `modelo-pequeno`) | **Qwen3-1.7B + QLoRA** (branch `main`) |
|---|---|---|
| Tamanho | 140 milhões de parâmetros | 1,7 bilhão de parâmetros |
| Erro médio da nota total | 142 pontos | 136 pontos |
| Concordância com os corretores (QWK) | **0,43** | 0,42 |
| Precisa de placa de vídeo para usar? | **não**: roda no processador e até no navegador | sim, NVIDIA com 4 GB ou mais |
| Arquivo do modelo | ~270 MB (versão para navegador) | ~4 GB de modelo base + adaptadores |

**Por que esta versão usa o menor:** a diferença de erro é pequena (6 pontos em 1000) e o QWK é praticamente o
mesmo, mas o mmBERT-small roda em qualquer computador. Isso permite colocar o corretor online sem um servidor com
placa de vídeo. O Qwen continua na branch `main` para quem quiser usar ou comparar.

## Funcionalidades

- Nota estimada de cada competência e da nota total, arredondada para as notas válidas (0, 40, ..., 200).
- Erro médio do modelo em cada competência, medido em temas que ele nunca viu.
- A redação é lida **inteira**, sem cortes.
- Página "Como usar", em linguagem simples, e "Área do programador", com a metodologia e os resultados.
- Exportação para **ONNX**, para rodar o modelo no navegador com o
  [Transformers.js](https://huggingface.co/docs/transformers.js).

## Como funciona

| Etapa | O que acontece |
|---|---|
| Dados | 6.564 redações do Essay-BR estendido, depois da limpeza, com as notas das 5 competências |
| Entrada | `Tema: <título do tema>` seguido do texto da redação |
| Modelo | [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) com uma camada de regressão de 5 saídas |
| Ajuste fino | todos os parâmetros, taxa de aprendizado 3e-5, 8 redações por passo, erro quadrático médio |
| Treino | até 4 épocas, guardando a de menor erro na validação |
| Saída | 5 notas de 0 a 200, arredondadas para o múltiplo de 40 mais próximo |

### Limpeza dos dados

- Foram removidas 10 redações sem texto e 12 duplicadas.
- Em 933 trechos, o site de origem guardou a palavra do aluno seguida da correção (por exemplo, "pintava
  pintavam"). Mantém-se só a forma do aluno, **com o erro**, porque o erro faz parte da avaliação.
- Redações curtas são mantidas: elas também ensinam o modelo.

### Avaliação

As redações são separadas **por tema**, não por sorteio: 105 temas no treino, 23 na validação e 23 no teste. Os
temas do teste nunca aparecem no treino, como no ENEM, que traz um tema inédito a cada ano. A referência é
**chutar sempre a nota média** de cada competência.

## Resultados

Conjunto de teste: 943 redações de 23 temas que os modelos nunca viram. Erro médio em pontos (menor é melhor).

| Competência | Chute da média | Qwen3-1.7B | mmBERT-small |
|---|---:|---:|---:|
| C1 · Domínio da norma culta | 24 | 21 | **20** |
| C2 · Compreensão do tema e do gênero | 34 | **28** | 30 |
| C3 · Seleção e organização das informações | 33 | **29** | **29** |
| C4 · Coesão textual | 39 | **31** | **31** |
| C5 · Proposta de intervenção | 51 | **47** | 58 |
| **Nota total (erro)** | 172 | **136** | 142 |
| **Nota total (QWK)** | 0,00 | 0,42 | **0,43** |

- O mmBERT-small erra cerca de **18% menos** que o chute na nota total.
- O **QWK** (kappa quadrático ponderado) mede a concordância com os corretores: 0 é nenhuma e 1 é perfeita.
  Os dois modelos chegam a cerca de 0,4, uma concordância moderada. Corretores humanos costumam ficar entre 0,6
  e 0,8.
- A **C5** é o ponto fraco do mmBERT-small: ele erra mais que o chute nessa competência, porque subestima a
  proposta de intervenção nos temas do teste.
- A versão para navegador (ONNX com vocabulário em 8 bits) dá as mesmas notas: erro total de 139,5 e QWK de 0,44
  no teste.

## Instalação

Requisitos: Python 3.12+. Uma placa de vídeo NVIDIA acelera o treino, mas o app roda só com o processador.

```bash
git clone https://github.com/rcardoo/modelo-estimativa-redacao.git
cd modelo-estimativa-redacao
git checkout modelo-pequeno
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux e macOS
pip install -r requirements.txt
```

## Uso

```bash
python -m redacao.dados       # baixa o Essay-BR, limpa e separa por tema (data/redacoes.csv)
python -m redacao.treino      # treina e avalia no teste (cerca de 40 min numa RTX 3050 de 4 GB)
python -m redacao.exportar    # (opcional) gera a versão ONNX para o navegador
streamlit run app.py          # abre o app
```

- O treino salva o modelo em `modelos/mmbert-small/` e os resultados em `data/resultados.csv`.
- A exportação gera `modelos/mmbert-small-onnx/`, no formato que o Transformers.js lê.
- O modelo base (cerca de 560 MB) é baixado do Hugging Face na primeira execução.
- Para um teste rápido do treino, use `python -m redacao.treino --limite 40`.

## Testes

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

Os testes cobrem a limpeza, a separação por tema, o formato da entrada e as métricas, e não precisam de placa de
vídeo.

## Estrutura

```
app.py                      ponto de entrada do Streamlit
redacao/
  config.py                 caminhos e constantes
  dados.py                  download, limpeza e separação por tema
  entrada.py                texto que o modelo lê (tema + redação)
  modelo.py                 mmBERT-small com a camada de regressão e previsão das notas
  treino.py                 ajuste fino e avaliação no teste
  exportar.py               conversão para ONNX (navegador)
  avaliacao.py              métricas e referência "chutar a média"
  paginas/                  páginas do app (correção, como usar e área do programador)
tests/                      testes automatizados
data/resultados.csv         resultados dos modelos no conjunto de teste
```

## Dados e modelos

- **Essay-BR estendido:** Marinho, J.; Anchiêta, R.; Moura, R. *Essay-BR: a Brazilian Corpus to Automatic Essay
  Scoring Task*. Journal of Information and Data Management, v. 13, n. 1, 2022.
  [github.com/lplnufpi/essay-br](https://github.com/lplnufpi/essay-br), licença MIT.
- **Modelo base:** [jhu-clsp/mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small), licença MIT.
- **Modelo da branch `main`:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), licença Apache-2.0.

## Limitações

- O modelo capta tendências reais, mas **não substitui um corretor**. Use a nota como referência para treinar.
- Ele tende a puxar as notas para o meio da escala, porque notas muito baixas ou muito altas são raras nos dados.
- A competência mais difícil para ele é a C5 (proposta de intervenção).
- Com 23 temas no teste, os números têm incerteza: outro sorteio de temas daria resultados um pouco diferentes.
- As redações vêm de um site de correção, não de provas reais do ENEM.

## Autor

Desenvolvido por **[rcardoo](https://github.com/rcardoo)**.

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
