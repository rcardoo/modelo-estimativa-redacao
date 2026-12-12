# Nota da redação ENEM

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Modelo](https://img.shields.io/badge/modelo-Qwen3--1.7B%20%2B%20QLoRA-7c3aed)
![Streamlit](https://img.shields.io/badge/app-Streamlit-ff4b4b)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green)

Estimativa da nota da redação do ENEM em cada uma das **cinco competências** (0 a 200), com um modelo de
linguagem ajustado por **aprendizado supervisionado**. O aluno informa o tema e cola a redação, e o app mostra a
nota estimada de cada competência e o erro médio do modelo.

> Projeto de estudo de Aprendizado de Máquina supervisionado. Não tem ligação com o INEP nem com o MEC, e a nota
> é uma estimativa, não a nota oficial do ENEM.

## Funcionalidades

- Nota estimada de cada competência e da nota total, arredondada para as notas válidas (0, 40, ..., 200).
- Erro médio do modelo em cada competência, medido em temas que ele nunca viu.
- A redação é lida **inteira**, sem cortes.
- Página "Como usar", em linguagem simples, e "Área do programador", com a metodologia e os resultados.

## Como funciona

| Etapa | O que acontece |
|---|---|
| Dados | 6.564 redações do Essay-BR estendido, depois da limpeza, com as notas das 5 competências |
| Entrada | `Tema: <título do tema>` seguido do texto da redação |
| Modelo | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) com uma camada de regressão de 5 saídas |
| Ajuste fino | QLoRA: modelo em 4 bits e adaptadores LoRA (rank 16) treinados em todas as projeções, cerca de 1% dos parâmetros |
| Treino | 1 época, erro quadrático médio, taxa de aprendizado 5e-5, 8 redações por passo |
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

Conjunto de teste: 943 redações de 23 temas que o modelo nunca viu.

| Competência | Erro médio: chute da média | Erro médio: modelo | QWK do modelo |
|---|---:|---:|---:|
| C1 · Domínio da norma culta | 24 | **21** | 0,32 |
| C2 · Compreensão do tema e do gênero | 34 | **28** | 0,32 |
| C3 · Seleção e organização das informações | 33 | **29** | 0,33 |
| C4 · Coesão textual | 39 | **31** | 0,40 |
| C5 · Proposta de intervenção | 51 | **47** | 0,28 |
| **Nota total** | 172 | **136** | **0,42** |

- O modelo erra cerca de **21% menos** que o chute na nota total.
- O **QWK** (kappa quadrático ponderado) mede a concordância com os corretores: 0 é nenhuma e 1 é perfeita.
  O modelo chega a 0,42, uma concordância moderada. Corretores humanos costumam ficar entre 0,6 e 0,8.
- Em 31% das redações, o modelo acerta a nota total com erro de até 40 pontos.

## Instalação

Requisitos: Python 3.12+ e uma placa de vídeo **NVIDIA** com pelo menos 4 GB e CUDA.

```bash
git clone https://github.com/rcardoo/modelo-estimativa-redacao.git
cd modelo-estimativa-redacao
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux e macOS
pip install -r requirements.txt
```

## Uso

```bash
python -m redacao.dados       # baixa o Essay-BR, limpa e separa por tema (data/redacoes.csv)
python -m redacao.treino      # treina e avalia no teste (cerca de 1h30 numa RTX 3050 de 4 GB)
streamlit run app.py          # abre o app
```

- O treino salva os adaptadores em `modelos/qwen3-1.7b-qlora/` e os resultados em `data/resultados.csv`.
- O modelo base (cerca de 4 GB) é baixado do Hugging Face na primeira execução.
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
  modelo.py                 Qwen3-1.7B em 4 bits com LoRA e previsão das notas
  treino.py                 treino com QLoRA e avaliação no teste
  avaliacao.py              métricas e referência "chutar a média"
  paginas/                  páginas do app (correção, como usar e área do programador)
tests/                      testes automatizados
data/resultados.csv         resultados no conjunto de teste
```

## Dados

- **Essay-BR estendido:** Marinho, J.; Anchiêta, R.; Moura, R. *Essay-BR: a Brazilian Corpus to Automatic Essay
  Scoring Task*. Journal of Information and Data Management, v. 13, n. 1, 2022.
  [github.com/lplnufpi/essay-br](https://github.com/lplnufpi/essay-br), licença MIT.
- **Modelo base:** [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), licença Apache-2.0.

## Limitações

- O modelo capta tendências reais, mas **não substitui um corretor**. Use a nota como referência para treinar.
- Ele tende a puxar as notas para o meio da escala, porque notas muito baixas ou muito altas são raras nos dados.
- A competência mais difícil para ele é a C5 (proposta de intervenção).
- Com 23 temas no teste, os números têm incerteza: outro sorteio de temas daria resultados um pouco diferentes.
- As redações vêm de um site de correção, não de provas reais do ENEM.
- O app precisa de uma placa de vídeo NVIDIA, por isso não roda em hospedagens gratuitas sem GPU.

## Autor

Desenvolvido por **[rcardoo](https://github.com/rcardoo)**.

## Licença

Distribuído sob a licença MIT. Veja [LICENSE](LICENSE).
