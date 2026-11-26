# Conjunto de teste de OCR: CNH, RG e CPF

São 146 arquivos (JPG, JPEG, PNG e PDF) de documentos brasileiros **fictícios** para
avaliar o OCR e o índice de confiabilidade que ele devolve. Todos vêm do
[BID Sample Dataset](https://github.com/ricardobnjunior/Brazilian-Identity-Document-Dataset),
que já tem nomes, números e fotos sintéticos (os rostos vêm borrados do próprio BID).

**Cada arquivo tem uma pessoa diferente.** As 110 imagens e PDFs originais usam 110
documentos distintos do BID, sem repetir nome. Só a pasta `15_formatos` repete pessoas,
porque ela guarda cópias de imagens que já estão nas outras pastas.

| Grupo | Pasta | Arquivos |
|---|---|---|
| Documentos-base limpos | `00_limpo` | 24 |
| 13 cenários de foto ruim × 3 níveis (leve, médio e severo) × 2 pessoas | `01_…` a `13_…` | 78 |
| CNH com frente e verso na mesma página, em PDF | `14_cnh_frente_verso_pdf` | 8 |
| Os mesmos pixels em JPEG, PNG e PDF | `15_formatos` | 36 |

| Tipo | Faces | Arquivos |
|---|---|---|
| CNH | frente, verso, aberta, frente e verso no mesmo PDF | 64 |
| RG | verso (lado com os dados), aberto | 42 |
| CPF | frente, verso | 40 |

A **frente do RG** (foto e digital, sem dados) ficou de fora porque o sistema só lê o lado
com os dados. O RG aberto continua no conjunto, porque mostra o lado com os dados junto com
a frente, e é comum o usuário fotografar o documento assim.

Passaporte não está incluído: o BID não tem passaporte e não encontramos um dataset
público de passaporte brasileiro.

## Estrutura

```
dataset-ocr-documentos/
├── manifest.csv          # uma linha por arquivo; é o índice do conjunto
├── gabarito/             # JSON com o texto esperado de cada documento
├── imagens/
│   ├── 00_limpo/                  # originais do BID, sem alteração
│   ├── 01_desfoque_foco/ … 13_celular_ruim/
│   ├── 14_cnh_frente_verso_pdf/   # PDFs A4 com frente e verso da CNH
│   └── 15_formatos/               # cópias .jpeg/.png/.pdf de 12 imagens das pastas acima
├── previews/             # uma grade por pasta, para conferir as imagens rapidamente
└── gerar_dataset.py      # script que gera tudo (reprodutível)
```

Os nomes dos arquivos seguem o padrão `NNN_<classe>_<cenario>_<nivel>.<ext>`, por exemplo
`033_RG_Aberto_tremido_medio.jpg`. Em `15_formatos`, cada arquivo tem o mesmo nome do
original, mudando só a extensão: `001_CNH_Frente_limpo.png` é uma cópia de
`00_limpo/001_CNH_Frente_limpo.jpg`.

## manifest.csv

| Coluna | Conteúdo |
|---|---|
| `arquivo`, `formato` | Caminho relativo e formato: `jpg`, `jpeg`, `png` ou `pdf`. |
| `tipo_documento`, `face` | Valores `CNH`/`RG`/`CPF` e `frente`/`verso`/`aberto`/`frente_e_verso`. |
| `cenario`, `nivel`, `severidade` | Tipo de degradação e intensidade: `limpo`=0, `leve`=1, `medio`=2, `severo`=3. |
| `nome`, `cpf`, `data_nascimento`, `rg` | Valores esperados. Ficam vazios em faces sem dados pessoais (verso da CNH e do CPF). |
| `gabarito` | JSON com os campos e **todas** as linhas de texto do documento (`textos`). |
| `classe_bid`, `bid_id`, `origem_bid` | Origem no BID. |
| `parametros` | Parâmetros usados na degradação ou na montagem do PDF. |
| `variante_de` | Preenchida só em `15_formatos`: aponta para o `.jpg` original. |

## Cenários de foto ruim (01 a 13)

| # | Cenário | O que simula |
|---|---|---|
| 01 | `desfoque_foco` | Câmera fora de foco. |
| 02 | `tremido` | Mão tremendo (motion blur). |
| 03 | `baixa_resolucao` | Câmera ruim ou zoom digital. |
| 04 | `compressao_whatsapp` | Imagem reduzida e recomprimida; no nível severo o JPEG tem qualidade 6. |
| 05 | `pouca_luz` | Ambiente escuro, com ruído de sensor e luz amarelada. |
| 06 | `reflexo_flash` | Reflexo de flash no plástico, posicionado em cima do nome ou do CPF. |
| 07 | `sombra` | Sombra da mão ou do celular. |
| 08 | `perspectiva` | Foto inclinada sobre a mesa, com o documento pequeno no quadro. |
| 09 | `rotacao` | Documento girado até 30°. |
| 10 | `enquadramento_cortado` | Documento cortado na borda e dedo cobrindo os dados. |
| 11 | `fotocopia` | Foto de uma xerox: preto e branco, alto contraste, falhas de toner. |
| 12 | `papel_desgastado` | Documento dobrado, manchado e gasto. |
| 13 | `celular_ruim` | Combinação de enquadramento torto, luz ruim, desfoque, ruído e JPEG. |

As imagens do BID já vêm em orientações variadas (90° e 180°), inclusive em `00_limpo`.

## CNH com frente e verso no mesmo PDF (14)

Cada PDF tem uma página A4 com a frente e o verso da CNH em tamanho real (86 mm de
largura) e os cartões na posição normal de leitura. Todos os PDFs são escaneados ou
fotografados, ou seja, imagem sem camada de texto.

| Nível | Como foi montado |
|---|---|
| limpo | Scanner, A4 retrato, frente em cima e verso embaixo, 200 dpi. |
| limpo | Scanner, A4 paisagem, frente e verso lado a lado, 200 dpi. |
| leve | Scanner a 150 dpi, com os cartões levemente tortos. |
| leve | Paisagem, com o verso de cabeça para baixo. |
| médio | Xerox dos dois lados, escaneada. |
| médio | Foto dos dois cartões na mesa, salva em PDF por um app de celular. |
| severo | Scanner a 90 dpi com JPEG de qualidade 15. |
| severo | Foto ruim (torta, com reflexo e desfoque) salva em PDF. |

O gabarito (`gabarito/CNH_FrenteVerso_*.json`) traz os campos da frente e o texto das duas
faces. Frente e verso vêm de registros diferentes do BID, porque o BID não tem as duas
faces da mesma CNH separadas. Como o verso não tem os campos avaliados (nome, CPF e
nascimento), isso não afeta o teste.

## Formatos (15)

Doze imagens ganharam cópias em três formatos: um limpo de CNH frente, RG verso, CPF frente
e CNH aberta, e 8 degradadas de cenários variados. **Os pixels são os mesmos do `.jpg`
original:**

- `.jpeg`: os mesmos bytes do `.jpg`, só com outra extensão.
- `.png`: os mesmos pixels, salvos sem perdas.
- `.pdf`: página única com o JPEG original embutido, sem recompressão, a 200 dpi.

Por isso, o resultado do OCR (campos e índice) deve ser igual ao do original. Qualquer
diferença indica problema na leitura do formato, não na qualidade da imagem.

## Como avaliar o índice de confiabilidade

1. Rode o OCR em cada `arquivo` do manifest e guarde o índice e os campos extraídos.
2. Para cada campo, compare o valor extraído com o esperado. O CPF deve bater exatamente;
   para o nome, use a taxa de erro por caractere (CER). Todos os CPFs do gabarito têm
   dígitos verificadores válidos.
3. Faça quatro verificações:
   - **O índice cai conforme a severidade?** Use só as linhas com `variante_de` vazio, para
     não contar a mesma imagem duas vezes. Como cada nível usa pessoas diferentes, compare
     a **média por nível** (de todos os cenários ou por cenário), e não a mesma pessoa
     nível a nível. A média deve cair do nível 0 ao 3.
   - **O índice está calibrado?** Agrupe as imagens por faixa de índice e compare com a
     taxa real de acerto. O pior caso é índice alto com campo errado.
   - **O OCR rejeita o que deveria?** Imagens severas devem receber índice baixo ou ser
     recusadas, não ser lidas com erro e confiança alta.
   - **O formato muda o resultado?** Cada linha de `15_formatos` deve dar o mesmo
     resultado da linha apontada em `variante_de`.

## Limitações

- O gabarito traz o texto, mas não as caixas de posição. Os cenários que giram, cortam
  ou mudam a perspectiva da imagem invalidam as coordenadas originais do BID.
- O `nome` é encontrado pela proximidade com o rótulo "NOME" no gabarito do BID. Nomes
  quebrados em duas linhas são unidos, e documentos ambíguos ficam de fora da seleção.
- Algumas imagens degradadas no nível severo são ilegíveis de propósito, inclusive para
  uma pessoa. Nesse caso, o resultado esperado é um índice baixo.

## Como regerar

Requer [uv](https://docs.astral.sh/uv/), que instala `numpy`, `opencv` e `img2pdf`
automaticamente.

```sh
uv run gerar_dataset.py                    # mesmo resultado sempre (seed 42)
uv run gerar_dataset.py --seed 7           # outra seleção de documentos e outras degradações
uv run gerar_dataset.py --origem "/caminho/BID Dataset completo"
```

Para mudar o conjunto, ajuste estas listas no script:

| Lista | Controla |
|---|---|
| `COTAS` | Documentos-base por classe. |
| `CENARIOS` | Cenários de foto ruim. |
| `CNH_PDF` | Montagens de PDF com frente e verso. |
| `FORMATOS_LIMPOS` e `FORMATOS_DEGRADADOS` | Imagens que ganham cópia em outros formatos. |

## Citação do BID

Soares, Á.; das Neves Junior, R.; Bezerra, B. *BID Dataset: a challenge dataset for
document processing tasks*. SIBGRAPI 2020 (Anais Estendidos).
DOI [10.5753/sibgrapi.est.2020.12997](https://doi.org/10.5753/sibgrapi.est.2020.12997).
