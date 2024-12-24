
# Assistente de Análise de Significância de Impactos em Estudos de Impacto Ambiental

## Introdução

Este relatório apresenta um sistema desenvolvido para apoiar a análise de significância de impactos em Estudos de Impacto Ambiental (EIA) e Relatórios de Impacto Ambiental (RIMA). O objetivo principal é otimizar e automatizar a identificação e extração de informações relacionadas à determinação de significância de impactos, proporcionando maior agilidade e confiabilidade ao processo.

## Descrição do Sistema

O sistema desenvolvido utiliza um pipeline de análise baseado em tecnologias de processamento de linguagem natural (NLP) e reconhecimento óptico de caracteres (OCR). Ele permite a análise detalhada de documentos em formato PDF, sejam eles textuais ou digitalizados, para identificar trechos relacionados à significância de impactos ambientais.

As principais funcionalidades incluem:
- Processamento de documentos PDF utilizando OCR para documentos digitalizados.
- Extração de trechos relevantes por meio de modelos de linguagem natural treinados em documentos ambientais.
- Geração de resultados em formato estruturado (JSON ou CSV).
- Disponibilização de uma interface web para análise automatizada de arquivos.

## Metodologia

1. **Carregamento de Documentos**:
   - O sistema aceita arquivos PDF como entrada. Documentos digitalizados são processados usando OCR para conversão em texto legível.

2. **Identificação de Trechos Relevantes**:
   - Palavras-chave relacionadas a "significância", "importância" e "relevância" são usadas como ponto de partida para a extração.
   - Modelos de NLP (como o spaCy) identificam sentenças e parágrafos relevantes.

3. **Classificação e Estruturação**:
   - Informações estruturadas sobre o empreendimento, órgãos fiscalizadores e consultorias são extraídas e organizadas em tabelas.

4. **Exportação de Resultados**:
   - Os resultados podem ser exportados em formatos adequados para análises subsequentes, como CSV ou JSON.

## Resultados Esperados

- Redução do tempo e custo na análise documental.
- Aumento da precisão na identificação de informações críticas.
- Contribuição para a padronização da análise de EIAs/RIMAs.

## Conclusão

O sistema apresentado representa uma inovação na área de avaliação de impacto ambiental, promovendo maior eficiência e confiabilidade. Ele é uma ferramenta valiosa para profissionais e pesquisadores envolvidos no estudo e regulação de impactos ambientais.

---

## Anexo: Código-Fonte

Segue o código-fonte completo utilizado no sistema, acompanhado de uma descrição mais detalhada de suas funções.

### Arquivo: `ocr.py`

**Descrição:** Este módulo utiliza OCR para extrair texto de documentos PDF digitalizados. Ele converte cada página do documento em uma imagem e aplica OCR para obter o texto.

```python
import multiprocessing
import traceback

from tempfile import TemporaryDirectory
from typing import Optional, Dict, Iterator

from langchain_community.document_loaders.pdf import BasePDFLoader
from langchain_core.document_loaders import BaseBlobParser
from langchain_core.documents import Document
from langchain_core.documents.base import Blob
from pdf2image import convert_from_bytes


class OCRPdfLoader(BasePDFLoader):
    def __init__(self,
                 file_path,
                 headers: Optional[Dict] = None, ):
        try:
            import pytesseract
            from pdf2image import convert_from_path
            from PIL import Image
        except ImportError:
            raise ImportError(
                "Some required package not found, please install it with `pip install pytesseract pdf2image pillow`"
            )
        super().__init__(file_path, headers=headers)
        self.parser = OCRPdfParser()

    def lazy_load(
            self,
    ) -> Iterator[Document]:
        blob = Blob.from_path(self.file_path)  # type: ignore[attr-defined]
        yield from self.parser.parse(blob)


class OCRPdfParser(BaseBlobParser):
    """Load `PDF` using OCR"""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:  # type: ignore[valid-type]
        """Lazily parse the blob."""
        try:
            import pytesseract
            from pdf2image import convert_from_path
            from PIL import Image
        except ImportError:
            raise ImportError(
                "Some required package not found, please install it with `pip install pytesseract pdf2image pillow`"
            )

        def _extract_text_from_page(page: str) -> str:
            """
            Recognize the text as string in image using pytesseract
            """
            text = str((pytesseract.image_to_string(Image.open(page))))

            return text.replace("-\n", "")

        image_file_list = []

        with blob.as_bytes_io() as pdf_file_obj:  # type: ignore[attr-defined]
            _bytes = pdf_file_obj.read()
            thread_count = multiprocessing.cpu_count() - 2
            if thread_count <= 0:
                thread_count = 1
            pdf_pages = []
            try:
                pdf_pages = convert_from_bytes(_bytes, 200, thread_count=thread_count)
            except Exception:
                print(traceback.format_exc())
                exit(137)

        with TemporaryDirectory() as tempdir:
            for page_enumeration, page in enumerate(pdf_pages, start=1):
                filename = f'{tempdir}/page_{page_enumeration:04}.jpg'
                page.save(filename, "JPEG")
                image_file_list.append(filename)

            yield from [
                Document(
                    page_content=_extract_text_from_page(page=page),
                    metadata={
                        "source": blob.source,
                        "page": page_number},  # type: ignore[attr-defined]
                )
                for page_number, page in enumerate(image_file_list)
            ]

```

### Arquivo: `requirements.txt`

**Descrição:** Contém as dependências necessárias para o funcionamento do sistema.

```python
httpx~=0.28.0
langchain-community~=0.3.8
langchain-core~=0.3.21
langchain-openai~=0.2.10
langchain-text-splitters~=0.3.2
faiss-cpu
fastapi[standard]~=0.115.5
pandas~=2.2.3
pdf2image
pillow
pydantic~=2.10.2
PyPDF
pytesseract
python-multipart
spacy~=3.8.2

```

### Arquivo: `main.py`

**Descrição:** Este é o arquivo principal do sistema. Ele processa os documentos PDF, aplica análise de NLP e retorna os resultados estruturados. Também permite a execução como uma API web.

```python
import datetime
import os
import sys
import tempfile
import traceback
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ocr import OCRPdfLoader
from models import KeyInfo, KeyAnalysis, ExtractionInfoData, ExtractionAnalysisData
from preprocessment import get_relevant_pages

keywords = [
    'significância',
    'relevância',
    'importância'  # FIXME Utilizar nomes compostos para Importância
]

loaders = [
    PyPDFLoader,
    OCRPdfLoader
]


def get_rag_extractor(extractor, text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=4000,
        chunk_overlap=200
    )
    documents = text_splitter.split_documents(text)
    if len(documents) == 0:
        return None
    vectorstore = FAISS.from_documents(documents,
                                       embedding=OpenAIEmbeddings(
                                           model="text-embedding-3-large"
                                       ))

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 1}
    )

    rag_extractor = {
                        "text": retriever | (lambda docs: docs[0].page_content)  # fetch content of top doc
                    } | extractor

    return rag_extractor


def load_pdf(loader_class, filepath):
    loader = loader_class(filepath)
    try:
        return loader.load()
    except Exception:
        print(traceback.format_exc())
        return None


def analyse_document(filepath, info_extractor, analysis_extractor, use_nlp):
    pages = []
    relevant_pages = []

    current_loader = loaders.pop(0)
    while current_loader is not None:
        print(f"Using PDF loader: {current_loader.__name__}")
        pages = load_pdf(current_loader, filepath)
        if pages is None:
            print("No pages found")
            try:
                current_loader = loaders.pop(0)
            except IndexError:
                current_loader = None
        else:
            print(f'Initial pages: {len(pages)}')
            relevant_pages = get_relevant_pages(pages=pages,
                                                keywords=keywords,
                                                use_nlp=use_nlp)
            print(f'Removed pages: {len(pages) - len(relevant_pages)}')
            print(f'Final pages: {len(relevant_pages)}')
            if len(relevant_pages) == 0:
                print("Couldn't extract relevant pages")
                try:
                    current_loader = loaders.pop(0)
                except IndexError:
                    current_loader = None
            else:
                current_loader = None

    if pages is None:
        return None, None

    page_limit = max(len(pages) * 0.1, 50)
    extractor = get_rag_extractor(info_extractor, [page for i, page in enumerate(pages) if i < page_limit])
    if extractor is not None:
        results = extractor.invoke(
            "Informações chave relacionadas ao empreendimento, a empresa de consultoria e o órgão de fiscalização")
        if results is not None and len(results.key_infos) > 0:
            infos = results.key_infos[0]
        else:
            infos = None
    else:
        infos = None

    extractor = get_rag_extractor(analysis_extractor, [page for i, page in relevant_pages])
    if extractor is not None:
        results = extractor.invoke(
            "Informações chave relacionadas à significância do impacto ambiental")
        if results is not None and len(results.key_analyses) > 0:
            analyses = results.key_analyses[0]
        else:
            analyses = None
    else:
        analyses = None

    return infos, analyses


def add_to_dataframe(df, filename: str, info: KeyInfo, analysis: KeyAnalysis):
    if info is not None:
        infos = [info.uf, info.document_year, info.process_code, info.agency_name,
                 info.company_type, info.name, info.consulting_name, info.document_type]
    else:
        infos = [None for _ in range(8)]

    if analysis is not None:
        analyses = [analysis.show_impact, analysis.justification, analysis.concept, analysis.definition,
                    analysis.structure, None, analysis.follows_structure, None, None, None, None,
                    analysis.evidence]
    else:
        analyses = [None for _ in range(12)]

    df.loc[-1] = [filename] + infos + analyses
    df.index = df.index + 1
    return df.sort_index()


def main(dir_path=None, filepath=None, use_nlp=True):
    info_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você, falante em Português do Brasil, é um especialista em analisar os textos de Relatórios de Impacto Ambiental (RIMA) e extrair informações relativas ao empreendimento analisado, do processo de fiscalização, do órgão de fiscalização e da empresa de consultoria."
                "Extraia somente informações informações relacionadas ao empreendimento, sobre a fiscalização e seu respectivo órgão fiscalizador, assim como sobre a empresa de consultoria. Se não houver informações relevantes, sempre retorne uma mensagem dizendo que não há informações sobre o tema."
                "Prefira sempre utilizar as mesmas palavras e termos de acordo com os utilizados no texto ao invés de utilizar sinônimos.",
            ),
            ("human", "{text}"),
        ]
    )

    analysis_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Você, falante em Português do Brasil, é um especialista em analisar os textos de Relatórios de Impacto Ambiental (RIMA) e extrair características relacionadas à significância do impacto dentro de um documento."
                "Extraia somente informações relacionadas à análise da significância (e possíveis sinônimos utilizados). Se não houver informações relevantes, sempre retorne uma mensagem dizendo que não há informações sobre o tema.",
            ),
            ("human", "{text}"),
        ]
    )

    llm = ChatOpenAI(
        # Consider benchmarking with a good model to get
        # a sense of the best possible quality.
        model="gpt-4o",
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        # Remember to set the temperature to 0 for extractions!
        temperature=0,
    )

    info_extractor = info_prompt | llm.with_structured_output(
        schema=ExtractionInfoData,
        method="function_calling",
        include_raw=False,
    )

    analysis_extractor = analysis_prompt | llm.with_structured_output(
        schema=ExtractionAnalysisData,
        method="function_calling",
        include_raw=False,
    )

    if filepath is not None:
        infos, analyses = analyse_document(filepath, info_extractor, analysis_extractor, use_nlp)
        response = {}
        if infos is not None:
            for info in infos:
                print(info)
            response.update(infos.model_dump())
        if analyses is not None:
            for analysis in analyses:
                print(analysis)
            response.update(analyses)
            return response
    elif dir_path is not None:
        df = pd.DataFrame(
            columns=['Nome do Arquivo', 'Estado', 'Ano', 'Processo', 'Órgão', 'Tipo de empreendimento', 'Empreendedor',
                     'Consultoria Responsável', 'Tipo de documento',
                     'Explicita o julgamento de impactos?',
                     'Julgamento dos impactos com justificativa?',
                     'Aborda determinação da significância?',
                     'Tem definição de significância?',
                     'Tem estrutura para determinação da significância?',
                     'Observações sobre a estrutura para determinação da significância',
                     'Segue a definição de forma coerente?', 'Observações analíticas', 'Categorização',
                     'Anotações', 'Categorias artigo', 'Recortes'])
        for path in Path(dir_path).rglob('*'):
            if path.suffix.lower() == ".pdf":
                print(f'Processing {path}')
                try:
                    infos, analyses = analyse_document(path, info_extractor, analysis_extractor, use_nlp)
                    df = add_to_dataframe(df, path, infos, analyses)
                except Exception:
                    print("Not added to dataframe")

        df.to_csv(f'analise-{datetime.datetime.now().isoformat()}.csv', index=False)


if __name__ == "__main__":
    import argparse

    # TODO Add option to load multiple PDF files and analyse as one.
    parser = argparse.ArgumentParser(description='Create a EIA Analyser schema')
    parser.add_argument('--report',
                        metavar='path', required=False,
                        help='the path to report file')
    parser.add_argument('--dir',
                        metavar='path', required=False,
                        help='the path to the directory with report files')
    parser.add_argument('--use_nlp_preprocessing',
                        metavar='False', required=False,
                        default=True, help='uses NLP for preprocessing')
    args = parser.parse_args()

    if args.report is None and args.dir is None:
        sys.exit("You must pass either --report or --dir")

    main(
        dir_path=args.dir,
        filepath=args.report,
        use_nlp=args.use_nlp_preprocessing if not isinstance(args.use_nlp_preprocessing,
                                                             str) else args.use_nlp_preprocessing.lower() == 'true'
    )
    # Test API
    # import httpx
    #
    # url = 'http://127.0.0.1:8000/upload'
    # file = {'file': open(args.report, 'rb')}
    # resp = httpx.post(url=url, files=file, timeout=1500)
    # print(resp.json())

app = FastAPI()


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        return HTMLResponse({"error": "Only PDF files are supported"}, status_code=400)

    with tempfile.TemporaryDirectory() as tmp_dir:
        try:
            tmp_file = Path(tmp_dir + "/" + file.filename)
            with open(tmp_file, 'wb') as f:
                while contents := file.file.read(1024 * 1024):
                    f.write(contents)
        except Exception:
            raise HTTPException(status_code=500, detail='Could not process file')

        analyses = main(None, tmp_file, True)
        os.remove(tmp_file)

    return analyses

```

### Arquivo: `preprocessment.py`

**Descrição:** Este módulo realiza o pré-processamento de documentos, identificando páginas relevantes com base em palavras-chave e utilização de NLP.

```python
import re

import spacy

nlp = None


def get_nlp():
    global nlp

    if nlp is None:
        # TODO python -m spacy download pt_core_news_lg
        nlp = spacy.load("pt_core_news_lg")
        return nlp

    return nlp


def is_relevant(text, keyword, use_nlp):
    if not use_nlp:
        return keyword in text, text
    else:
        nlp_ = get_nlp()
        doc = nlp_(text)

        relevant = False
        for sent in doc.sents:
            relevant = relevant or keyword in sent.text

        return relevant


def get_relevant_pages(pages, keywords, use_nlp=False):
    keywords = [keyword.lower() for keyword in keywords]

    relevant_pages = []
    relevant_pages_text = {}

    for keyword in keywords:
        relevant_pages, relevant_pages_text = get_relevant_pages_by_keyword(pages, keyword, use_nlp)
        if len(relevant_pages) < len(pages):
            break

    relevant_pages.sort()

    return [(key, relevant_pages_text[key]) for key in relevant_pages]


def get_relevant_pages_by_keyword(pages, keyword, use_nlp):
    relevant_pages = []
    relevant_pages_document = {}

    previous_page = None
    previous_page_document = None
    add_next = False

    for i, document in enumerate(pages):
        text = clean_text(document.page_content)
        text = text.lower()

        if add_next and len(text) > 0:
            relevant_pages.append(i)
            relevant_pages_document[i] = document
            add_next = False

        if is_relevant(text, keyword, use_nlp):
            if previous_page is not None and len(clean_text(previous_page_document.page_content)) > 0:
                relevant_pages.append(previous_page)
                relevant_pages_document[previous_page] = previous_page_document
            relevant_pages.append(i)
            relevant_pages_document[i] = document
            add_next = True

        previous_page = i
        previous_page_document = document
    relevant_pages = list(set(relevant_pages))
    return relevant_pages, relevant_pages_document


def clean_text(text):
    text = re.sub("\n\n+", "\n", text)
    text = re.sub(r'\s+', ' ', text)  # Substitui múltiplos espaços por um único
    text = re.sub(r'[^\w\s,.!?;]', '', text)  # Remove caracteres especiais, mantendo pontuações básicas
    text = text.strip()

    return text

```

---
