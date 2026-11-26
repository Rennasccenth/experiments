#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "opencv-python-headless>=4.9", "img2pdf>=0.5"]
# ///
"""Gera um conjunto de teste de OCR (CNH, RG, CPF) a partir do BID Sample Dataset.

Cada documento-base aparece limpo e em versões degradadas (leve/medio/severo) que simulam
fotos ruins de celular. Algumas imagens também saem em JPEG/PNG/PDF, e há PDFs de CNH com
frente e verso na mesma página. Saída: imagens/, gabarito/, previews/ e manifest.csv.

Uso:
    uv run gerar_dataset.py [--origem "~/Downloads/BID Sample Dataset"] [--destino .] [--seed 42]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import img2pdf
import numpy as np

NIVEIS = ("leve", "medio", "severo")

# Quantos documentos-base (limpos) por classe do BID. A frente do RG fica de fora:
# não tem dados pessoais e o sistema só lê o lado com os dados.
COTAS = {
    "CNH_Frente": 4, "CNH_Aberta": 3, "CNH_Verso": 2,
    "CPF_Frente": 4, "CPF_Verso": 2,
    "RG_Verso": 6, "RG_Aberto": 3,
}
# Classes com dados pessoais: só entram documentos cujo gabarito tenha todos estes campos.
CAMPOS_OBRIGATORIOS = {
    "CNH_Frente": ("nome", "cpf", "data_nascimento"),
    "CNH_Aberta": ("nome", "cpf", "data_nascimento"),
    "CPF_Frente": ("nome", "cpf", "data_nascimento"),
    "RG_Verso": ("nome", "rg", "data_nascimento"),
    "RG_Aberto": ("nome", "rg", "data_nascimento"),
}
# Cada combinação (cenário, nível) degrada 2 documentos de pessoas diferentes, nunca repetidas
# no conjunto: um de uma classe "rica" em dados e um de qualquer classe, em rodízio.
CLASSES_A = ["CNH_Frente", "RG_Verso", "CPF_Frente", "CNH_Aberta", "RG_Aberto"]
CLASSES_B = ["RG_Verso", "CPF_Frente", "CNH_Frente", "RG_Aberto", "CNH_Verso",
             "CNH_Aberta", "CPF_Verso"]

# ---------------------------------------------------------------- leitura do BID

POLY_RE = re.compile(r"^\[([^\]]*)\],\s*\[([^\]]*)\],\s*-?\d+,\s*-?\d+,\s?(.*)$")
CPF_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
DATA_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
RG_RE = re.compile(r"^\d{1,2}\.\d{3}\.\d{3}-[\dX]$")
NOME_RE = re.compile(r"^[A-ZÀ-Ü' ]+$")
ROTULO_NASCIMENTO = {"CNH": "DATA NASCIMENTO", "CPF": "NASCIMENTO", "RG": "DATA DE NASCIMENTO"}
FACE = {"Frente": "frente", "Verso": "verso", "Aberta": "aberto", "Aberto": "aberto",
        "FrenteVerso": "frente_e_verso"}


@dataclass
class Linha:
    texto: str
    caixa: tuple[float, float, float, float]  # x0, y0, x1, y1

    def distancia(self, outra: Linha) -> float:
        """Menor distância entre as duas caixas (0 se encostam)."""
        dx = max(outra.caixa[0] - self.caixa[2], self.caixa[0] - outra.caixa[2], 0)
        dy = max(outra.caixa[1] - self.caixa[3], self.caixa[1] - outra.caixa[3], 0)
        return float(np.hypot(dx, dy))


@dataclass
class Doc:
    classe: str
    bid_id: str
    imagem: Path
    linhas: list[Linha]
    campos: dict[str, str] = field(default_factory=dict)
    origem_bid: str = ""

    def __post_init__(self) -> None:
        self.origem_bid = self.origem_bid or f"{self.classe}/{self.imagem.name}"

    @property
    def tipo(self) -> str:
        return self.classe.split("_")[0]

    @property
    def face(self) -> str:
        return FACE[self.classe.split("_")[1]]

    @property
    def chave(self) -> str:
        return f"{self.classe}_{self.bid_id}"

    @property
    def alvo(self) -> tuple[float, float] | None:
        """Centro da caixa do primeiro dado pessoal encontrado (nome, CPF, RG ou nascimento)."""
        for campo in ("nome", "cpf", "rg", "data_nascimento"):
            valor = self.campos.get(campo)
            if not valor:
                continue
            for ln in self.linhas:
                # nome quebrado em duas linhas: a primeira linha é o começo do nome
                if valor in ln.texto or (campo == "nome" and valor.startswith(ln.texto + " ")):
                    x0, y0, x1, y1 = ln.caixa
                    return (x0 + x1) / 2, (y0 + y1) / 2
        return None


def ler_linhas(p: Path) -> list[Linha]:
    """Lê o *_gt_ocr.txt do BID (cp1252; caixas retangulares ou poligonais)."""
    linhas = []
    for ln in p.read_bytes().decode("cp1252").splitlines()[1:]:
        if not ln.strip():
            continue
        if m := POLY_RE.match(ln):
            xs = [float(v) for v in m.group(1).split(",")]
            ys = [float(v) for v in m.group(2).split(",")]
            linhas.append(Linha(m.group(3).strip(), (min(xs), min(ys), max(xs), max(ys))))
        else:
            x, y, w, h, texto = ln.split(",", 4)
            x, y, w, h = float(x), float(y), float(w), float(h)
            linhas.append(Linha(texto.strip(), (x, y, x + w, y + h)))
    return linhas


def cpf_valido(cpf: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", cpf)]
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for n in (9, 10):
        if (sum(d[i] * (n + 1 - i) for i in range(n)) * 10) % 11 % 10 != d[n]:
            return False
    return True


def valor_do_rotulo(linhas: list[Linha], rotulo: str, aceita) -> str | None:
    """Valor de um campo = candidato válido mais próximo do rótulo na imagem (a ordem das
    linhas no gt do BID não segue o layout). Descarta casos ambíguos, em que o segundo
    candidato está quase tão perto quanto o primeiro."""
    ancora = next((ln for ln in linhas if ln.texto == rotulo), None)
    if ancora is None:
        return None
    dist = sorted((ancora.distancia(c), c.texto) for c in linhas if aceita(c.texto))
    if not dist or (len(dist) > 1 and dist[0][0] >= 0.6 * dist[1][0]):
        return None
    return dist[0][1]


def extrair_campos(doc: Doc, rotulos: set[str]) -> dict[str, str]:
    if doc.classe not in CAMPOS_OBRIGATORIOS:
        return {}
    textos = [ln.texto for ln in doc.linhas]
    nome = valor_do_rotulo(doc.linhas, "NOME", lambda t: bool(
        NOME_RE.match(t)) and t not in rotulos and len(t.split()) >= 2)
    if nome:
        # Nomes longos quebram linha: o sobrenome restante vira uma linha de uma palavra
        # colada logo abaixo (ex.: "GOULARTE PANTAROTO LOSCALZO" + "MARTINS").
        linha = next(ln for ln in doc.linhas if ln.texto == nome)
        altura = min(linha.caixa[2] - linha.caixa[0], linha.caixa[3] - linha.caixa[1])
        nome = " ".join([nome] + [
            ln.texto for ln in doc.linhas
            if ln is not linha and " " not in ln.texto and NOME_RE.match(ln.texto)
            and ln.texto not in rotulos and linha.distancia(ln) < 1.5 * altura])
    campos = {
        "nome": nome,
        "data_nascimento": valor_do_rotulo(doc.linhas, ROTULO_NASCIMENTO[doc.tipo],
                                           lambda t: bool(DATA_RE.match(t))),
    }
    cpfs = {m for t in textos for m in CPF_RE.findall(t)}
    campos["cpf"] = next(iter(cpfs)) if len(cpfs) == 1 and cpf_valido(next(iter(cpfs))) else None
    if doc.tipo == "RG":
        rgs = {t for t in textos if RG_RE.match(t)}
        campos["rg"] = next(iter(rgs)) if len(rgs) == 1 else None
    return {k: v for k, v in campos.items() if v}


def carregar_bid(origem: Path) -> dict[str, list[Doc]]:
    por_classe: dict[str, list[Doc]] = {}
    for classe in COTAS:
        por_classe[classe] = [
            Doc(classe, gt.name[:8], origem / classe / f"{gt.name[:8]}_in.jpg", ler_linhas(gt))
            for gt in sorted((origem / classe).glob("*_gt_ocr.txt"))]
    # Texto fixo dos modelos (rótulos) = linhas que se repetem em 5+ documentos;
    # dados pessoais se repetem no máximo em 2-3 imagens da mesma pessoa.
    freq = Counter(t for ds in por_classe.values() for d in ds for t in {ln.texto for ln in d.linhas})
    rotulos = {t for t, n in freq.items() if n >= 5}
    for ds in por_classe.values():
        for d in ds:
            d.campos = extrair_campos(d, rotulos)
    return por_classe


class Sorteador:
    """Sorteia documentos sem repetir pessoa no conjunto inteiro (o BID às vezes tem a mesma
    pessoa em mais de uma imagem)."""

    def __init__(self, por_classe: dict[str, list[Doc]], rng: np.random.Generator) -> None:
        self.filas = {c: [ds[i] for i in rng.permutation(len(ds))] for c, ds in por_classe.items()}
        self.usados: set = set()

    def proximo(self, classe: str, ancora: str | None = None) -> Doc:
        exigidos = CAMPOS_OBRIGATORIOS.get(classe, ())
        fila = self.filas[classe]
        while fila:
            d = fila.pop()
            identidade = d.campos.get("nome") or tuple(ln.texto for ln in d.linhas)
            if (identidade in self.usados or not d.imagem.exists()
                    or not all(k in d.campos for k in exigidos)
                    or (ancora and not any(ln.texto == ancora for ln in d.linhas))):
                continue
            self.usados.add(identidade)
            return d
        raise SystemExit(f"{classe}: acabaram os documentos válidos; use o BID completo (--origem) "
                         "ou reduza COTAS/CENARIOS")

# ---------------------------------------------------------------- utilitários de imagem


def escala(img: np.ndarray) -> float:
    """Fator para que kernels em pixels valham o mesmo em imagens de tamanhos diferentes."""
    return min(img.shape[:2]) / 500.0


def kernel_disco(raio: float) -> np.ndarray:
    k = int(np.ceil(raio)) * 2 + 1
    y, x = np.mgrid[:k, :k] - k // 2
    ker = (x * x + y * y <= raio * raio).astype(np.float32)
    return ker / ker.sum()


def kernel_movimento(comprimento: float, angulo: float) -> np.ndarray:
    n = max(int(round(comprimento)), 3)
    ker = np.zeros((n, n), np.float32)
    ker[n // 2, :] = 1
    m = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), angulo, 1)
    ker = cv2.warpAffine(ker, m, (n, n))
    return ker / ker.sum()


def ruido(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    lum = rng.normal(0, sigma, (h, w, 1))
    cor = rng.normal(0, sigma * 0.5, (h, w, 3))
    return img + lum + cor


def ruido_baixa_freq(h: int, w: int, celula: int, rng: np.random.Generator) -> np.ndarray:
    pequeno = rng.normal(0, 1, (max(h // celula, 2), max(w // celula, 2))).astype(np.float32)
    return cv2.resize(pequeno, (w, h), interpolation=cv2.INTER_CUBIC)


def iluminacao_irregular(img: np.ndarray, forca: float, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = ((xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)) + 0.5
    vinheta = ((xx / w - 0.5) ** 2 + (yy / h - 0.5) ** 2) * 2
    fator = 1 - forca * np.clip(grad, 0, 1) - 0.5 * forca * vinheta
    return img * fator[..., None]


def jpeg(img: np.ndarray, qualidade: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)


def fundo(h: int, w: int, rng: np.random.Generator) -> tuple[np.ndarray, str]:
    tipo = str(rng.choice(["madeira", "mesa_clara", "tecido_escuro", "granito"]))
    base = {"madeira": (55, 95, 145), "mesa_clara": (212, 216, 218),
            "tecido_escuro": (48, 42, 38), "granito": (115, 115, 120)}[tipo]
    img = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
    baixa = ruido_baixa_freq(h, w, 60, rng)
    img += baixa[..., None] * 12
    if tipo == "madeira":
        yy = np.arange(h, dtype=np.float32)[:, None]
        veios = np.sin(yy / max(h * 0.012, 1) + baixa * 4 + ruido_baixa_freq(h, w, 8, rng) * 0.6)
        img += veios[..., None] * np.array([8, 14, 20], np.float32)
    elif tipo == "granito":
        img += cv2.GaussianBlur(rng.normal(0, 30, (h, w)).astype(np.float32), (0, 0), 1.2)[..., None]
    elif tipo == "tecido_escuro":
        img += (np.sin(np.arange(w, dtype=np.float32) * 1.7)[None, :] * 4)[..., None]
    img += rng.normal(0, 3, (h, w, 1))
    return img, tipo


def colocar_no_fundo(img: np.ndarray, rng: np.random.Generator, preenchimento: float,
                     jitter: float, angulo: float,
                     recorte: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Simula a foto do documento sobre uma superfície: rotação + perspectiva + enquadramento.
    `preenchimento` = fração do quadro ocupada pelo documento; a foto final tem resolução
    fixa, então documento menor no quadro = menos pixels por caractere. `recorte` (0..1)
    marca o que é documento quando `img` tem mais de um cartão com espaço entre eles."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    c = np.float32([w / 2, h / 2])
    t = np.deg2rad(angulo)
    rot = np.float32([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    dst = (src - c) @ rot.T + c
    dst += rng.uniform(-jitter, jitter, (4, 2)).astype(np.float32) * min(h, w)
    x0, y0 = dst.min(0)
    x1, y1 = dst.max(0)
    bw, bh = x1 - x0, y1 - y0
    cw, ch = int(bw / preenchimento), int(bh / preenchimento)
    folga = np.float32([cw - bw, ch - bh])
    dst += -np.float32([x0, y0]) + folga * rng.uniform(0.3, 0.7, 2).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    doc = cv2.warpPerspective(img, m, (cw, ch), flags=cv2.INTER_AREA)
    base = np.ones((h, w), np.float32) if recorte is None else recorte.astype(np.float32)
    mascara = cv2.warpPerspective(base, m, (cw, ch), flags=cv2.INTER_LINEAR)
    sombra = cv2.GaussianBlur(mascara, (0, 0), max(cw, ch) * 0.01)
    bg, tipo_fundo = fundo(ch, cw, rng)
    bg *= (1 - 0.35 * sombra)[..., None]
    out = bg * (1 - mascara[..., None]) + doc * mascara[..., None]
    lado = int(max(h, w) * 1.15)  # resolução da "câmera"
    f = lado / max(cw, ch)
    out = cv2.resize(out, (int(cw * f), int(ch * f)), interpolation=cv2.INTER_AREA)
    return out, {"fundo": tipo_fundo, "preenchimento": preenchimento,
                 "angulo": round(float(angulo), 1), "jitter_perspectiva": jitter}

# ---------------------------------------------------------------- cenários
# Cada cenário recebe (img float32 BGR, nível 0..2, rng, alvo) e devolve (img, parâmetros).
# `alvo` = centro (x, y) de um campo com dado pessoal, ou None: reflexo e dedo miram nele
# para cobrir dados de verdade em vez de área vazia.
# Parâmetros com chave "jpeg_qualidade" definem a qualidade do arquivo final.


def desfoque_foco(img, n, rng, alvo):
    raio = [1.4, 2.8, 5.0][n] * escala(img)
    return cv2.filter2D(img, -1, kernel_disco(raio)), {"raio_px": round(raio, 1)}


def tremido(img, n, rng, alvo):
    comp = [6, 13, 26][n] * escala(img)
    ang = float(rng.uniform(0, 180))
    return cv2.filter2D(img, -1, kernel_movimento(comp, ang)), {
        "comprimento_px": round(comp, 1), "angulo": round(ang, 1)}


def baixa_resolucao(img, n, rng, alvo):
    f = [0.5, 0.32, 0.2][n]
    h, w = img.shape[:2]
    pequeno = cv2.resize(img, (max(int(w * f), 1), max(int(h * f), 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(pequeno, (w, h), interpolation=cv2.INTER_LINEAR), {"fator_reducao": f}


def compressao_whatsapp(img, n, rng, alvo):
    f, q = [(0.85, 30), (0.6, 14), (0.42, 6)][n]
    h, w = img.shape[:2]
    out = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    return out, {"fator_reducao": f, "jpeg_qualidade": q}


def pouca_luz(img, n, rng, alvo):
    ganho, sigma = [(0.55, 6), (0.35, 12), (0.2, 20)][n]
    out = img * ganho * np.array([0.82, 0.95, 1.0], np.float32)  # luz amarelada
    out = ruido(out, sigma, rng)
    out = cv2.GaussianBlur(out, (0, 0), 0.7)  # "redução de ruído" do celular
    return out, {"ganho": ganho, "ruido_sigma": sigma, "jpeg_qualidade": 80}


def reflexo_flash(img, n, rng, alvo):
    h, w = img.shape[:2]
    raio = [0.15, 0.25, 0.38][n] * np.hypot(h, w)
    pico = [0.55, 0.85, 1.0][n]
    if alvo is not None:
        cx, cy = alvo[0] + rng.normal(0, 0.05 * w), alvo[1] + rng.normal(0, 0.05 * h)
    else:
        cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    ax, ay = rng.uniform(0.7, 1.4, 2)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    d2 = ((xx - cx) / (raio * ax)) ** 2 + ((yy - cy) / (raio * ay)) ** 2
    a = np.clip(pico * 1.4 * np.exp(-2.5 * d2), 0, 1)[..., None]
    return img + (255 - img) * a, {"raio_rel": [0.15, 0.25, 0.38][n], "intensidade": pico}


def sombra(img, n, rng, alvo):
    h, w = img.shape[:2]
    cobertura, escuro = [(0.3, 0.35), (0.45, 0.55), (0.6, 0.75)][n]
    borda = int(rng.integers(4))
    a, b = rng.uniform(-0.1, 0.4), rng.uniform(0.6, 1.1)
    p1, p2 = rng.uniform(0.6, 1.4, 2) * cobertura
    pts = {0: [(a * w, 0), (b * w, 0), (b * w, p2 * h), (a * w, p1 * h)],
           1: [(w, a * h), (w, b * h), (w - p2 * w, b * h), (w - p1 * w, a * h)],
           2: [(a * w, h), (b * w, h), (b * w, h - p2 * h), (a * w, h - p1 * h)],
           3: [(0, a * h), (0, b * h), (p2 * w, b * h), (p1 * w, a * h)]}[borda]
    mascara = np.zeros((h, w), np.float32)
    cv2.fillPoly(mascara, [np.int32(pts)], 1.0)
    mascara = cv2.GaussianBlur(mascara, (0, 0), 0.03 * np.hypot(h, w))
    out = img * (1 - escuro * mascara)[..., None]
    return iluminacao_irregular(out, 0.1, rng), {"cobertura": cobertura, "escurecimento": escuro}


def perspectiva(img, n, rng, alvo):
    preench, jitter = [(0.85, 0.06), (0.7, 0.13), (0.5, 0.22)][n]
    out, p = colocar_no_fundo(img, rng, preench, jitter, rng.uniform(-3, 3))
    return out, p | {"jpeg_qualidade": 88}


def rotacao(img, n, rng, alvo):
    ang = [5, 13, 30][n] * rng.choice([-1, 1])
    out, p = colocar_no_fundo(img, rng, 0.85, 0.01, ang)
    return out, p | {"jpeg_qualidade": 88}


def enquadramento_cortado(img, n, rng, alvo):
    h, w = img.shape[:2]
    corte = [0.07, 0.15, 0.25][n]
    bordas = rng.choice(4, size=[1, 2, 2][n], replace=False)
    t, b, l, r = 0, h, 0, w
    for e in bordas:
        frac = corte * rng.uniform(0.8, 1.2)
        if e == 0:
            t = int(h * frac)
        elif e == 1:
            b = int(h * (1 - frac))
        elif e == 2:
            l = int(w * frac)
        else:
            r = int(w * (1 - frac))
    out = img[t:b, l:r].copy()
    p = {"corte_rel": corte, "bordas_cortadas": [["topo", "base", "esquerda", "direita"][e] for e in bordas]}
    if n > 0:  # dedo segurando o documento, entrando pela borda de baixo sobre o texto
        hh, ww = out.shape[:2]
        rx = [0, 0.09, 0.11][n] * min(hh, ww)
        cx = alvo[0] - l if alvo is not None else rng.uniform(0.25, 0.75) * ww
        cx = float(np.clip(cx, rx, ww - rx))
        mascara = np.zeros((hh, ww), np.float32)
        cv2.ellipse(mascara, (int(cx), hh), (int(rx), int(rx * 3.5)), float(rng.uniform(-15, 15)),
                    0, 360, 1.0, -1)
        mascara = cv2.GaussianBlur(mascara, (0, 0), max(rx * 0.15, 1))
        relevo = cv2.GaussianBlur(mascara, (0, 0), max(rx * 0.5, 1))  # bordas do dedo mais escuras
        pele = np.array([125, 155, 205], np.float32) * (0.75 + 0.25 * relevo)[..., None]
        out = out * (1 - mascara[..., None]) + pele * mascara[..., None]
        p["dedo"] = True
    return out, p


def fotocopia(img, n, rng, alvo):
    contraste, gama, pontos, faixas, falha = [
        (1.3, 1.1, 0.0005, 0, 0.0), (1.8, 1.5, 0.002, 2, 0.15), (2.6, 2.0, 0.006, 4, 0.35)][n]
    h, w = img.shape[:2]
    g = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.clip(g / max(np.percentile(g, 90), 1) * 255, 0, 255)  # a copiadora "branqueia" o fundo
    g = 255 * (g / 255) ** gama
    g = (g - 200) * contraste + 210
    if falha:  # toner fraco em manchas: o texto some parcialmente
        m = np.clip((ruido_baixa_freq(h, w, 25, rng) - 0.3) * 1.5, 0, 1) * falha * 2
        g = g + (255 - g) * np.clip(m, 0, 1)
    for _ in range(faixas):
        x = int(rng.integers(w))
        larg = int(rng.integers(2, 8))
        g[:, x:x + larg] += rng.choice([-1, 1]) * rng.uniform(25, 60)
    sal = rng.random((h, w)) < pontos
    g[sal] = rng.uniform(0, 60, sal.sum())
    g = cv2.GaussianBlur(g, (0, 0), 0.6 + 0.3 * n)
    g = ruido(np.repeat(g[..., None], 3, 2), 3 + 3 * n, rng).mean(2)
    return np.repeat(g[..., None], 3, 2), {"contraste": contraste, "gama": gama,
                                            "faixas": faixas, "falha_toner": falha}


def papel_desgastado(img, n, rng, alvo):
    h, w = img.shape[:2]
    s = escala(img)
    out = img * np.array([1 - 0.07 * (n + 1), 1 - 0.02 * (n + 1), 1.0], np.float32)  # amarelado
    dobras, amp, manchas, alfa, desgaste = [
        (1, 25, 1, 0.15, 0.0), (2, 40, 2, 0.28, 0.25), (4, 60, 3, 0.4, 0.5)][n]
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    for _ in range(dobras):
        vertical = rng.random() < 0.5
        ang = np.deg2rad(rng.uniform(-8, 8) + (90 if vertical else 0))
        px, py = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
        d = (xx - px) * np.sin(ang) - (yy - py) * np.cos(ang)
        larg = 5 * s
        vinco = (d / larg) * np.exp(-(d / larg) ** 2) * amp * 1.6
        abrasao = np.exp(-(d / (larg * 0.6)) ** 2) * (0.3 + desgaste)
        out = out + (255 - out) * abrasao[..., None] - vinco[..., None]
    cor_mancha = np.array([90, 140, 185], np.float32) / 255
    for _ in range(manchas):
        cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
        r = rng.uniform(0.08, 0.18) * min(h, w)
        forma = np.clip(1 - np.hypot(xx - cx, yy - cy) / r + 0.35 * ruido_baixa_freq(h, w, 15, rng), 0, 1)
        m = cv2.GaussianBlur(forma, (0, 0), 2) * alfa
        out = out * (1 - m[..., None] * (1 - cor_mancha))
    if desgaste:
        m = np.clip(ruido_baixa_freq(h, w, 6, rng) - 0.8, 0, 1) * desgaste * 2
        out = out + (255 - out) * np.clip(m, 0, 1)[..., None]
    return out, {"dobras": dobras, "manchas": manchas, "desgaste": desgaste}


def celular_ruim(img, n, rng, alvo):
    """Combinação realista: enquadramento torto + luz ruim + foco/tremor + ruído + JPEG."""
    preench, jitter, ang, luz, raio, mov, sigma, q = [
        (0.8, 0.05, 5, 0.15, 1.0, 0, 4, 70),
        (0.65, 0.1, 10, 0.3, 1.5, 6, 9, 45),
        (0.5, 0.16, 18, 0.5, 2.0, 12, 16, 25)][n]
    out, p = colocar_no_fundo(img, rng, preench, jitter, ang * rng.choice([-1, 1]))
    out = iluminacao_irregular(out, luz, rng)
    if n == 2:
        out, _ = reflexo_flash(out, 0, rng, None)
    s = escala(out)
    out = cv2.filter2D(out, -1, kernel_disco(raio * s))
    if mov:
        out = cv2.filter2D(out, -1, kernel_movimento(mov * s, rng.uniform(0, 180)))
    out = ruido(out, sigma, rng)
    return out, p | {"iluminacao": luz, "raio_desfoque": raio, "tremor": mov,
                     "ruido_sigma": sigma, "jpeg_qualidade": q, "reflexo": n == 2}


CENARIOS = [
    ("desfoque_foco", desfoque_foco, "Câmera fora de foco"),
    ("tremido", tremido, "Mão tremendo / movimento (motion blur)"),
    ("baixa_resolucao", baixa_resolucao, "Câmera de baixa resolução / zoom digital"),
    ("compressao_whatsapp", compressao_whatsapp, "Imagem reduzida e recomprimida (WhatsApp, e-mail)"),
    ("pouca_luz", pouca_luz, "Ambiente escuro: ruído de sensor e luz amarelada"),
    ("reflexo_flash", reflexo_flash, "Reflexo de flash/luz no plástico estourando o texto"),
    ("sombra", sombra, "Sombra da mão ou do celular sobre o documento"),
    ("perspectiva", perspectiva, "Foto inclinada sobre a mesa, documento pequeno no quadro"),
    ("rotacao", rotacao, "Documento girado na foto"),
    ("enquadramento_cortado", enquadramento_cortado, "Documento cortado na borda e dedo sobre o texto"),
    ("fotocopia", fotocopia, "Foto de xerox: P&B, alto contraste, falhas de toner"),
    ("papel_desgastado", papel_desgastado, "Documento dobrado, manchado e gasto"),
    ("celular_ruim", celular_ruim, "Combinação: torto + luz ruim + desfoque + ruído + JPEG"),
]

# ---------------------------------------------------------------- CNH frente e verso em PDF

A4_MM = (210, 297)
LARGURA_CARTAO_MM = 86  # cada metade da CNH de papel tem o tamanho de um cartão
ANCORA_FRENTE = "REPÚBLICA FEDERATIVA DO BRASIL"  # fica no topo da frente
ANCORA_VERSO = "DETRAN - MG (MINAS GERAIS)"       # fica na base do verso

# Como as pessoas mandam a CNH em PDF: (nível, descrição, configuração da página).
CNH_PDF = [
    ("limpo", "scanner A4 retrato", dict(layout="retrato", dpi=200, q=90)),
    ("limpo", "scanner A4 paisagem", dict(layout="paisagem", dpi=200, q=90)),
    ("leve", "scanner com cartoes tortos", dict(layout="retrato", dpi=150, q=75, inclinacao=4, scanner=True)),
    ("leve", "verso de cabeca para baixo", dict(layout="paisagem", dpi=150, q=75, inclinacao=2,
                                                verso_invertido=True, scanner=True)),
    ("medio", "xerox escaneada", dict(layout="retrato", dpi=150, q=60, inclinacao=2, xerox=True)),
    ("medio", "foto pelo app do celular", dict(foto=True, preenchimento=0.75, q=45)),
    ("severo", "scan 90 dpi e JPEG forte", dict(layout="retrato", dpi=90, q=15, scanner=True)),
    ("severo", "foto ruim pelo celular", dict(foto=True, preenchimento=0.55, q=25, ruim=True)),
]


def px(mm: float, dpi: float) -> int:
    return int(round(mm / 25.4 * dpi))


def orientar(img: np.ndarray, doc: Doc, ancora: str, lado: str) -> np.ndarray:
    """Gira em múltiplos de 90° até a linha `ancora` do gabarito ficar no `lado` ("topo"/"base").
    As imagens do BID vêm em orientações variadas; no scanner o cartão fica em pé."""
    x0, y0, x1, y1 = next(ln for ln in doc.linhas if ln.texto == ancora).caixa
    h, w = img.shape[:2]
    if x1 - x0 >= y1 - y0:
        atual = "topo" if (y0 + y1) / 2 < h / 2 else "base"
    else:
        atual = "esquerda" if (x0 + x1) / 2 < w / 2 else "direita"
    horario = {"esquerda": "topo", "topo": "direita", "direita": "base", "base": "esquerda"}
    while atual != lado:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        atual = horario[atual]
    return img


def colar(pagina: np.ndarray, recorte: np.ndarray, cartao: np.ndarray, x: int, y: int, angulo: float) -> None:
    """Cola `cartao` girado `angulo` graus com o canto superior esquerdo em (x, y), com a
    sombra leve que a tampa do scanner deixa na borda."""
    h, w = cartao.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1)
    cos, sen = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sen + w * cos) + 2, int(h * cos + w * sen) + 2
    m[:, 2] += ((nw - w) / 2, (nh - h) / 2)
    girado = cv2.warpAffine(cartao, m, (nw, nh), flags=cv2.INTER_LINEAR)
    alfa = cv2.warpAffine(np.ones((h, w), np.float32), m, (nw, nh), flags=cv2.INTER_LINEAR)
    assert y + nh <= pagina.shape[0] and x + nw <= pagina.shape[1], "cartão não cabe na página"
    area = pagina[y:y + nh, x:x + nw]
    area *= (1 - 0.25 * cv2.GaussianBlur(alfa, (0, 0), 3))[..., None]
    area[:] = area * (1 - alfa[..., None]) + girado * alfa[..., None]
    recorte[y:y + nh, x:x + nw] = np.maximum(recorte[y:y + nh, x:x + nw], alfa)


def compor_folha(frente: np.ndarray, verso: np.ndarray, layout: str, dpi: int, rng: np.random.Generator,
                 inclinacao: float = 0, verso_invertido: bool = False,
                 cor_fundo: float = 255) -> tuple[np.ndarray, np.ndarray]:
    """Folha A4 com frente e verso em tamanho real. Devolve (folha, máscara dos cartões)."""
    pw, ph = A4_MM if layout == "retrato" else A4_MM[::-1]
    W, H = px(pw, dpi), px(ph, dpi)
    folha = np.full((H, W, 3), cor_fundo, np.float32)
    recorte = np.zeros((H, W), np.float32)
    larg = px(LARGURA_CARTAO_MM, dpi)
    cartoes = [cv2.resize(c, (larg, int(c.shape[0] * larg / c.shape[1])), interpolation=cv2.INTER_AREA)
               for c in (frente, verso)]
    if verso_invertido:
        cartoes[1] = cv2.rotate(cartoes[1], cv2.ROTATE_180)
    margem, vao = px(20, dpi), px(12, dpi)
    if layout == "retrato":
        x = (W - larg) // 2
        posicoes = [(x, margem), (x, margem + cartoes[0].shape[0] + vao)]
    else:
        x = (W - 2 * larg - vao) // 2
        posicoes = [(x, margem), (x + larg + vao, margem)]
    for cartao, (x, y) in zip(cartoes, posicoes):
        jx, jy = rng.integers(-px(3, dpi), px(3, dpi) + 1, 2) if inclinacao else (0, 0)
        colar(folha, recorte, cartao, int(x + jx), int(y + jy), float(rng.uniform(-inclinacao, inclinacao)))
    return folha, recorte


def pagina_cnh(frente: np.ndarray, verso: np.ndarray, cfg: dict,
               rng: np.random.Generator) -> tuple[np.ndarray, float, dict]:
    """Monta a página do PDF. Devolve (imagem da página, dpi, parâmetros)."""
    if cfg.get("foto"):
        ruim = cfg.get("ruim", False)
        folha, recorte = compor_folha(frente, verso, "retrato", 200, rng)
        ys, xs = np.nonzero(recorte)
        m = px(6, 200)
        y0, y1, x0, x1 = max(ys.min() - m, 0), ys.max() + m, max(xs.min() - m, 0), xs.max() + m
        img, p = colocar_no_fundo(folha[y0:y1, x0:x1], rng, cfg["preenchimento"], 0.12 if ruim else 0.05,
                                  rng.uniform(-8, 8), recorte[y0:y1, x0:x1])
        if ruim:
            img = iluminacao_irregular(img, 0.4, rng)
            img, _ = reflexo_flash(img, 0, rng, None)
            img = cv2.filter2D(img, -1, kernel_disco(2.0 * escala(img)))
        img = ruido(img, 14 if ruim else 4, rng)
        dpi = img.shape[1] / (A4_MM[0] / 25.4)  # app de celular encaixa a foto na largura de um A4
        return img, dpi, p | {"origem": "foto", "jpeg_qualidade": cfg["q"]}
    scanner = cfg.get("scanner", False)
    if cfg.get("xerox"):  # xerox feita antes de escanear: cada cartão vira cópia P&B
        frente, _ = fotocopia(frente, 1, rng, None)
        verso, _ = fotocopia(verso, 1, rng, None)
    folha, _ = compor_folha(frente, verso, cfg["layout"], cfg["dpi"], rng, cfg.get("inclinacao", 0),
                            cfg.get("verso_invertido", False), 246 if scanner else 255)
    if scanner:
        folha = cv2.GaussianBlur(ruido(folha, 3, rng), (0, 0), 0.6)
    params = {k: v for k, v in cfg.items() if k != "q"} | {"origem": "scanner", "jpeg_qualidade": cfg["q"]}
    return folha, cfg["dpi"], params


def sortear_par_cnh(sorteador: Sorteador) -> tuple[Doc, Doc, Doc]:
    """Sorteia frente e verso de CNH. Devolve (combinado, frente, verso); o combinado tem os
    campos da frente e o texto das duas faces."""
    f = sorteador.proximo("CNH_Frente", ANCORA_FRENTE)
    v = sorteador.proximo("CNH_Verso", ANCORA_VERSO)
    combinado = Doc("CNH_FrenteVerso", f"{f.bid_id}-{v.bid_id}", f.imagem, f.linhas + v.linhas,
                    dict(f.campos), origem_bid=f"{f.origem_bid} + {v.origem_bid}")
    return combinado, f, v

# ---------------------------------------------------------------- outros formatos

FORMATOS_EXTRA = ("jpeg", "png", "pdf")
# Além de um limpo de cada classe abaixo, estas imagens ganham cópias em JPEG/PNG/PDF.
FORMATOS_LIMPOS = ("CNH_Frente", "RG_Verso", "CPF_Frente", "CNH_Aberta")
FORMATOS_DEGRADADOS = [("desfoque_foco", "medio"), ("tremido", "severo"), ("baixa_resolucao", "medio"),
                       ("compressao_whatsapp", "medio"), ("pouca_luz", "medio"), ("perspectiva", "medio"),
                       ("fotocopia", "severo"), ("celular_ruim", "medio")]
DPI_PDF_IMAGEM = 200  # página do PDF = tamanho da imagem a 200 dpi (um cartão fica com ~86 mm)


def pdf_de_jpeg(jpeg: bytes, caminho: Path, dpi: float) -> None:
    """PDF de uma página com o JPEG embutido sem recompressão (img2pdf)."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_bytes(img2pdf.convert(  # sem data e com motor interno: PDF idêntico a cada execução
        jpeg, nodate=True, engine=img2pdf.Engine.internal,
        layout_fun=img2pdf.get_fixed_dpi_layout_fun((dpi, dpi))))


def gerar_formatos(origem: Path, pasta: Path) -> list[tuple[str, Path]]:
    """Mesmos pixels em outro contêiner: .jpeg (bytes idênticos ao .jpg), .png (sem perdas)
    e .pdf (o JPEG original embutido)."""
    saida = []
    for fmt in FORMATOS_EXTRA:
        caminho = pasta / f"{origem.stem}.{fmt}"
        caminho.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "jpeg":
            shutil.copyfile(origem, caminho)
        elif fmt == "png":
            assert cv2.imwrite(str(caminho), cv2.imread(str(origem))), caminho
        else:
            pdf_de_jpeg(origem.read_bytes(), caminho, DPI_PDF_IMAGEM)
        saida.append((fmt, caminho))
    return saida

# ---------------------------------------------------------------- saída


def salvar(img: np.ndarray, caminho: Path, qualidade: int = 92) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(caminho), np.clip(img, 0, 255).astype(np.uint8),
                     [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    assert ok, caminho


def miniatura(img: np.ndarray | Path, rotulo: str, altura: int = 300) -> np.ndarray:
    if isinstance(img, Path):
        img = cv2.imread(str(img))
    img = np.clip(img, 0, 255).astype(np.uint8)
    h, w = img.shape[:2]
    img = cv2.resize(img, (max(int(w * altura / h), 1), altura), interpolation=cv2.INTER_AREA)
    faixa = np.full((26, max(img.shape[1], 8 * len(rotulo) + 8), 3), 255, np.uint8)
    cv2.putText(faixa, rotulo, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    img = np.hstack([img, np.full((altura, faixa.shape[1] - img.shape[1], 3), 230, np.uint8)])
    return np.vstack([faixa, img])


def grade(linhas: list[list[np.ndarray]], destino: Path) -> None:
    sep = 8
    larg = max(sum(m.shape[1] for m in ln) + sep * (len(ln) - 1) for ln in linhas)
    blocos = []
    for ln in linhas:
        partes = []
        for m in ln:
            partes += [m, np.full((m.shape[0], sep, 3), 230, np.uint8)]
        linha = np.hstack(partes[:-1])
        linha = np.hstack([linha, np.full((linha.shape[0], larg - linha.shape[1], 3), 230, np.uint8)])
        blocos += [linha, np.full((sep, larg, 3), 230, np.uint8)]
    salvar(np.vstack(blocos[:-1]).astype(np.float32), destino, 85)


def gravar_gabarito(doc: Doc, pasta: Path) -> str:
    caminho = pasta / f"{doc.chave}.json"
    caminho.write_text(json.dumps({
        "bid_id": doc.bid_id, "classe_bid": doc.classe, "tipo_documento": doc.tipo,
        "face": doc.face, "origem_bid": doc.origem_bid, "campos": doc.campos,
        "textos": [ln.texto for ln in doc.linhas],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return caminho.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=Path.home() / "Downloads/BID Sample Dataset")
    ap.add_argument("--destino", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    destino = args.destino.expanduser().resolve()
    for sub in ("imagens", "gabarito", "previews"):
        shutil.rmtree(destino / sub, ignore_errors=True)
    (destino / "gabarito").mkdir(parents=True)
    (destino / "previews").mkdir()

    sorteador = Sorteador(carregar_bid(args.origem.expanduser()), np.random.default_rng(args.seed))
    linhas_manifest: list[dict] = []
    seq = itertools.count(1)
    gabaritos: dict[str, str] = {}

    def registrar(doc: Doc, caminho: Path, cenario: str, nivel: str, sev: int, params: dict) -> None:
        if doc.chave not in gabaritos:
            gabaritos[doc.chave] = gravar_gabarito(doc, destino / "gabarito")
        linhas_manifest.append({
            "arquivo": caminho.relative_to(destino).as_posix(),
            "formato": caminho.suffix[1:],
            "tipo_documento": doc.tipo, "face": doc.face,
            "cenario": cenario, "nivel": nivel, "severidade": sev,
            "classe_bid": doc.classe, "bid_id": doc.bid_id,
            "gabarito": f"gabarito/{gabaritos[doc.chave]}",
            "nome": doc.campos.get("nome", ""), "cpf": doc.campos.get("cpf", ""),
            "data_nascimento": doc.campos.get("data_nascimento", ""), "rg": doc.campos.get("rg", ""),
            "origem_bid": doc.origem_bid,
            "parametros": json.dumps(params, ensure_ascii=False),
            "variante_de": "",
        })

    miniaturas = []
    for classe, cota in COTAS.items():
        for _ in range(cota):
            doc = sorteador.proximo(classe)
            caminho = destino / "imagens/00_limpo" / f"{next(seq):03d}_{doc.classe}_limpo.jpg"
            caminho.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(doc.imagem, caminho)  # original do BID, sem recompressão
            registrar(doc, caminho, "limpo", "limpo", 0, {})
            miniaturas.append(miniatura(caminho, doc.classe))
    grade([miniaturas[i:i + 6] for i in range(0, len(miniaturas), 6)], destino / "previews/00_limpo.jpg")

    filas_classe = (itertools.cycle(CLASSES_A), itertools.cycle(CLASSES_B))
    for idx, (nome_cen, fn, _) in enumerate(CENARIOS, start=1):
        pasta = destino / "imagens" / f"{idx:02d}_{nome_cen}"
        linhas_preview = [[], []]
        for sev, nivel in enumerate(NIVEIS, start=1):
            for slot, fila in enumerate(filas_classe):
                doc = sorteador.proximo(next(fila))  # pessoa nova a cada imagem
                rng = np.random.default_rng([args.seed, idx, slot, sev])
                original = cv2.imread(str(doc.imagem)).astype(np.float32)
                img, params = fn(original, sev - 1, rng, doc.alvo)
                caminho = pasta / f"{next(seq):03d}_{doc.classe}_{nome_cen}_{nivel}.jpg"
                salvar(img, caminho, params.get("jpeg_qualidade", 92))
                registrar(doc, caminho, nome_cen, nivel, sev, params)
                linhas_preview[slot].append(miniatura(caminho, f"{nivel}: {doc.classe}"))
        grade(linhas_preview, destino / f"previews/{idx:02d}_{nome_cen}.jpg")

    # CNH com frente e verso na mesma página, em PDF.
    idx_pdf = len(CENARIOS) + 1
    nome_pdf = f"{idx_pdf:02d}_cnh_frente_verso_pdf"
    miniaturas = []
    for i, (nivel, descricao, cfg) in enumerate(CNH_PDF):
        doc, frente, verso = sortear_par_cnh(sorteador)
        rng = np.random.default_rng([args.seed, idx_pdf, i])
        img_f = orientar(cv2.imread(str(frente.imagem)).astype(np.float32), frente, ANCORA_FRENTE, "topo")
        img_v = orientar(cv2.imread(str(verso.imagem)).astype(np.float32), verso, ANCORA_VERSO, "base")
        pagina, dpi, params = pagina_cnh(img_f, img_v, cfg, rng)
        ok, jpeg = cv2.imencode(".jpg", np.clip(pagina, 0, 255).astype(np.uint8),
                                [cv2.IMWRITE_JPEG_QUALITY, cfg["q"]])
        assert ok
        caminho = destino / "imagens" / nome_pdf / f"{next(seq):03d}_CNH_FrenteVerso_{nivel}.pdf"
        pdf_de_jpeg(jpeg.tobytes(), caminho, dpi)
        registrar(doc, caminho, "cnh_frente_verso_pdf", nivel, NIVEIS.index(nivel) + 1 if nivel in NIVEIS else 0,
                  params | {"descricao": descricao, "dpi": round(dpi)})
        miniaturas.append(miniatura(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), f"{nivel}: {descricao}", 420))
    grade([miniaturas[:4], miniaturas[4:]], destino / f"previews/{nome_pdf}.jpg")

    # Os mesmos pixels em outros formatos (.jpeg, .png, .pdf).
    pasta_fmt = destino / "imagens" / f"{idx_pdf + 1:02d}_formatos"
    fontes = [next(r for r in linhas_manifest if r["cenario"] == "limpo" and r["classe_bid"] == c)
              for c in FORMATOS_LIMPOS]
    fontes += [next(r for r in linhas_manifest if (r["cenario"], r["nivel"]) == alvo)
               for alvo in FORMATOS_DEGRADADOS]
    for r in fontes:
        for fmt, caminho in gerar_formatos(destino / r["arquivo"], pasta_fmt):
            linhas_manifest.append(r | {"arquivo": caminho.relative_to(destino).as_posix(), "formato": fmt,
                                        "variante_de": r["arquivo"]})

    with open(destino / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(linhas_manifest[0]))
        wr.writeheader()
        wr.writerows(linhas_manifest)

    print(f"{len(linhas_manifest)} arquivos em {destino}")
    for coluna in ("tipo_documento", "face", "nivel", "formato"):
        print(f"  por {coluna}:", dict(Counter(r[coluna] for r in linhas_manifest)))


if __name__ == "__main__":
    main()
