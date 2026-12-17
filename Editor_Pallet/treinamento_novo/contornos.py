"""Validação compartilhada entre coleta e treinamento YOLO Segment."""

from shapely.geometry import Polygon


def validar_contornos(poligonos):
    if not isinstance(poligonos, list) or not 1 <= len(poligonos) <= 500:
        raise ValueError("Informe de 1 a 500 contornos por imagem.")
    vistos = set()
    for indice, pontos in enumerate(poligonos, 1):
        if not isinstance(pontos, list) or not 3 <= len(pontos) <= 4096:
            raise ValueError(f"Contorno {indice} precisa de 3 a 4096 pontos.")
        for ponto in pontos:
            if not isinstance(ponto, list) or len(ponto) != 2 or not all(
                type(v) in (float, int) and 0 <= v <= 1 for v in ponto
            ):
                raise ValueError(f"Coordenada inválida no contorno {indice}.")
        forma = Polygon(pontos)
        if not forma.is_valid or forma.area < 1e-12:
            raise ValueError(f"Contorno {indice} inválido ou sem área.")
        chave = forma.normalize().wkb
        if chave in vistos:
            raise ValueError(f"Contorno {indice} duplicado.")
        vistos.add(chave)
