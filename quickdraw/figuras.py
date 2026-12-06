"""Figuras del paper. Cada función guarda un PNG y devuelve la figura.
Ver docs/05_metricas.md y docs/07_analisis_h4.md."""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .config import CATEGORIAS, FRACCIONES, NOMBRES_ES, PARES
from .raster import caja, rasterizar

matplotlib.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                            "axes.spines.top": False, "axes.spines.right": False})
COLORES = {"M1": "#8c8c8c", "M2": "#1f77b4", "M2-P": "#d62728"}


def _guardar(fig, ruta):
    if ruta:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, bbox_inches="tight")
    return fig


def prefijos(dibujos, indices, cfg, ruta=None, max_trazos=8):
    """Fila superior de cada dibujo: normalización causal. Fila inferior:
    encuadre con la caja del dibujo completo (solo como referencia)."""
    fig, ejes = plt.subplots(2 * len(indices), max_trazos,
                             figsize=(1.1 * max_trazos, 2.3 * len(indices)))
    for r, i in enumerate(indices):
        trazos = dibujos[i]["trazos"]
        ref = caja(trazos)
        for k in range(max_trazos):
            for fila, caja_ref in ((2 * r, None), (2 * r + 1, ref)):
                ax = ejes[fila, k]
                ax.axis("off")
                if k < len(trazos):
                    ax.imshow(rasterizar(trazos[:k + 1], cfg, caja_ref), cmap="gray_r")
                    if fila == 2 * r:
                        ax.set_title(f"k={k + 1}", fontsize=8)
        ejes[2 * r, 0].text(-6, 14, "causal", rotation=90, va="center", fontsize=8)
        ejes[2 * r + 1, 0].text(-6, 14, "caja final", rotation=90, va="center", fontsize=8)
    fig.tight_layout()
    return _guardar(fig, ruta)


def curvas(resultados, ruta=None, titulo="Exactitud por fracción del dibujo"):
    """resultados: {modelo: matriz (semillas, 10) de exactitud por fracción}."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    f = np.array(FRACCIONES) * 100
    for nombre, acc in resultados.items():
        acc = np.atleast_2d(acc) * 100
        media, de = acc.mean(0), acc.std(0)
        ax.plot(f, media, marker="o", ms=3, label=nombre, color=COLORES.get(nombre))
        if len(acc) > 1:
            ax.fill_between(f, media - de, media + de, alpha=0.2, color=COLORES.get(nombre))
    ax.set(xlabel="Porcentaje de trazos (%)", ylabel="Exactitud (%)", title=titulo,
           xticks=f, ylim=(0, 100))
    ax.legend(frameon=False)
    fig.tight_layout()
    return _guardar(fig, ruta)


def por_k(resultados, ruta=None):
    """resultados: {modelo: lista de filas de metricas.exactitud_por_k}."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for nombre, filas in resultados.items():
        ax.plot([r["k"] for r in filas], [100 * r["exactitud"] for r in filas],
                marker="o", ms=3, label=nombre, color=COLORES.get(nombre))
    ax.set(xlabel="Número de trazos dibujados (k)", ylabel="Exactitud (%)",
           title="Exactitud por número de trazos", ylim=(0, 100))
    ax.legend(frameon=False)
    fig.tight_layout()
    return _guardar(fig, ruta)


def tsne(mapas, ruta=None):
    """mapas: {titulo: (xy, etiquetas)}. Colorea los 5 pares; el resto en gris."""
    fig, ejes = plt.subplots(1, len(mapas), figsize=(5.2 * len(mapas), 4.6))
    ejes = np.atleast_1d(ejes)
    paleta = plt.get_cmap("tab10")
    for ax, (titulo, (xy, y)) in zip(ejes, mapas.items()):
        gris = ~np.isin(y, [CATEGORIAS.index(c) for p in PARES for c in p])
        ax.scatter(xy[gris, 0], xy[gris, 1], s=3, c="#d0d0d0", label="otras 20")
        for j, cat in enumerate(c for p in PARES for c in p):
            m = y == CATEGORIAS.index(cat)
            ax.scatter(xy[m, 0], xy[m, 1], s=4, color=paleta(j), label=NOMBRES_ES[cat])
        ax.set(title=titulo, xticks=[], yticks=[])
    ejes[-1].legend(markerscale=3, fontsize=7, frameon=False, bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return _guardar(fig, ruta)


def _coma(x, dec):
    return f"{x:.{dec}f}".replace(".", ",")


def h4(conf, mediana, rho, p, ruta=None):
    """Dispersión de H4. Para que las etiquetas no se encimen, solo se nombran
    las 10 categorías de los pares y los extremos de confundibilidad; dos
    categorías casi en el mismo punto comparten una etiqueta."""
    conf, mediana = np.asarray(conf), np.asarray(mediana)
    en_pares = np.isin(CATEGORIAS, [c for par in PARES for c in par])
    nombrar = set(np.flatnonzero(en_pares)) | {int(np.argmin(conf)), int(np.argmax(conf))}
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(conf[~en_pares], mediana[~en_pares], s=18, label="20 al azar")
    ax.scatter(conf[en_pares], mediana[en_pares], s=18, marker="s", label="pares")
    rango = np.ptp(conf) or 1.0
    grupos = []
    for i in sorted(nombrar, key=lambda i: conf[i]):
        for g in grupos:
            j = g[0]
            if abs(conf[i] - conf[j]) < 0.015 * rango and abs(mediana[i] - mediana[j]) < 1e-9:
                g.append(i)
                break
        else:
            grupos.append([i])
    textos = []
    for g in grupos:
        x, y = conf[g].mean(), mediana[g[0]]
        textos.append(ax.annotate(
            ", ".join(NOMBRES_ES[CATEGORIAS[i]] for i in g), (x, y), fontsize=6,
            xytext=(3, 3), textcoords="offset points",
            arrowprops=dict(arrowstyle="-", lw=0.4, color="0.6", shrinkA=1, shrinkB=3)))
    p_txt = "p < 0,001" if p < 0.001 else f"p = {_coma(p, 3)}"
    ax.set(xlabel="Confundibilidad en el espacio de M2 (1 − pureza kNN)",
           ylabel="Mediana de k*/K de M2-P",
           title=f"H4: Spearman ρ = {_coma(rho, 2)} ({p_txt})")
    ax.set_ylim(top=max(1.0, mediana.max()) + 0.08)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    _separar_etiquetas(fig, ax, textos)
    return _guardar(fig, ruta)


def _separar_etiquetas(fig, ax, textos):
    """Mueve cada etiqueta a la primera posición libre alrededor de su punto,
    para que dos categorías con valores casi iguales no se lean encimadas."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ejes = ax.get_window_extent(rend)
    puntos = ax.transData.transform(np.vstack([col.get_offsets() for col in ax.collections]))
    ocupadas = []
    candidatas = [(3, 3), (3, -9), (-3, 3), (-3, -9), (8, 10), (-8, 10),
                  (8, -16), (-8, -16), (12, 18), (-12, 18), (12, -24), (-12, -24)]
    for t in sorted(textos, key=lambda t: (-t.xy[1], t.xy[0])):
        for dx, dy in candidatas:
            t.set_ha("left" if dx > 0 else "right")
            t.xyann = (dx, dy)
            caja = t.get_window_extent(rend).expanded(1.04, 1.15)
            dentro = (caja.x0 >= ejes.x0 and caja.x1 <= ejes.x1
                      and caja.y0 >= ejes.y0 and caja.y1 <= ejes.y1)
            tapa_punto = any(caja.contains(px, py) for px, py in puntos)
            if dentro and not tapa_punto and not any(caja.overlaps(o) for o in ocupadas):
                break
        ocupadas.append(t.get_window_extent(rend))


def h5(K, ks, ruta=None):
    """Distribución de K − k*: cuántos trazos antes del final acertó el modelo.

    K y ks son los dibujos con K >= 3, como en H5. El título da la misma cifra
    que H5 (k* < K sobre TODOS esos dibujos); el histograma muestra solo los
    que el modelo termina acertando (k* > 0)."""
    m = ks > 0
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    d = K[m] - ks[m]
    ax.hist(d, bins=np.arange(0, min(d.max(), 25) + 2) - 0.5, color=COLORES["M2-P"])
    prop = 100 * ((ks > 0) & (ks < K)).mean()
    ax.set(xlabel="K − k* (trazos de anticipación)", ylabel="Dibujos acertados",
           title=f"H5: k* < K en el {_coma(prop, 1)} % de los dibujos con K ≥ 3")
    fig.tight_layout()
    return _guardar(fig, ruta)


def confusion(matriz, titulo, ruta=None):
    norm = matriz / np.maximum(matriz.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    nombres = [NOMBRES_ES[c] for c in CATEGORIAS]
    ax.set_xticks(range(30), nombres, rotation=90, fontsize=6)
    ax.set_yticks(range(30), nombres, fontsize=6)
    ax.set(xlabel="Predicha", ylabel="Verdadera", title=titulo)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    return _guardar(fig, ruta)


def trazo_a_trazo(cache, preds, posiciones, ruta=None, max_trazos=10):
    """Para algunos dibujos, el prefijo de cada trazo y lo que predice cada modelo.

    preds: {modelo: pred}; posiciones: índices de dibujo dentro de la caché.
    """
    fig, ejes = plt.subplots(len(posiciones), max_trazos,
                             figsize=(1.25 * max_trazos, 1.9 * len(posiciones)))
    ejes = np.atleast_2d(ejes)
    for r, i in enumerate(posiciones):
        ini, K, y = cache["inicio"][i], int(cache["K"][i]), int(cache["etiqueta"][i])
        for k in range(max_trazos):
            ax = ejes[r, k]
            ax.axis("off")
            if k >= K:
                continue
            ax.imshow(cache["imagenes"][ini + k], cmap="gray_r")
            texto = []
            for nombre, pred in preds.items():
                c = int(pred[ini + k])
                marca = "✓" if c == y else "✗"
                texto.append(f"{nombre}: {NOMBRES_ES[CATEGORIAS[c]]} {marca}")
            ax.set_title("\n".join(texto), fontsize=5)
        ejes[r, 0].text(-8, 14, NOMBRES_ES[CATEGORIAS[y]], rotation=90, va="center", fontsize=8)
    fig.tight_layout()
    return _guardar(fig, ruta)
