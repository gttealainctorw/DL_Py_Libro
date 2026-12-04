"""
Convierte los capítulos fuente (fuentes/*.md) en cuadernos Jupyter (.ipynb)
y, opcionalmente, los ejecuta para guardar sus salidas (tablas y figuras).

Formato de las fuentes:
  * El texto Markdown normal se convierte en celdas de texto.
  * Cada bloque ```python ... ``` se convierte en una celda de código.
  * Cada encabezado de nivel 2 (## ...) inicia una celda de texto nueva.

Uso (desde la carpeta raíz del libro):
    python herramientas/construir.py                 # construye todos
    python herramientas/construir.py --ejecutar      # construye y ejecuta
    python herramientas/construir.py C09 --ejecutar  # solo capítulos cuyo nombre empiece con C09
"""
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

RAIZ = Path(__file__).resolve().parent.parent
FUENTES = RAIZ / "fuentes"

PATRON_CODIGO = re.compile(r"^```python[ \t]*\n(.*?)^```[ \t]*$", re.S | re.M)


def partir_markdown(texto):
    """Divide un bloque Markdown en celdas, una por cada sección '## '."""
    celdas, actual = [], []
    for linea in texto.split("\n"):
        if linea.startswith("## ") and any(l.strip() for l in actual):
            celdas.append("\n".join(actual).strip("\n"))
            actual = []
        actual.append(linea)
    if any(l.strip() for l in actual):
        celdas.append("\n".join(actual).strip("\n"))
    return celdas


def md_a_notebook(ruta_md):
    texto = ruta_md.read_text(encoding="utf-8")
    celdas, pos = [], 0
    for m in PATRON_CODIGO.finditer(texto):
        for md in partir_markdown(texto[pos:m.start()]):
            celdas.append(new_markdown_cell(md))
        celdas.append(new_code_cell(m.group(1).rstrip("\n")))
        pos = m.end()
    for md in partir_markdown(texto[pos:]):
        celdas.append(new_markdown_cell(md))
    nb = new_notebook(cells=celdas)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ejecutar = "--ejecutar" in sys.argv
    fuentes = sorted(FUENTES.glob("*.md"))
    if args:
        fuentes = [f for f in fuentes if any(f.name.startswith(a) for a in args)]
    errores = 0
    for f in fuentes:
        nb = md_a_notebook(f)
        destino = RAIZ / (f.stem + ".ipynb")
        if ejecutar:
            from nbclient import NotebookClient
            from nbclient.exceptions import CellExecutionError
            cliente = NotebookClient(nb, timeout=1800, kernel_name="python3",
                                     resources={"metadata": {"path": str(RAIZ)}})
            try:
                cliente.execute()
                print(f"OK      {destino.name}")
            except CellExecutionError as e:
                errores += 1
                limpio = re.sub(r"\x1b\[[0-9;]*m", "", str(e))
                print(f"ERROR   {destino.name}\n{limpio[-2500:]}")
        else:
            print(f"creado  {destino.name}")
        nbformat.write(nb, destino)
    sys.exit(1 if errores else 0)


if __name__ == "__main__":
    main()
